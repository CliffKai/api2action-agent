"""Unit tests for PiPER real-arm relative motion, IK relaxation, and gripper stall detection."""
import importlib.util
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


@unittest.skipUnless(HAS_NUMPY, "requires numpy")
class PiperHardwareMockTest(unittest.TestCase):
    def test_vector_direction_and_independent_gripper(self):
        import numpy as np
        from api2action_agent import piper_tools as hw
        from api2action_agent.envs.piper_env import PiperEnv

        sdk = Mock()
        env = PiperEnv()
        env.sdk = sdk
        q = np.zeros(6)
        pose = np.zeros(6)
        after = np.array([50, -.1, -30, 0, 0, 0])
        samples = [(q, pose, 5.5, -.8, 64, 1)] + [(q, after, .3, -.1, 64, 2)] * 20
        with patch.object(hw, "feedback", side_effect=samples), patch.object(
                hw, "relative_target", return_value=q) as ik:
            result = env.move(forward_cm=5, left_cm=.1, up_cm=-3)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.data["after"]["opening_mm"], .3)
        np.testing.assert_allclose(ik.call_args.args[2], [50, 1, -30, 0, 0, 0])
        sdk.JointCtrl.assert_called_once()

    def test_displacement_limit_and_empty_move_validation(self):
        import numpy as np
        from api2action_agent import piper_tools as hw
        from api2action_agent.envs.piper_env import PiperEnv

        env = PiperEnv()
        env.sdk = Mock()
        with patch.object(hw, "feedback", return_value=(np.zeros(6), np.zeros(6), 5, 0, 64, 1)):
            self.assertFalse(env.move(forward_cm=8, left_cm=8).ok)
            for args in ({}, {"up_cm": 0}):
                res = env.call_tool("move", args)
                self.assertFalse(res.ok)
                self.assertIn("requires a nonzero displacement", res.error)
        env.sdk.JointCtrl.assert_not_called()

    def test_ik_orientation_relaxation_and_diagnostic_error(self):
        import numpy as np
        from api2action_agent import piper_ik

        class FakeFK:
            def __init__(self, offset=0):
                pass

            def CalFK(self, q_rad):
                q = np.degrees(q_rad)
                x = 200.0 + 3.0 * q[0]
                y = 0.0 + 3.0 * q[1]
                z = 100.0 + 2.0 * q[2] + 5.0 * (q[4] - 62.7)
                rx, ry, rz = 0.0, q[4] + 1.0 * q[2], 0.0
                return [[x, y, z, rx, ry, rz]]

        fake_mod = SimpleNamespace(C_PiperForwardKinematics=FakeFK)
        with patch.dict("sys.modules", {
            "piper_sdk": SimpleNamespace(kinematics=SimpleNamespace(piper_fk=fake_mod)),
            "piper_sdk.kinematics": SimpleNamespace(piper_fk=fake_mod),
            "piper_sdk.kinematics.piper_fk": fake_mod,
        }):
            start = np.array([0.0, 40.0, -20.0, 0.0, 62.7, 0.0])
            feedback_pose = np.array([200.0, 120.0, 60.0, 0.0, 42.7, 0.0])
            with self.assertRaises(ValueError) as ctx:
                piper_ik.solve_relative_target(start, feedback_pose, [0, 0, 15, 0, 0, 0], max_rpy_relax_deg=0.0)
            self.assertIn("J5=", str(ctx.exception))
            self.assertIn("65", str(ctx.exception))

            q_sol, actual_delta = piper_ik.solve_relative_target(
                start, feedback_pose, [0, 0, 15, 0, 0, 0], max_rpy_relax_deg=8.0
            )
            self.assertLessEqual(q_sol[4], 65.0)
            self.assertAlmostEqual(actual_delta[2], 15.0, places=0)

    def test_grip_stall_preload_hold_and_fault_handling(self):
        import numpy as np
        from api2action_agent import piper_tools as hw

        q = np.zeros(6)
        sdk = Mock()
        samples = [
            (q, q, 43.9, 0.0, 0x0, 1.0),
            (q, q, 43.9, 0.0, 0x0, 1.0),
            (q, q, 39.6, -0.3, 0x0, 1.04),
            (q, q, 12.0, -0.4, 0x0, 1.08),
        ] + [(q, q, 4.6, -0.6, 0x0, 1.12 + i * 0.04) for i in range(10)]
        with patch.object(hw, "feedback", side_effect=samples), patch.object(hw.time, "sleep"):
            result = hw.execute(sdk, "grip", {"action": "close"})
        self.assertTrue(result["ok"], result.get("error"))
        self.assertTrue(result["stalled"])
        self.assertTrue(result["grasped"])
        self.assertEqual(sdk.GripperCtrl.call_count, 2)
        self.assertEqual(sdk.GripperCtrl.call_args_list[1].args, (3100, hw.GRIP_HOLD_EFFORT, 0x01, 0))

    def test_piper_describe_loads_bundled_playbooks(self):
        from api2action_agent.envs.piper_env import PiperEnv

        spec = PiperEnv().describe()
        names = sorted(pb.name for pb in spec.playbooks)
        self.assertEqual(names, ["grasp_slender_object", "place_and_release", "singularity_recovery"])
