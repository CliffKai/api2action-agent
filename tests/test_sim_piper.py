"""Unit and MuJoCo physics regression tests for 6-DoF SimPiperEnv."""
from __future__ import annotations

import importlib.util
import math
import unittest

from api2action_agent.envs.sim_piper import SimPiperEnv

HAS_MUJOCO = (
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("mujoco") is not None
    and importlib.util.find_spec("PIL") is not None
)


class SimPiperContractOfflineTest(unittest.TestCase):
    """Contract tests that run even without MuJoCo or NumPy installed."""

    def test_describe_mentions_position_priority_and_kinematics(self):
        env = SimPiperEnv()
        spec = env.describe()
        self.assertIn("AgileX PiPER", spec.system_prompt)
        self.assertIn("position-priority", spec.system_prompt.lower())
        tool_map = {t.name: t for t in spec.tools}
        self.assertIn("position-priority", tool_map["move"].description.lower())
        self.assertIn("J6", tool_map["rotate_yaw"].description)


@unittest.skipUnless(HAS_MUJOCO, "requires numpy, mujoco, and pillow")
class SimPiperPhysicsControlTest(unittest.TestCase):
    """Real MuJoCo physics tests covering IK bottlenecks, grip-at-tilt, self-righting, and pick-and-place."""

    def _set_joints_deg(self, env: SimPiperEnv, q_deg: list[float], opening_mm: float = 10.0) -> None:
        import numpy as np
        q_rad = np.radians(q_deg)
        half = (opening_mm / 1000.0) / 2.0
        env._data.qpos[env._q] = q_rad
        env._data.ctrl[env._arms] = q_rad
        env._data.qpos[list(env._qpos_idx.values())] = half
        env._data.ctrl[env._fingers] = half
        env._mj.mj_forward(env._model, env._data)
        env._mj.mj_step(env._model, env._data, nstep=60)

    def test_repro_near_bowl_lift_5cm_and_10cm(self):
        import numpy as np
        q_repro_deg = [-33.835, 74.716, -44.132, 0.085, 64.328, -14.120]
        with SimPiperEnv() as env:
            env.reset()
            self._set_joints_deg(env, q_repro_deg, opening_mm=5.14)
            before_xyz = np.array(env.state().data["after"]["xyz_mm_rpy_deg"][:3])

            res = env.move(up_cm=5.0)
            self.assertTrue(res.ok, f"Expected +5cm lift to succeed, got error: {res.error}")
            self.assertEqual(res.data["ik_mode"], "min_tilt")
            self.assertIn("orientation_relaxed", res.data)
            self.assertLess(res.data["position_error_mm"], 2.0)
            self.assertLess(res.data["orientation_relaxed"]["tilt_deg"], 10.0)
            self.assertLess(res.data["orientation_relaxed"]["yaw_drift_deg"], 1.0)
            after_xyz = np.array(res.data["after"]["xyz_mm_rpy_deg"][:3])
            self.assertAlmostEqual(after_xyz[2] - before_xyz[2], 50.0, delta=2.0)
            self.assertLess(np.linalg.norm(after_xyz[:2] - before_xyz[:2]), 2.0)

            res2 = env.move(up_cm=5.0)
            self.assertTrue(res2.ok, f"Second +5cm lift failed: {res2.error}")
            self.assertLess(res2.data["position_error_mm"], 2.5)

    def test_grip_succeeds_from_tilted_pose_without_ik_failure(self):
        import numpy as np
        q_repro_deg = [-33.835, 74.716, -44.132, 0.085, 64.328, -14.120]
        with SimPiperEnv() as env:
            env.reset()
            self._set_joints_deg(env, q_repro_deg, opening_mm=65.0)
            lift = env.move(up_cm=5.0)
            self.assertTrue(lift.ok)
            xyz_before_grip = np.array(lift.data["after"]["xyz_mm_rpy_deg"][:3])

            g_close = env.grip(action="close")
            self.assertTrue(g_close.ok, f"grip(close) failed at tilted pose: {g_close.error}")
            xyz_after_close = np.array(g_close.data["after"]["xyz_mm_rpy_deg"][:3])
            self.assertLess(np.linalg.norm(xyz_after_close - xyz_before_grip), 2.0)

            g_open = env.grip(action="open")
            self.assertTrue(g_open.ok, f"grip(open) failed at tilted pose: {g_open.error}")

    def test_self_righting_when_returning_to_upright_zone(self):
        q_repro_deg = [-33.835, 74.716, -44.132, 0.085, 64.328, -14.120]
        with SimPiperEnv() as env:
            env.reset()
            self._set_joints_deg(env, q_repro_deg, opening_mm=65.0)
            r1 = env.move(up_cm=5.0)
            self.assertTrue(r1.ok)
            self.assertGreater(r1.data["orientation_relaxed"]["tilt_deg"], 5.0)

            r2 = env.move(forward_cm=8.0, up_cm=-5.0)
            self.assertTrue(r2.ok, f"Return move failed: {r2.error}")
            self.assertEqual(r2.data["ik_mode"], "strict")
            rpy = r2.data["after"]["xyz_mm_rpy_deg"][3:5]
            self.assertLess(abs(rpy[0]), 1.0)
            self.assertLess(abs(rpy[1]), 1.0)

    def test_rotate_yaw_reachable_and_j6_limit_diagnostic(self):
        with SimPiperEnv() as env:
            env.reset()
            for _ in range(2):
                r = env.rotate_yaw(degrees=45.0)
                self.assertTrue(r.ok, f"Expected yaw +45 to succeed: {r.error}")
            r3 = env.rotate_yaw(degrees=25.0)
            self.assertTrue(r3.ok, f"Expected yaw +25 near limit to succeed: {r3.error}")
            r4 = env.rotate_yaw(degrees=45.0)
            self.assertFalse(r4.ok)
            self.assertIn("j6", (r4.error or "").lower())
            self.assertIn("j6", (r4.hint or "").lower())

    def test_base_column_rejection_has_clear_diagnostic(self):
        with SimPiperEnv() as env:
            env.reset()
            r1 = env.move(forward_cm=-9.0)
            self.assertTrue(r1.ok)
            r2 = env.move(forward_cm=-7.0, up_cm=4.0)
            self.assertFalse(r2.ok)
            self.assertTrue(
                "base" in (r2.error or "").lower() or "unreachable" in (r2.error or "").lower()
                or "joint limits" in (r2.error or "").lower()
            )
            self.assertTrue(bool(r2.hint))

    def test_pick_and_place_through_j5_saturated_zone(self):
        with SimPiperEnv() as env:
            env.reset()
            rb_j = env._model.joint("red_block_free").qposadr.item()
            env._data.qpos[rb_j : rb_j + 3] = [0.165, -0.110, 0.0205]
            env._mj.mj_forward(env._model, env._data)
            env._mj.mj_step(env._model, env._data, nstep=40)

            self.assertTrue(env.grip(action="open").ok)
            self.assertTrue(env.move(forward_cm=-5.5, left_cm=-6.0).ok)
            self.assertTrue(env.move(left_cm=-5.0).ok)
            self.assertTrue(env.move(up_cm=-7.5).ok)

            grasp = env.grip(action="close")
            self.assertTrue(grasp.ok)
            self.assertTrue(grasp.data["grasped"])

            self.assertTrue(env.move(up_cm=8.0).ok)
            self.assertTrue(env.move(up_cm=8.0).ok)
            lifted = env.body_position_mm("red_block")
            self.assertGreater(lifted[2], 140.0)

            self.assertTrue(env.move(forward_cm=8.5, left_cm=5.0).ok)
            self.assertTrue(env.move(left_cm=6.0, up_cm=-6.0).ok)
            self.assertTrue(env.move(up_cm=-8.0).ok)
            rel = env.grip(action="open")
            self.assertTrue(rel.ok)
            self.assertTrue(env.move(up_cm=8.0).ok)

            final_pos = env.body_position_mm("red_block")
            self.assertLess(abs(final_pos[0] - 250.0), 25.0)
            self.assertLess(abs(final_pos[1] - 0.0), 25.0)
            self.assertLess(final_pos[2], 30.0)
