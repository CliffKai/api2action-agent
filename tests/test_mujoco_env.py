"""Real MuJoCo physics, offscreen rendering, and v0.2 Harness integration tests."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from api2action_agent.envs.mujoco_env import MuJoCoEnv
from api2action_agent.eval_summary import aggregate, discover_logs
from api2action_agent.prompt import build_system_prompt
from api2action_agent.providers import Reply
from api2action_agent.runner import ENV_REGISTRY
from api2action_agent.session import Session

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None and importlib.util.find_spec("PIL") is not None


class MuJoCoContractOfflineTest(unittest.TestCase):
    """Tests that run everywhere (even without mujoco installed)."""

    def test_runner_registry_and_env_spec(self):
        self.assertIn("piper", ENV_REGISTRY)
        self.assertIn("mujoco", ENV_REGISTRY)
        self.assertIn("mujoco-piper", ENV_REGISTRY)

        env = MuJoCoEnv()
        spec = env.describe()
        tool_map = {t.name: t for t in spec.tools}
        self.assertEqual(set(tool_map), {"state", "capture_views", "move", "rotate_yaw", "grip"})
        self.assertFalse(tool_map["state"].mutates_state)
        self.assertFalse(tool_map["capture_views"].mutates_state)
        self.assertTrue(tool_map["move"].mutates_state)
        self.assertTrue(tool_map["rotate_yaw"].mutates_state)
        self.assertTrue(tool_map["grip"].mutates_state)
        self.assertTrue(tool_map["grip"].checkpoint)
        self.assertFalse(tool_map["move"].checkpoint)

        self.assertEqual([pb.name for pb in spec.playbooks], ["tabletop_pick_and_place"])
        prompt = build_system_prompt(spec)
        self.assertIn("tabletop_pick_and_place", prompt)
        self.assertIn("third_person", prompt)

        res = env.call_tool("state", {})
        self.assertFalse(res.ok)
        self.assertFalse(res.data["command_sent"])
        self.assertTrue(res.hint)


@unittest.skipUnless(HAS_MUJOCO, "requires mujoco and pillow")
class MuJoCoPhysicsAndHarnessTest(unittest.TestCase):
    """Real MuJoCo simulation tests verifying physics, EGL offscreen JPEG, and v0.2 Harness."""

    def test_reset_observe_and_jpeg_views(self):
        with MuJoCoEnv() as env:
            obs = env.reset()
            self.assertEqual([v.name for v in obs.views], ["third_person", "wrist"])
            for v in obs.views:
                self.assertTrue(v.jpeg_bytes.startswith(b"\xff\xd8"))
                self.assertGreater(len(v.jpeg_bytes), 2000)
            self.assertAlmostEqual(obs.state["opening_mm"], 65.0, delta=2.0)
            xyz = obs.state["xyz_mm_rpy_deg"][:3]
            self.assertAlmostEqual(xyz[0], 220.0, delta=3.0)
            self.assertAlmostEqual(xyz[1], 0.0, delta=3.0)
            self.assertAlmostEqual(xyz[2], 200.0, delta=3.0)

    def test_validation_errors_return_actionable_hints(self):
        with MuJoCoEnv() as env:
            env.reset()
            r0 = env.move(forward_cm=0, left_cm=0, up_cm=0)
            self.assertFalse(r0.ok)
            self.assertFalse(r0.data["command_sent"])
            self.assertIn("10 cm", r0.hint or "")

            r1 = env.move(forward_cm=8, left_cm=8)
            self.assertFalse(r1.ok)
            self.assertFalse(r1.data["command_sent"])
            self.assertTrue(r1.hint)

            r2 = env.move(up_cm=-9)
            self.assertTrue(r2.ok)
            r3 = env.move(up_cm=-9)
            self.assertTrue(r3.ok)
            r4 = env.move(up_cm=-5)
            self.assertFalse(r4.ok)
            self.assertIn("workspace", (r4.error or "").lower())
            self.assertIn("workspace", (r4.hint or "").lower())

            r5 = env.rotate_yaw(degrees=60)
            self.assertFalse(r5.ok)
            self.assertIn("[-45, 45]", r5.hint or "")

            r6 = env.grip(action="invalid")
            self.assertFalse(r6.ok)
            self.assertIn("close", r6.hint or "")

    def test_real_pick_and_place_physics_and_stall_detection(self):
        with MuJoCoEnv() as env:
            env.reset()
            block_init = env.body_position_mm("red_block")
            zone_pos = env.body_position_mm("target_zone")

            empty_close = env.grip(action="close")
            self.assertTrue(empty_close.ok)
            self.assertFalse(empty_close.data["stalled"])
            self.assertFalse(empty_close.data["grasped"])
            self.assertLess(empty_close.data["opening_mm"], 3.0)
            self.assertEqual(len(empty_close.views), 2)

            self.assertTrue(env.grip(action="open").ok)
            self.assertTrue(env.move(forward_cm=3.0, left_cm=6.0).ok)
            self.assertTrue(env.move(left_cm=5.0).ok)
            self.assertTrue(env.move(up_cm=-9.0).ok)
            self.assertTrue(env.move(up_cm=-8.6).ok)

            grasp = env.grip(action="close")
            self.assertTrue(grasp.ok)
            self.assertTrue(grasp.data["stalled"])
            self.assertTrue(grasp.data["grasped"])
            self.assertGreater(grasp.data["opening_mm"], 30.0)

            self.assertTrue(env.move(up_cm=10.0).ok)
            block_lifted = env.body_position_mm("red_block")
            self.assertGreater(block_lifted[2], block_init[2] + 60.0)

            for _ in range(3):
                self.assertTrue(env.move(left_cm=-8.0).ok)

            self.assertTrue(env.move(up_cm=-9.5).ok)
            rel = env.grip(action="open")
            self.assertTrue(rel.ok)
            self.assertFalse(rel.data["stalled"])
            self.assertFalse(rel.data["grasped"])
            self.assertTrue(env.move(up_cm=8.0).ok)

            block_final = env.body_position_mm("red_block")
            self.assertLess(abs(block_final[0] - zone_pos[0]), 55.0)
            self.assertLess(abs(block_final[1] - zone_pos[1]), 55.0)
            self.assertLess(block_final[2], 35.0)

    def test_v02_harness_session_zero_modification(self):
        with tempfile.TemporaryDirectory() as tmpdir, MuJoCoEnv() as env:
            tmp = Path(tmpdir)
            model = Mock()
            model.respond.side_effect = [
                Reply("", [dict(id="pb1", name="read_playbook", args={"name": "tabletop_pick_and_place"})],
                      {"role": "assistant", "content": ""}, usage={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}),
                Reply("", [
                    dict(id="m1", name="move", args={"forward_cm": 2.0}),
                    dict(id="m2", name="move", args={"left_cm": 2.0}),
                    dict(id="m3", name="move", args={"up_cm": -2.0}),
                ], {"role": "assistant", "content": ""}, usage={"input_tokens": 150, "output_tokens": 30, "total_tokens": 180}),
                Reply("Done.", [], {"role": "assistant", "content": "Done."},
                      usage={"input_tokens": 160, "output_tokens": 10, "total_tokens": 170}),
                Reply("", [dict(id="c1", name="capture_views", args={})],
                      {"role": "assistant", "content": ""}, usage={"input_tokens": 170, "output_tokens": 15, "total_tokens": 185}),
                Reply("Verified done.", [], {"role": "assistant", "content": "Verified done."},
                      usage={"input_tokens": 190, "output_tokens": 15, "total_tokens": 205}),
            ]
            traj_path = tmp / "trajectory.jsonl"
            with traj_path.open("w", encoding="utf8") as log:
                session = Session(env, model, tmp, log, max_steps=15, max_blind_actions=2)
                ok = session.run("inspect and shift the gripper slightly")
            self.assertTrue(ok)
            self.assertTrue((tmp / "step_01_third_person.jpg").exists())
            self.assertTrue((tmp / "step_01_wrist.jpg").exists())
            self.assertTrue((tmp / "step_02_third_person.jpg").exists())

            rows = [json.loads(line) for line in traj_path.read_text(encoding="utf8").splitlines()]
            self.assertTrue(any(r["event"] == "guard" and r["kind"] == "blind_budget_exceeded" for r in rows))
            self.assertTrue(any(r["event"] == "guard" and r["kind"] == "finish_gate_no_fresh_view" for r in rows))
            self.assertEqual(rows[-1]["event"], "end")
            self.assertEqual(rows[-1]["reason"], "model_finished")

            summary = aggregate(discover_logs([tmp]))
            self.assertEqual(summary["runs"], 1)
            self.assertEqual(summary["finished_rate"], 1.0)
            self.assertEqual(summary["total_tokens"], 860)
