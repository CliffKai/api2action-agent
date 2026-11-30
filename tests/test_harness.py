"""Unit tests for API2Action Agent core harness components."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from api2action_agent.base import CameraView, EnvSpec, Observation, PlaybookSpec, ToolResult, ToolSpec
from api2action_agent.context import TaskState, compact_history
from api2action_agent.eval_summary import aggregate, discover_logs
from api2action_agent.guard import StallDetector
from api2action_agent.piper_motion import MAX_MOVE_TILT_DEG, yaw_rotation_tilt_limit
from api2action_agent.prompt import CORE_HARNESS_POLICY, build_system_prompt, load_playbooks
from api2action_agent.providers import Reply, parse, payload
from api2action_agent.session import Session


def _view(name: str = "wrist") -> list[CameraView]:
    return [CameraView(name, b"jpeg-bytes", 1.0)]


class HarnessCoreTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.spec = EnvSpec(
            "Test arm spec.",
            [
                ToolSpec("move", "Move arm", {}, checkpoint=False, mutates_state=True),
                ToolSpec("capture_views", "Capture", {}, checkpoint=False, mutates_state=False),
                ToolSpec("grip", "Grip", {}, checkpoint=True, mutates_state=True),
            ],
            playbooks=[PlaybookSpec("grasp_rod", "Grasp slender objects.", "Step 1: align.")],
        )

    def test_prompt_builder_layers_and_provider_payload(self):
        prompt = build_system_prompt(self.spec)
        self.assertIn("## Core Execution Policy", prompt)
        self.assertIn(CORE_HARNESS_POLICY, prompt)
        self.assertIn("## Environment Specification\nTest arm spec.", prompt)
        self.assertIn("- grasp_rod: Grasp slender objects.", prompt)

        for provider in ("openai", "claude", "gemini"):
            body = payload(provider, "m", self.spec, [], {}, system_prompt="CUSTOM_SYS")
            self.assertIn("CUSTOM_SYS", json.dumps(body))

    def test_parse_usage_across_providers(self):
        r_openai = parse("openai", {
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        })
        self.assertEqual(r_openai.usage, {"input_tokens": 100, "output_tokens": 25, "total_tokens": 125})

        r_claude = parse("claude", {
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 80, "output_tokens": 20},
        })
        self.assertEqual(r_claude.usage, {"input_tokens": 80, "output_tokens": 20, "total_tokens": 100})

        r_gemini = parse("gemini", {
            "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [{"text": "ok"}]}}],
            "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 10, "totalTokenCount": 60},
        })
        self.assertEqual(r_gemini.usage, {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60})

    def test_blind_budget_truncates_batch_after_two_blind_moves(self):
        env = Mock()
        model = Mock()
        env.describe.return_value = self.spec
        env.reset.return_value = Observation({"opening_mm": 50.0}, _view())
        calls = [dict(id=str(i), name="move", args={}) for i in range(4)]
        model.respond.side_effect = [
            Reply("", calls, {"role": "assistant", "content": ""}, usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
            Reply("", [dict(id="c1", name="capture_views", args={})], {"role": "assistant", "content": ""}),
            Reply("done", [], {"role": "assistant", "content": ""}),
        ]
        env.call_tool.side_effect = [
            ToolResult(True, data={"after": {"opening_mm": 50.0}}),
            ToolResult(True, data={"after": {"opening_mm": 50.0}}),
            ToolResult(True, views=_view()),
        ]
        log = io.StringIO()
        session = Session(env, model, Path(self.tmpdir.name), log, max_steps=10, max_blind_actions=2)
        self.assertTrue(session.run("move forward"))
        self.assertEqual(env.call_tool.call_count, 3)
        first_results = session.history[1]["results"]
        self.assertTrue(first_results[0]["status"]["ok"])
        self.assertTrue(first_results[1]["status"]["ok"])
        self.assertTrue(first_results[2]["status"]["skipped"])
        self.assertEqual(first_results[2]["status"]["reason"], "visual check required")
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertTrue(any(r["event"] == "guard" and r["kind"] == "blind_budget_exceeded" for r in rows))

    def test_finish_gate_and_independent_verifier(self):
        env = Mock()
        model = Mock()
        env.describe.return_value = self.spec
        env.reset.return_value = Observation({"opening_mm": 50.0}, _view())
        model.respond.side_effect = [
            Reply("I placed it.", [], {"role": "assistant", "content": "I placed it."}),
            Reply('{"verdict": "fail", "evidence": "still on table", "next_hint": "grasp and move"}', [], {}),
            Reply("", [dict(id="g1", name="grip", args={})], {"role": "assistant", "content": ""}),
            Reply("Now placed.", [], {"role": "assistant", "content": "Now placed."}),
            Reply('{"verdict": "pass", "evidence": "object placed", "next_hint": ""}', [], {}),
        ]
        env.call_tool.return_value = ToolResult(True, data={"stalled": True}, views=_view())
        log = io.StringIO()
        session = Session(env, model, Path(self.tmpdir.name), log, max_steps=10, verify=True)
        self.assertTrue(session.run("place object"))
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        verifiers = [r for r in rows if r["event"] == "verifier_result"]
        self.assertEqual([v["verdict"] for v in verifiers], ["fail", "pass"])

    def test_stall_detector_and_playbook_loader_and_eval_summary(self):
        move = ToolSpec("move", "", {}, mutates_state=True)
        sd = StallDetector(max_consecutive_errors=3, no_progress_window=4)
        self.assertIsNone(sd.on_tool_result(move, {"ok": False, "error": "e1"}, has_views=False))
        self.assertIsNone(sd.on_tool_result(move, {"ok": False, "error": "e2"}, has_views=False))
        self.assertEqual(sd.on_tool_result(move, {"ok": False, "error": "e3"}, has_views=False)["kind"], "consecutive_errors")

        pb_dir = Path(self.tmpdir.name) / "playbooks"
        pb_dir.mkdir()
        (pb_dir / "align.md").write_text("Summary: Align gripper.\nStep 1: center.\n", encoding="utf8")
        pbs = load_playbooks(pb_dir)
        self.assertEqual(len(pbs), 1)
        self.assertEqual(pbs[0].name, "align")
        self.assertEqual(pbs[0].summary, "Align gripper.")

        traj = Path(self.tmpdir.name) / "trajectory.jsonl"
        env = Mock()
        env.describe.return_value = self.spec
        env.reset.return_value = Observation({"opening_mm": 50.0}, _view())
        env.call_tool.return_value = ToolResult(True, views=_view())
        model = Mock()
        model.respond.side_effect = [
            Reply("", [dict(id="p1", name="read_playbook", args={"name": "grasp_rod"})],
                  {"role": "assistant", "content": ""}, usage={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}),
            Reply("Done.", [], {"role": "assistant", "content": "Done."}, usage={"input_tokens": 120, "output_tokens": 10, "total_tokens": 130}),
        ]
        with traj.open("w", encoding="utf8") as log:
            session = Session(env, model, Path(self.tmpdir.name), log, max_steps=5)
            self.assertTrue(session.run("check playbook"))
        summary = aggregate(discover_logs([Path(self.tmpdir.name)]))
        self.assertEqual(summary["runs"], 1)
        self.assertEqual(summary["finished_rate"], 1.0)
        self.assertEqual(summary["total_tokens"], 250)

    def test_piper_motion_tilt_limit(self):
        self.assertEqual(yaw_rotation_tilt_limit(0.0), 8.0)
        self.assertEqual(yaw_rotation_tilt_limit(20.0), 28.0)
        self.assertEqual(yaw_rotation_tilt_limit(52.0), MAX_MOVE_TILT_DEG)


if __name__ == "__main__":
    unittest.main()
