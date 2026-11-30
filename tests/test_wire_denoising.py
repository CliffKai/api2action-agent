"""Unit tests for wire-level denoising, static system prompt caching, reasoning stripping, and explicit finish."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from api2action_agent.base import CameraView, EnvSpec, Observation, ToolResult, ToolSpec
from api2action_agent.context import TaskState, compact_history, sanitize_state, sanitize_tool_status
from api2action_agent.providers import Reply, payload
from api2action_agent.session import Session


class WireDenoisingTest(unittest.TestCase):
    def test_state_and_tool_status_denoising(self):
        raw_state = {
            "xyz_mm_rpy_deg": [219.95, 0.28, 99.94, 167.911, 69.265, 178.364],
            "opening_mm": 65.12,
            "stalled": False,
            "workspace_mm": {"x": [50, 450], "y": [-250, 250], "z": [20, 350]},
            "joints_deg": [-0.046, 78.519, -49.814, 0.127, 66.298, -0.937],
            "joint_margin_warn": "J3:+2.0deg_to_0",
            "at_home": True,
        }
        clean = sanitize_state(raw_state)
        self.assertEqual(clean["xyz_mm"], [219.9, 0.3, 99.9])
        self.assertEqual(clean["opening_mm"], 65.1)
        self.assertEqual(clean["joint_margin_warn"], "J3:+2.0deg_to_0")
        self.assertTrue(clean["at_home"])
        for dropped in ("xyz_mm_rpy_deg", "joints_deg", "joint_deg", "workspace_mm"):
            self.assertNotIn(dropped, clean)

        ok_move = {
            "ok": True,
            "data": {
                "command_sent": True,
                "before": raw_state,
                "after": raw_state,
                "delta_xyz_mm_rpy_deg": [10.04, -5.02, 0.0, 0.1, -0.2, 0.0],
                "target_xyz_mm": [230.0, -5.0, 99.9],
                "position_error_mm": 0.4,
            },
        }
        clean_move = sanitize_tool_status("move", ok_move)
        self.assertEqual(clean_move["data"]["xyz_mm"], [219.9, 0.3, 99.9])
        self.assertEqual(clean_move["data"]["delta_mm"], [10.0, -5.0, 0.0])
        for dropped in ("before", "after", "command_sent", "target_xyz_mm", "position_error_mm", "joints_deg"):
            self.assertNotIn(dropped, clean_move["data"])

        state_res = sanitize_tool_status("state", {"ok": True, "data": {"after": raw_state}})
        self.assertIn("joint_deg", state_res["data"]["after"])

    def test_static_system_prompt_and_tail_state_header(self):
        spec = EnvSpec("STATIC_ENV", [ToolSpec("move", "Move", {}, mutates_state=True)])
        hist = [dict(kind="user", text="pick bowl", state={"xyz_mm_rpy_deg": [100.0, 0.0, 50.0, 0, 0, 0]}, obs=None)]
        ts = TaskState()
        ts.update_observation({"xyz_mm_rpy_deg": [100.0, 0.0, 50.0, 0, 0, 0], "at_home": True, "boundary_warn": "Y:2mm_to_min(-250)"}, 1)
        header = ts.render_header()
        self.assertIn("at_home=true(call preset(center) first)", header)
        self.assertIn("boundary_warn=Y:2mm_to_min(-250)", header)

        for provider in ("openai", "claude", "gemini"):
            body = payload(provider, "m", spec, hist, {}, system_prompt="STATIC_SYS", state_header=header)
            if provider == "openai":
                self.assertEqual(body["messages"][0]["content"], "STATIC_SYS")
                self.assertIn(header, json.dumps(body["messages"][-1]))
            elif provider == "claude":
                self.assertEqual(body["system"], "STATIC_SYS")
                self.assertIn(header, json.dumps(body["messages"][-1]))
            else:
                self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "STATIC_SYS")
                self.assertIn(header, json.dumps(body["contents"][-1]))

    def test_compact_history_strips_stale_reasoning_traces(self):
        long_hist = [dict(kind="user", text="go", state={}, obs=None)]
        for i in range(1, 10):
            replay = (
                {"role": "assistant", "content": "", "reasoning_content": f"old thought {i}"}
                if i % 2 == 1
                else {"role": "model", "parts": [{"thought": True, "text": f"gem thought {i}"}, {"text": "ok"}]}
            )
            long_hist.append(dict(kind="assistant", reply=Reply("", [], replay), results=[]))
        compacted = compact_history(long_hist, max_full_turns=6, keep_recent=3)
        self.assertNotIn("reasoning_content", compacted[1]["reply"].replay)
        self.assertFalse(any(p.get("thought") for p in compacted[2]["reply"].replay["parts"]))
        self.assertIn("reasoning_content", compacted[-1]["reply"].replay)

    def test_thinking_turns_and_explicit_finish_tool(self):
        spec = EnvSpec(
            "Test arm.",
            [
                ToolSpec("move", "Move", {}, checkpoint=False, mutates_state=True),
                ToolSpec("capture_views", "Capture", {}, checkpoint=False, mutates_state=False),
            ],
        )
        view = [CameraView("wrist", b"jpeg", 1.0)]
        env = Mock()
        env.describe.return_value = spec
        env.reset.return_value = Observation({"opening_mm": 50.0}, view)
        env.call_tool.side_effect = [
            ToolResult(True, data={"after": {"opening_mm": 50.0}}),
            ToolResult(True, views=view),
        ]
        model = Mock()
        model.respond.side_effect = [
            Reply("I see the bowl to the left; I will shift left first.", [], {"role": "assistant", "content": "think"}),
            Reply("Moving left now.", [dict(id="m1", name="move", args={})], {"role": "assistant", "content": ""}),
            Reply("", [dict(id="f1", name="finish", args={"status": "success", "summary": "done"})], {"role": "assistant", "content": ""}),
            Reply("", [dict(id="c1", name="capture_views", args={}),
                       dict(id="f2", name="finish", args={"status": "success", "summary": "Verified."})],
                  {"role": "assistant", "content": ""}),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            log = io.StringIO()
            session = Session(env, model, Path(tmpdir), log, max_steps=10, max_thinking_turns=2)
            self.assertIn("finish", session.tools)
            self.assertTrue(session.run("put bowl on plate"))
            rows = [json.loads(line) for line in log.getvalue().splitlines()]
            self.assertTrue(any(r["event"] == "thinking" and r["turn"] == 1 for r in rows))
            self.assertTrue(any(r["event"] == "guard" and r["kind"] == "finish_gate_no_fresh_view" for r in rows))
            self.assertEqual(rows[-1]["event"], "end")
            self.assertEqual(rows[-1]["reason"], "model_finished")
            self.assertEqual(rows[-1]["status"], "success")
            self.assertEqual(rows[-1]["steps"], 2)

    def test_explicit_finish_blocked_stops_immediately(self):
        spec = EnvSpec("Test arm.", [ToolSpec("move", "Move", {}, mutates_state=True)])
        env = Mock()
        env.describe.return_value = spec
        env.reset.return_value = Observation({"opening_mm": 50.0}, [CameraView("wrist", b"jpeg", 1.0)])
        env.call_tool.return_value = ToolResult(True, data={})
        model = Mock()
        model.respond.side_effect = [
            Reply("", [dict(id="m1", name="move", args={})], {"role": "assistant", "content": ""}),
            Reply("", [dict(id="f1", name="finish", args={"status": "blocked", "summary": "Target occluded."})],
                  {"role": "assistant", "content": ""}),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            log = io.StringIO()
            session = Session(env, model, Path(tmpdir), log, max_steps=10, max_thinking_turns=2)
            self.assertTrue(session.run("grasp hidden cup"))
            rows = [json.loads(line) for line in log.getvalue().splitlines()]
            self.assertEqual(rows[-1]["event"], "end")
            self.assertEqual(rows[-1]["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
