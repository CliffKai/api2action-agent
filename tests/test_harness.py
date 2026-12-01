"""Unit tests for API2Action Agent core harness components."""
from __future__ import annotations

from http.client import RemoteDisconnected
import io
import json
import os
from pathlib import Path
import ssl
import tempfile
from threading import Thread
import time
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from api2action_agent.base import CameraView, EnvSpec, Observation, PlaybookSpec, ToolResult, ToolSpec
from api2action_agent.context import TaskState, compact_history
from api2action_agent.eval_summary import aggregate, discover_logs
from api2action_agent.guard import StallDetector
from api2action_agent.piper_motion import MAX_MOVE_TILT_DEG, yaw_rotation_tilt_limit
from api2action_agent.prompt import CORE_HARNESS_POLICY, build_system_prompt, load_playbooks
from api2action_agent.providers import Model, Reply, parse, payload
from api2action_agent.session import Session


def _view(name: str = "wrist") -> list[CameraView]:
    return [CameraView(name, b"jpeg-bytes", 1.0)]


class _FakeHttpResponse(io.BytesIO):
    def __init__(self, body: bytes, content_type: str = "text/event-stream; charset=utf-8") -> None:
        super().__init__(body)
        self.headers = {"Content-Type": content_type}
        self._sock = Mock()

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args) -> None:
        self.close()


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

        # Verify older assistant turns strip reasoning_content immediately in payload() while keeping latest
        hist = [
            dict(kind="user", text="t", state={}, obs=None),
            dict(
                kind="assistant",
                reply=Reply("", [{"id": "c1", "name": "move", "args": {}}], {"role": "assistant", "content": "", "reasoning_content": "huge old thought"}),
                results=[{"id": "c1", "name": "move", "status": {"ok": True, "data": {}}, "obs": None}],
            ),
            dict(
                kind="assistant",
                reply=Reply("", [{"id": "c2", "name": "move", "args": {}}], {"role": "assistant", "content": "", "reasoning_content": "latest thought"}),
                results=[{"id": "c2", "name": "move", "status": {"ok": True, "data": {}}, "obs": None}],
            ),
        ]
        oa_body = payload("openai", "m", self.spec, hist, {}, reasoning_effort="medium")
        self.assertEqual(oa_body["reasoning_effort"], "medium")
        assistant_msgs = [m for m in oa_body["messages"] if m.get("role") == "assistant"]
        self.assertNotIn("reasoning_content", assistant_msgs[0])
        self.assertEqual(assistant_msgs[1]["reasoning_content"], "latest thought")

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

    def test_sse_streaming_openai_claude_and_gemini(self):
        openai_sse = (
            ": OPENROUTER PROCESSING\n\n"
            'data: {"choices":[{"delta":{"role":"assistant","reasoning_content":"check ","content":"Moving "}}]}\n\n'
            'data: {"choices":[{"delta":{"reasoning_content":"rim.","content":"down.","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"move","arguments":"{\\"up_cm\\":"}}]}}]}\n\n'
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":" -4}"}},{"index":1,"id":"call_2","type":"function","function":{"name":"capture_views","arguments":""}}]}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":8000,"completion_tokens":120,"total_tokens":9500}}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")

        model_oa = Model("openai", "gpt-test", api_key="k", base_url="https://example.com/v1")
        self.assertEqual(model_oa.timeout, 300.0)
        self.assertEqual(model_oa.idle_timeout, 90.0)
        self.assertTrue(model_oa.stream)
        fake_resp = _FakeHttpResponse(openai_sse)
        with patch("api2action_agent.providers.urlopen", return_value=fake_resp) as m_open:
            rep = model_oa.respond(self.spec, [], {})
            sent_req = m_open.call_args[0][0]
            sent_json = json.loads(sent_req.data.decode("utf-8"))
            self.assertTrue(sent_json["stream"])
            self.assertEqual(sent_json["stream_options"], {"include_usage": True})
        fake_resp._sock.settimeout.assert_called_once_with(90.0)
        self.assertEqual(rep.text, "Moving down.")
        self.assertEqual(rep.replay["reasoning_content"], "check rim.")
        self.assertEqual(
            rep.calls,
            [
                {"id": "call_1", "name": "move", "args": {"up_cm": -4}},
                {"id": "call_2", "name": "capture_views", "args": {}},
            ],
        )
        self.assertEqual(rep.usage, {"input_tokens": 8000, "output_tokens": 120, "total_tokens": 9500})

        claude_sse = (
            "event: message_start\n"
            'data: {"type":"message_start","message":{"usage":{"input_tokens":400,"output_tokens":1}}}\n\n'
            "event: ping\n"
            'data: {"type":"ping"}\n\n'
            "event: content_block_start\n"
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}\n\n'
            "event: content_block_delta\n"
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan..."}}\n\n'
            "event: content_block_delta\n"
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_abc"}}\n\n'
            "event: content_block_start\n"
            'data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n\n'
            "event: content_block_delta\n"
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Grip now"}}\n\n'
            "event: content_block_start\n"
            'data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"tu_1","name":"grip","input":{}}}\n\n'
            "event: content_block_delta\n"
            'data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"action\\":"}}\n\n'
            "event: content_block_delta\n"
            'data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\\"close\\"}"}}\n\n'
            "event: message_delta\n"
            'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":55}}\n\n'
            "event: message_stop\n"
            'data: {"type":"message_stop"}\n\n'
        ).encode("utf-8")

        model_cl = Model("claude", "claude-test", api_key="k", timeout=240)
        self.assertEqual(model_cl.timeout, 240.0)
        with patch("api2action_agent.providers.urlopen", return_value=_FakeHttpResponse(claude_sse)):
            rep_cl = model_cl.respond(self.spec, [], {})
        self.assertEqual(rep_cl.text, "Grip now")
        self.assertEqual(rep_cl.calls, [{"id": "tu_1", "name": "grip", "args": {"action": "close"}}])
        self.assertEqual(rep_cl.replay["content"][0]["signature"], "sig_abc")
        self.assertEqual(rep_cl.usage, {"input_tokens": 400, "output_tokens": 55, "total_tokens": 455})

        gemini_sse = (
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"think 1 ","thought":true}]}}]}\n\n'
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"think 2","thought":true,"thoughtSignature":"ts_1"}]}}]}\n\n'
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Aligning "}]}}]}\n\n'
            'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"gripper."},{"functionCall":{"id":"fc_1","name":"move","args":{"forward_cm":1}},"thoughtSignature":"ts_2"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":500,"candidatesTokenCount":30,"totalTokenCount":750}}\n\n'
        ).encode("utf-8")

        model_gm = Model("gemini", "gemini-test", api_key="k")
        with patch("api2action_agent.providers.urlopen", return_value=_FakeHttpResponse(gemini_sse)) as m_gm:
            rep_gm = model_gm.respond(self.spec, [], {})
            self.assertIn(":streamGenerateContent?alt=sse", m_gm.call_args[0][0].full_url)
        self.assertEqual(rep_gm.text, "Aligning gripper.")
        self.assertEqual(rep_gm.calls, [{"id": "fc_1", "wire_id": "fc_1", "name": "move", "args": {"forward_cm": 1}}])
        self.assertEqual(rep_gm.replay["parts"][0], {"text": "think 1 think 2", "thought": True, "thoughtSignature": "ts_1"})
        self.assertEqual(rep_gm.replay["parts"][2]["thoughtSignature"], "ts_2")
        self.assertEqual(rep_gm.usage, {"input_tokens": 500, "output_tokens": 30, "total_tokens": 750})

    def test_streaming_json_fallback_no_first_byte_retry_and_abort(self):
        plain_json = json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "fallback ok"}}],
        }).encode("utf-8")
        model = Model("openai", "gpt-test", api_key="k")
        with patch(
            "api2action_agent.providers.urlopen",
            return_value=_FakeHttpResponse(plain_json, content_type="application/json"),
        ):
            self.assertEqual(model.respond(self.spec, [], {}).text, "fallback ok")

        # OpenAI 400 rejecting stream_options retries automatically without stream_options
        err_fp = io.BytesIO(b'{"error":{"message":"Unknown parameter: stream_options"}}')
        err_400 = HTTPError("https://example.com/v1/chat/completions", 400, "Bad Request", hdrs=None, fp=err_fp)
        ok_sse = (
            'data: {"choices":[{"delta":{"role":"assistant","content":"retried ok"},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")
        with patch("api2action_agent.providers.urlopen", side_effect=[err_400, _FakeHttpResponse(ok_sse)]) as m_retry:
            self.assertEqual(model.respond(self.spec, [], {}).text, "retried ok")
            second_body = json.loads(m_retry.call_args_list[1][0][0].data.decode("utf-8"))
            self.assertTrue(second_body["stream"])
            self.assertNotIn("stream_options", second_body)

        # First-byte read timeout fails fast WITHOUT resending 3 times!
        class _FirstByteTimeoutStream(_FakeHttpResponse):
            def readline(self, size: int = -1) -> bytes:
                raise TimeoutError("The read operation timed out")

        with patch("api2action_agent.providers.urlopen", return_value=_FirstByteTimeoutStream(b"")) as m_to:
            with self.assertRaisesRegex(TimeoutError, "waiting for initial response"):
                model.respond(self.spec, [], {})
            self.assertEqual(m_to.call_count, 1)

        # Transient SSL EOF error and truncated SSE stream retry cleanly
        truncated_sse = b'data: {"choices":[{"delta":{"content":"half"}}]}\n\n'
        with (
            patch(
                "api2action_agent.providers.urlopen",
                side_effect=[ssl.SSLError("EOF"), _FakeHttpResponse(truncated_sse), _FakeHttpResponse(ok_sse)],
            ) as m_ssl,
            patch("api2action_agent.providers.time.sleep"),
        ):
            self.assertEqual(model.respond(self.spec, [], {}).text, "retried ok")
            self.assertEqual(m_ssl.call_count, 3)

        # Model.abort() forcefully closes an in-flight blocked stream from another thread
        stop_flag = False

        class _BlockingStream(_FakeHttpResponse):
            def __init__(self) -> None:
                super().__init__(b"")
                self.unblocked = False

            def close(self) -> None:
                self.unblocked = True
                super().close()

            def readline(self, size: int = -1) -> bytes:
                deadline = time.monotonic() + 5.0
                while not self.unblocked and time.monotonic() < deadline:
                    time.sleep(0.02)
                raise OSError("Socket closed")

        blocking_resp = _BlockingStream()
        abort_model = Model("openai", "gpt-test", api_key="k", should_stop=lambda: stop_flag)

        def trigger_abort() -> None:
            nonlocal stop_flag
            time.sleep(0.08)
            stop_flag = True
            abort_model.abort()

        t = Thread(target=trigger_abort, daemon=True)
        t.start()
        t0 = time.monotonic()
        with patch("api2action_agent.providers.urlopen", return_value=blocking_resp):
            with self.assertRaisesRegex(ValueError, "任务已停止"):
                abort_model.respond(self.spec, [], {})
        self.assertLess(time.monotonic() - t0, 1.0)

        with patch.dict(os.environ, {"API2ACTION_HTTP_TIMEOUT": "420", "API2ACTION_STREAM": "0", "API2ACTION_REASONING_EFFORT": "low"}):
            env_model = Model("openai", "gpt-test", api_key="k")
            self.assertEqual(env_model.timeout, 420.0)
            self.assertFalse(env_model.stream)
            self.assertEqual(env_model.reasoning_effort, "low")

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
