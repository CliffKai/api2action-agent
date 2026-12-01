"""Tests for v0.3 unified Controller, local/SSH Target resolution, CLI REPL, Console targets, and MCP Server."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from api2action_agent.base import CameraView, EnvSpec, Observation, PlaybookSpec, ToolResult, ToolSpec
from api2action_agent.controller import Controller
from api2action_agent.mcp_server import McpBridge, serve_stdio
from api2action_agent.runner import handle_repl_command, main as runner_main
from api2action_agent.session import Session
from api2action_agent.targets import (
    JsonRpcWorkerEnv,
    build_remote_worker_command,
    load_saved_targets,
    parse_target_spec,
    remove_target_entry,
    save_target_entry,
)
import api2action_agent.web_console as wc
from api2action_agent.web_console import register_console_targets


class DummySimEnv:
    """Pure-stdlib deterministic environment with views, state mutations, and a playbook."""

    def __init__(self) -> None:
        self.x = 0
        self.closed = False

    def __enter__(self) -> DummySimEnv:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True

    def describe(self) -> EnvSpec:
        return EnvSpec(
            "Dummy 1D slider.",
            [
                ToolSpec(
                    "nudge",
                    "Move slider along x without capturing views.",
                    {"type": "object", "properties": {"dx": {"type": "integer"}}, "required": ["dx"]},
                    checkpoint=False,
                    mutates_state=True,
                ),
                ToolSpec(
                    "capture_views",
                    "Capture fresh wrist view.",
                    {"type": "object", "properties": {}},
                    checkpoint=False,
                    mutates_state=False,
                ),
                ToolSpec(
                    "state",
                    "Read slider state.",
                    {"type": "object", "properties": {}},
                    checkpoint=False,
                    mutates_state=False,
                ),
            ],
            playbooks=[PlaybookSpec("precision_slide", "Align slider carefully.", "Use dx=1 near goal.")],
        )

    def _views(self) -> list[CameraView]:
        return [CameraView("wrist", f"jpeg-x-{self.x}".encode("ascii"), 1.0)]

    def reset(self) -> Observation:
        self.x = 0
        return Observation({"xyz_mm_rpy_deg": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "opening_mm": 40.0}, self._views())

    def observe(self) -> Observation:
        return Observation({"xyz_mm_rpy_deg": [float(self.x), 0.0, 0.0, 0.0, 0.0, 0.0], "opening_mm": 40.0}, self._views())

    def call_tool(self, name: str, args: dict) -> ToolResult:
        if name == "nudge":
            before = [float(self.x), 0.0, 0.0, 0.0, 0.0, 0.0]
            self.x += int(args.get("dx", 0))
            after = [float(self.x), 0.0, 0.0, 0.0, 0.0, 0.0]
            return ToolResult(True, data={"before": {"xyz_mm_rpy_deg": before}, "after": {"xyz_mm_rpy_deg": after}})
        if name == "capture_views":
            return ToolResult(True, data={"x": self.x}, views=self._views())
        if name == "state":
            return ToolResult(True, data={"xyz_mm_rpy_deg": [float(self.x), 0.0, 0.0, 0.0, 0.0, 0.0], "opening_mm": 40.0})
        return ToolResult(False, error=f"unknown tool {name}")


def create_dummy_env() -> DummySimEnv:
    return DummySimEnv()


class UnifiedArchitectureV03Test(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.targets_path = Path(self.tmpdir.name) / "targets.json"
        self._prev_targets_env = os.environ.get("API2ACTION_TARGETS_FILE")
        os.environ["API2ACTION_TARGETS_FILE"] = str(self.targets_path)
        self.addCleanup(self._restore_env)

    def _restore_env(self) -> None:
        if self._prev_targets_env is None:
            os.environ.pop("API2ACTION_TARGETS_FILE", None)
        else:
            os.environ["API2ACTION_TARGETS_FILE"] = self._prev_targets_env

    def test_controller_enforces_guards_and_finish_gate_without_internal_model(self) -> None:
        log = io.StringIO()
        env = DummySimEnv()
        ctrl = Controller(env, Path(self.tmpdir.name) / "ctrl", log, max_steps=10, max_blind_actions=2)
        ctrl.start_instruction("Slide to x=2")

        pb_out = ctrl.execute_tool("read_playbook", {"name": "precision_slide"})
        self.assertTrue(pb_out["status"]["ok"])
        self.assertEqual(ctrl.guard.blind_actions, 0)

        r1 = ctrl.execute_tool("nudge", {"dx": 1})
        r2 = ctrl.execute_tool("nudge", {"dx": 1})
        r3 = ctrl.execute_tool("nudge", {"dx": 1})
        self.assertTrue(r1["status"]["ok"])
        self.assertTrue(r2["status"]["ok"])
        self.assertFalse(r3["status"]["ok"])
        self.assertEqual(r3["status"]["reason"], "visual check required")

        fin_blocked = ctrl.execute_tool("finish", {"status": "success", "summary": "Moved blindly"})
        self.assertFalse(fin_blocked["status"]["ok"])
        self.assertIn("capture_views", fin_blocked["status"]["hint"])

        cap = ctrl.execute_tool("capture_views", {})
        self.assertTrue(cap["status"]["ok"])
        self.assertEqual(cap["blind_actions"], 0)
        self.assertIn("wrist", cap["image_paths"])
        self.assertTrue(Path(cap["image_paths"]["wrist"]).exists())

        fin_ok = ctrl.execute_tool("finish", {"status": "success", "summary": "Verified x=2"})
        self.assertTrue(fin_ok["status"]["ok"])
        self.assertEqual(fin_ok["finished"], {"status": "success", "summary": "Verified x=2"})

        events = [json.loads(line)["event"] for line in log.getvalue().splitlines()]
        self.assertIn("instruction", events)
        self.assertIn("guard", events)
        self.assertIn("end", events)

    def test_target_parsing_saved_registry_and_remote_command_builder(self) -> None:
        cmd = build_remote_worker_command(
            "mujoco-piper",
            remote_python="~/miniconda3/envs/sim/bin/python",
            remote_dir="~/code/API2Action",
        )
        self.assertIn("cd $HOME/code/API2Action", cmd)
        self.assertIn("MUJOCO_GL=egl", cmd)
        self.assertIn("$HOME/miniconda3/envs/sim/bin/python -u -m api2action_agent.web_worker mujoco-piper", cmd)

        hw_cmd = build_remote_worker_command("piper", remote_python="/venv/bin/python")
        self.assertNotIn("MUJOCO_GL", hw_cmd)

        uri_cfg = parse_target_spec(
            "ssh://operator@gpu-box:2222/mujoco-piper?python=~/venv/bin/python&dir=/srv/api2action"
        )
        self.assertTrue(uri_cfg.is_remote)
        self.assertEqual(uri_cfg.host, "operator@gpu-box")
        self.assertEqual(uri_cfg.port, 2222)
        self.assertEqual(uri_cfg.env_spec, "mujoco-piper")
        self.assertEqual(uri_cfg.remote_python, "~/venv/bin/python")
        self.assertEqual(uri_cfg.remote_dir, "/srv/api2action")

        save_target_entry("lab-sim", "ssh://gpu-box/mujoco-piper?python=python3", note="GPU server")
        self.assertIn("lab-sim", load_saved_targets())
        saved_cfg = parse_target_spec("lab-sim")
        self.assertEqual(saved_cfg.host, "gpu-box")
        self.assertEqual(saved_cfg.label, "lab-sim")
        self.assertTrue(remove_target_entry("lab-sim"))
        self.assertNotIn("lab-sim", load_saved_targets())

    def test_jsonrpc_worker_pipe_end_to_end(self) -> None:
        pkg_root = Path(__file__).resolve().parents[1]
        proc_cmd = [
            sys.executable,
            "-c",
            (
                "import os, sys; "
                f"sys.path.insert(0, {str(pkg_root)!r}); "
                "sys.argv = ['web_worker', 'tests.test_entrypoints_v03:create_dummy_env']; "
                "from api2action_agent.web_worker import main; main()"
            ),
        ]
        with JsonRpcWorkerEnv(proc_cmd, env_name="dummy") as remote_env:
            spec = remote_env.describe()
            self.assertEqual(spec.system_prompt, "Dummy 1D slider.")
            obs = remote_env.reset()
            self.assertEqual(obs.views[0].jpeg_bytes, b"jpeg-x-0")
            res = remote_env.call_tool("nudge", {"dx": 3})
            self.assertTrue(res.ok)
            obs2 = remote_env.observe()
            self.assertEqual(obs2.views[0].jpeg_bytes, b"jpeg-x-3")

    def test_mcp_server_stdio_both_framings_and_guardrails(self) -> None:
        bridge = McpBridge(
            output_root=Path(self.tmpdir.name) / "mcp-runs",
            max_steps=10,
            max_blind_actions=1,
            inline_images=True,
        )
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "select_target",
                    "arguments": {"target": f"{__name__}:create_dummy_env"},
                },
            },
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "start_task", "arguments": {"instruction": "Move to x=1"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "nudge", "arguments": {"dx": 1}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "finish", "arguments": {"status": "success", "summary": "premature"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "capture_views", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "finish", "arguments": {"status": "success", "summary": "verified x=1"}},
            },
        ]

        in_buf = io.BytesIO()
        for idx, req in enumerate(requests):
            raw = json.dumps(req).encode("utf-8")
            if idx == 0:
                in_buf.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
            else:
                in_buf.write(raw + b"\n")
        in_buf.seek(0)
        out_buf = io.BytesIO()

        self.assertEqual(serve_stdio(bridge, stdin=in_buf, stdout=out_buf), 0)
        out_bytes = out_buf.getvalue()
        self.assertTrue(out_bytes.startswith(b"Content-Length:"))
        _, _, after_hdr = out_bytes.partition(b"\r\n\r\n")
        hdr_line = out_bytes.splitlines()[0].decode("ascii")
        first_len = int(hdr_line.split(":")[1].strip())
        first_msg = json.loads(after_hdr[:first_len].decode("utf-8"))
        rest_lines = [json.loads(line.decode("utf-8")) for line in after_hdr[first_len:].splitlines() if line.strip()]
        all_replies = {m["id"]: m["result"] for m in [first_msg, *rest_lines]}

        self.assertEqual(set(all_replies), {1, 2, 3, 4, 5, 6, 7, 8})
        tool_names = {t["name"] for t in all_replies[3]["tools"]}
        self.assertTrue({"nudge", "capture_views", "read_playbook", "finish", "select_target"}.issubset(tool_names))
        self.assertTrue(all_replies[6]["isError"])
        img_blocks = [c for c in all_replies[7]["content"] if c["type"] == "image"]
        self.assertEqual(len(img_blocks), 1)
        self.assertEqual(base64.b64decode(img_blocks[0]["data"]), b"jpeg-x-1")
        self.assertFalse(all_replies[8]["isError"])

    def test_cli_repl_commands_and_web_console_async_abort_and_error_logging(self) -> None:
        from examples.counter import Counter, OfflineModel

        log = io.StringIO()
        session = Session(Counter(), OfflineModel(), Path(self.tmpdir.name) / "repl", log, max_steps=5)
        cfg = parse_target_spec("examples.counter:Counter")

        act, _ = handle_repl_command("/status", session, cfg)
        self.assertEqual(act, "handled")
        act, _ = handle_repl_command("/tool read {}", session, cfg)
        self.assertEqual(act, "handled")
        act, new_cfg = handle_repl_command(f"/target {__name__}:create_dummy_env", session, cfg)
        self.assertEqual(act, "switch_target")
        self.assertEqual(new_cfg.env_spec, f"{__name__}:create_dummy_env")
        act, _ = handle_repl_command("/exit", session, cfg)
        self.assertEqual(act, "exit")

        factories = register_console_targets([
            f"Dummy={__name__}:create_dummy_env",
            "RemoteSim=ssh://gpu-host/mujoco-piper",
        ])
        self.assertEqual(list(factories), ["Dummy", "RemoteSim"])
        _ = runner_main

        # Verify async /api/agent background run, instant _abort_active_run(), and trajectory.jsonl error logging
        wc.disconnect()
        wc.env_factories.clear()
        wc.env_factories["Dummy"] = create_dummy_env
        rec_dir = Path(self.tmpdir.name) / "web-records"
        try:
            with patch.object(wc, "RECORDS_DIR", rec_dir):
                wc.perform("connect", {"target": "Dummy", "connection": None})
                conn = wc.status["connection"]
                self.assertTrue(conn)

                class _SlowResp(io.BytesIO):
                    def __init__(self) -> None:
                        super().__init__(b"")
                        self.closed_flag = False
                        self.headers = {"Content-Type": "text/event-stream"}

                    def __enter__(self):
                        return self

                    def __exit__(self, *a):
                        self.close()

                    def close(self) -> None:
                        self.closed_flag = True
                        super().close()

                    def readline(self, size: int = -1) -> bytes:
                        deadline = time.monotonic() + 5.0
                        while not self.closed_flag and time.monotonic() < deadline:
                            time.sleep(0.02)
                        raise OSError("aborted")

                with patch("api2action_agent.providers.urlopen", return_value=_SlowResp()):
                    wc.gate.acquire()
                    wc.stop.clear()
                    wc.update(busy=True)
                    out = wc.perform(
                        "agent",
                        {
                            "connection": conn,
                            "instruction": "Move slider",
                            "provider": "openai",
                            "model": "gpt-test",
                            "key": "sk-test",
                            "max_steps": 5,
                        },
                    )
                    self.assertTrue(out.get("started"))
                    time.sleep(0.08)
                    self.assertTrue(wc.status["busy"])
                    wc._abort_active_run()
                    if wc.agent_thread is not None:
                        wc.agent_thread.join(timeout=2.0)
                    self.assertFalse(wc.status["busy"])

                traj_files = list(rec_dir.glob("*/trajectory.jsonl"))
                self.assertEqual(len(traj_files), 1)
                logged = [json.loads(line) for line in traj_files[0].read_text().splitlines()]
                self.assertEqual(logged[-1]["event"], "error")
                self.assertIn("任务已停止", logged[-1]["error"])
        finally:
            wc.disconnect()
            wc.env_factories.clear()


if __name__ == "__main__":
    unittest.main()
