"""Stdlib Model Context Protocol (MCP) server embedding API2Action into external coding/desktop agents.

Supports Claude Code, Codex, Gemini CLI/App, Antigravity, and Cursor over stdio (both newline-delimited
JSON-RPC 2.0 and Content-Length framed JSON-RPC 2.0), delegating all actions through the unified `Controller`
onto either a local environment or a remote SSH-bridged `web_worker`.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack, redirect_stdout
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
from typing import Any, BinaryIO, Mapping

from .context import sanitize_state
from .controller import Controller
from .targets import BUILTIN_ENV_FACTORIES, TargetConfig, load_saved_targets, open_target, parse_target_spec

DEFAULT_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "api2action-agent", "version": "0.3.0"}


def _management_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "select_target",
            "description": (
                "Connect or switch the active robot/simulation target (local env name like 'mujoco-piper'/'piper', "
                "saved target alias, or 'ssh://host/env?python=...&dir=...'). Initializes the stateful Controller "
                "and returns available tools, environment guidelines, and initial camera observations."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Target spec, saved alias, or ssh:// URI."},
                    "ssh_host": {"type": "string", "description": "Optional SSH host override when target is an env name."},
                    "remote_python": {"type": "string", "description": "Optional remote Python interpreter path."},
                    "remote_dir": {"type": "string", "description": "Optional remote working directory."},
                },
                "required": ["target"],
                "additionalProperties": False,
            },
        },
        {
            "name": "start_task",
            "description": (
                "Begin a new embodied task instruction on the connected target. Resets simulation on first run "
                "(or observes current hardware state), clears stall/gate counters, and returns fresh views."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "instruction": {"type": "string", "description": "Natural-language task goal being executed."},
                    "reset": {"type": "boolean", "description": "Force scene reset before starting."},
                },
                "required": ["instruction"],
                "additionalProperties": False,
            },
        },
        {
            "name": "reset_scene",
            "description": "Reset the simulation scene (or observe current hardware pose) and clear blind/stall counters.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
        {
            "name": "get_status",
            "description": "Return the current [TaskState] header, sanitized sensor state, active target, and saved image paths.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    ]


class McpBridge:
    """Stateful MCP server session wrapping `Controller` + local/SSH `BaseEnv`."""

    def __init__(
        self,
        *,
        output_root: Path = Path("trajectories") / "mcp",
        max_steps: int = 50,
        max_blind_actions: int = 2,
        inline_images: bool = True,
        extra_targets: Mapping[str, Any] | None = None,
    ) -> None:
        self.output_root = Path(output_root)
        self.max_steps = max_steps
        self.max_blind_actions = max_blind_actions
        self.inline_images = inline_images
        self.extra_targets = dict(extra_targets) if extra_targets else {}
        self._stack: ExitStack | None = None
        self.target_config: TargetConfig | None = None
        self.controller: Controller | None = None
        self._log_file: Any = None

    def close(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
        if self._stack is not None:
            try:
                self._stack.close()
            finally:
                self._stack = None
        self.controller = None
        self.target_config = None

    def connect(
        self,
        spec: str,
        *,
        ssh_host: str | None = None,
        remote_python: str | None = None,
        remote_dir: str | None = None,
    ) -> dict[str, Any]:
        cfg = parse_target_spec(
            spec,
            ssh_host=ssh_host,
            remote_python=remote_python,
            remote_dir=remote_dir,
            extra_targets=self.extra_targets,
        )
        self.close()
        stack = ExitStack()
        try:
            raw_env = open_target(cfg, enable_piper_on_connect=True)
            if hasattr(raw_env, "__enter__"):
                env = stack.enter_context(raw_env)
            else:
                if hasattr(raw_env, "close"):
                    stack.callback(raw_env.close)
                env = raw_env
            self.output_root.mkdir(parents=True, exist_ok=True)
            run_dir = Path(mkdtemp(prefix=f"{cfg.label.replace('/', '_')}-", dir=self.output_root))
            log_file = (run_dir / "trajectory.jsonl").open("x", encoding="utf-8")
            ctrl = Controller(
                env,
                run_dir,
                log_file,
                self.max_steps,
                max_blind_actions=self.max_blind_actions,
                verify=False,
            )
            ctrl.record(
                "session",
                entrypoint="mcp",
                target=cfg.summary(),
                max_steps=self.max_steps,
                max_blind_actions=self.max_blind_actions,
            )
            obs, obs_meta = ctrl.observe()
        except BaseException:
            stack.close()
            raise
        self._stack = stack
        self._log_file = log_file
        self.target_config = cfg
        self.controller = ctrl
        abs_paths = (
            {cam: str((ctrl.directory / rel).resolve()) for cam, rel in obs_meta["paths"].items()}
            if obs_meta
            else {}
        )
        return {
            "connected": True,
            "target": cfg.summary(),
            "trajectory_log": str((ctrl.directory / "trajectory.jsonl").resolve()),
            "task_state": ctrl.task_state.render_header(),
            "state": sanitize_state(obs.state, include_joints=True),
            "tools": [t.name for t in ctrl.exposed_tools],
            "playbooks": [{"name": p.name, "summary": p.summary} for p in ctrl.spec.playbooks],
            "system_prompt": ctrl.base_system_prompt,
            "image_paths": abs_paths,
            "views": obs.views,
        }

    def instructions_text(self) -> str:
        if self.controller is not None and self.target_config is not None:
            return (
                f"Active API2Action target: {self.target_config.summary()}\n\n"
                f"{self.controller.base_system_prompt}"
            )
        saved = sorted(set(load_saved_targets()) | set(self.extra_targets))
        avail_saved = f" Saved aliases: {', '.join(saved)}." if saved else ""
        return (
            "API2Action Embodied Control MCP Server. Call `select_target` first to connect to a local environment "
            f"({', '.join(sorted(BUILTIN_ENV_FACTORIES))}) or a remote GPU/robot worker (`ssh://host/env`)."
            + avail_saved
        )

    def list_tools(self) -> list[dict[str, Any]]:
        tools = _management_tools()
        if self.controller is not None:
            existing = {t["name"] for t in tools}
            for t in self.controller.exposed_tools:
                if t.name in existing:
                    continue
                schema = dict(t.parameters) if isinstance(t.parameters, dict) and t.parameters else {
                    "type": "object",
                    "properties": {},
                }
                if "type" not in schema:
                    schema["type"] = "object"
                tools.append({
                    "name": t.name,
                    "description": t.description,
                    "inputSchema": schema,
                })
        return tools

    def _format_tool_result(self, payload: dict[str, Any], *, views: list[Any] | None = None, is_error: bool = False) -> dict[str, Any]:
        body = {k: v for k, v in payload.items() if k not in ("views", "raw_status", "raw_state")}
        content: list[dict[str, Any]] = [
            {"type": "text", "text": json.dumps(body, ensure_ascii=False, indent=2)}
        ]
        if self.inline_images and views:
            for v in views:
                content.append({"type": "text", "text": f"[Camera view: {v.name}]"})
                content.append({
                    "type": "image",
                    "data": base64.b64encode(v.jpeg_bytes).decode("ascii"),
                    "mimeType": "image/jpeg",
                })
        return {"content": content, "isError": bool(is_error)}

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        try:
            if name == "select_target":
                info = self.connect(
                    str(args.get("target", "")),
                    ssh_host=args.get("ssh_host"),
                    remote_python=args.get("remote_python"),
                    remote_dir=args.get("remote_dir"),
                )
                return self._format_tool_result(info, views=info.get("views"), is_error=False)

            if name == "get_status":
                if self.controller is None or self.target_config is None:
                    return self._format_tool_result(
                        {
                            "connected": False,
                            "saved_targets": sorted(set(load_saved_targets()) | set(self.extra_targets)),
                            "builtin_targets": sorted(BUILTIN_ENV_FACTORIES),
                            "hint": "Call select_target(target=...) first.",
                        },
                        is_error=False,
                    )
                snap = self.controller.snapshot()
                snap["connected"] = True
                snap["target"] = self.target_config.summary()
                return self._format_tool_result(snap, views=snap.get("views"), is_error=False)

            if self.controller is None or self.target_config is None:
                return self._format_tool_result(
                    {
                        "ok": False,
                        "error": "No target environment connected.",
                        "hint": "Call select_target(target=...) first or launch mcp_server with --target.",
                    },
                    is_error=True,
                )

            if name == "start_task":
                instruction = str(args.get("instruction", "")).strip()
                if not instruction:
                    raise ValueError("start_task requires a non-empty 'instruction'")
                obs, obs_meta = self.controller.start_instruction(
                    instruction,
                    reset=args.get("reset"),
                )
                abs_paths = (
                    {cam: str((self.controller.directory / rel).resolve()) for cam, rel in obs_meta["paths"].items()}
                    if obs_meta
                    else {}
                )
                return self._format_tool_result(
                    {
                        "ok": True,
                        "target": self.target_config.summary(),
                        "instruction": instruction,
                        "task_state": self.controller.task_state.render_header(),
                        "state": sanitize_state(obs.state, include_joints=False),
                        "image_paths": abs_paths,
                    },
                    views=obs.views,
                    is_error=False,
                )

            if name == "reset_scene":
                obs, obs_meta = self.controller.reset_scene()
                abs_paths = (
                    {cam: str((self.controller.directory / rel).resolve()) for cam, rel in obs_meta["paths"].items()}
                    if obs_meta
                    else {}
                )
                return self._format_tool_result(
                    {
                        "ok": True,
                        "target": self.target_config.summary(),
                        "task_state": self.controller.task_state.render_header(),
                        "state": sanitize_state(obs.state, include_joints=False),
                        "image_paths": abs_paths,
                    },
                    views=obs.views,
                    is_error=False,
                )

            step_out = self.controller.execute_tool(name, args)
            ok = bool(step_out["raw_status"].get("ok"))
            return self._format_tool_result(step_out, views=step_out.get("views"), is_error=not ok)
        except Exception as exc:
            return self._format_tool_result({"ok": False, "error": str(exc)}, is_error=True)

    def handle_rpc(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        msg_id = message.get("id")
        params = message.get("params") or {}

        # JSON-RPC notifications carry no "id" and must not produce a response.
        if msg_id is None:
            return None

        try:
            if method == "initialize":
                client_ver = params.get("protocolVersion")
                proto = client_ver if isinstance(client_ver, str) and client_ver else DEFAULT_PROTOCOL_VERSION
                result: dict[str, Any] = {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": True}},
                    "serverInfo": SERVER_INFO,
                    "instructions": self.instructions_text(),
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                tool_name = params.get("name")
                if not isinstance(tool_name, str) or not tool_name:
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "error": {"code": -32602, "message": "Missing tool name"},
                    }
                result = self.call_tool(tool_name, params.get("arguments"))
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32603, "message": str(exc)},
            }


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    """Read one JSON-RPC message supporting both newline-delimited and Content-Length framing."""
    while True:
        line = stream.readline()
        if not line:
            return None, "line"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            if not body:
                return None, "header"
            return json.loads(body.decode("utf-8")), "header"
        return json.loads(stripped.decode("utf-8")), "line"


def _write_message(stream: BinaryIO, payload: dict[str, Any], mode: str) -> None:
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if mode == "header":
        stream.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def serve_stdio(bridge: McpBridge, stdin: BinaryIO | None = None, stdout: BinaryIO | None = None) -> int:
    in_stream = stdin or sys.stdin.buffer
    out_stream = stdout or sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        try:
            while True:
                msg, mode = _read_message(in_stream)
                if msg is None:
                    break
                response = bridge.handle_rpc(msg)
                if response is not None:
                    _write_message(out_stream, response, mode)
        finally:
            bridge.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the API2Action MCP server over stdio.")
    parser.add_argument("--target", "--env", dest="target", default="",
                        help="Optional initial target (local env, saved alias, or ssh://host/env).")
    parser.add_argument("--ssh", dest="ssh_host", default="",
                        help="Optional SSH host when --target is a remote environment name.")
    parser.add_argument("--remote-python", default="",
                        help="Optional remote Python interpreter path when using --ssh.")
    parser.add_argument("--remote-dir", default="",
                        help="Optional remote directory when using --ssh.")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--max-blind-actions", type=int, default=2)
    parser.add_argument("--no-inline-images", action="store_true",
                        help="Omit base64 image blocks and return local file paths only.")
    parser.add_argument("--output", type=Path, default=Path("trajectories") / "mcp")
    args = parser.parse_args(argv)

    bridge = McpBridge(
        output_root=args.output,
        max_steps=args.max_steps,
        max_blind_actions=args.max_blind_actions,
        inline_images=not args.no_inline_images,
    )
    if args.target:
        with redirect_stdout(sys.stderr):
            bridge.connect(
                args.target,
                ssh_host=args.ssh_host or None,
                remote_python=args.remote_python or None,
                remote_dir=args.remote_dir or None,
            )
    return serve_stdio(bridge)


if __name__ == "__main__":
    raise SystemExit(main())
