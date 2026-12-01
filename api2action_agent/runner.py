"""Interactive CLI and single-shot runner (Entrypoint C) supporting local and SSH-bridged targets."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
from typing import Any, Mapping

from . import profiles
from .providers import Model
from .session import Session, exposed_tools
from .targets import (
    BUILTIN_ENV_FACTORIES,
    TargetConfig,
    load_saved_targets,
    open_target,
    parse_target_spec,
)

# Retained for backward compatibility with external callers and tests.
ENV_REGISTRY = {
    k: v for k, v in BUILTIN_ENV_FACTORIES.items() if k in ("mujoco", "mujoco-piper", "piper")
}

REPL_HELP = """Commands:
  /help                  Show available REPL commands
  /status                Inspect active target, model, [TaskState], and latest image paths
  /observe               Capture fresh camera views and sensor state
  /reset                 Reset scene and clear conversation history
  /playbooks             List available task SOP playbooks
  /tool <name> [json]    Execute one tool through the unified Controller (e.g. /tool state {})
  /targets               List saved target aliases and built-in environments
  /target <spec>         Switch active target (local env, saved alias, or ssh://host/env)
  /profiles              List saved model API profiles
  /profile <name>        Switch active model API profile
  /exit | /quit          Disconnect and exit"""


def _format_step_brief(step_info: dict[str, Any]) -> str:
    name = step_info.get("name", "?")
    status = step_info.get("status", {})
    dur = step_info.get("duration_s", 0.0)
    if status.get("skipped"):
        return f"  ↷ {name}: skipped ({status.get('reason', 'guarded')})"
    if not status.get("ok"):
        err = status.get("error") or "failed"
        return f"  ✗ step {step_info.get('step', '?')} {name} ({dur:.2f}s): {err}"
    return f"  ✓ step {step_info.get('step', '?')} {name} ({dur:.2f}s)"


def _open_session_bundle(
    target_cfg: TargetConfig,
    model: Model,
    output_root: Path,
    *,
    max_steps: int,
    max_blind_actions: int,
    verify: bool,
    interactive: bool,
) -> tuple[ExitStack, Session, Path]:
    stack = ExitStack()
    try:
        output_root.mkdir(parents=True, exist_ok=True)
        safe_label = target_cfg.label.replace("/", "_").replace(":", "_")
        directory = Path(mkdtemp(prefix=f"{safe_label}-", dir=output_root))
        traj_path = (directory / "trajectory.jsonl").resolve()
        log = stack.enter_context((directory / "trajectory.jsonl").open("x", encoding="utf-8"))
        env = open_target(target_cfg)
        on_step = (lambda info: print(_format_step_brief(info), file=sys.stderr, flush=True)) if interactive else None
        session = Session(
            env,
            model,
            directory,
            log,
            max_steps,
            max_blind_actions=max_blind_actions,
            verify=verify,
            max_thinking_turns=2,
            on_step=on_step,
        )
        session.record(
            "session",
            env=target_cfg.env_spec,
            target=target_cfg.summary(),
            provider=getattr(model, "provider", type(model).__name__),
            model=getattr(model, "model", None),
            max_steps=max_steps,
            max_blind_actions=max_blind_actions,
            verify=verify,
        )
        if hasattr(env, "__enter__"):
            stack.enter_context(env)
        elif hasattr(env, "close"):
            stack.callback(env.close)
        return stack, session, traj_path
    except BaseException:
        stack.close()
        raise


def handle_repl_command(
    line: str,
    session: Session,
    target_cfg: TargetConfig,
    *,
    extra_targets: Mapping[str, Any] | None = None,
) -> tuple[str, Any]:
    """Process a slash command. Returns (action, payload) where action in {'handled', 'exit', 'switch_target'}."""
    parts = line.strip().split(None, 2)
    cmd = parts[0].lower()

    if cmd in ("/exit", "/quit"):
        return "exit", None

    if cmd == "/help":
        print(REPL_HELP, flush=True)
        return "handled", None

    if cmd == "/status":
        snap = session.controller.snapshot()
        prov = getattr(session.model, "provider", type(session.model).__name__)
        mod = getattr(session.model, "model", None)
        model_desc = f"{prov}:{mod}" if mod else str(prov)
        print(f"Target: {target_cfg.summary()}", flush=True)
        print(f"Model:  {model_desc}", flush=True)
        print(snap["task_state"], flush=True)
        if snap["state"]:
            print("State:  " + json.dumps(snap["state"], ensure_ascii=False), flush=True)
        if snap["image_paths"]:
            print("Views:  " + json.dumps(snap["image_paths"], ensure_ascii=False), flush=True)
        return "handled", None

    if cmd == "/observe":
        obs, _ = session.controller.observe()
        snap = session.controller.snapshot()
        print(snap["task_state"], flush=True)
        if snap["image_paths"]:
            print("Views: " + json.dumps(snap["image_paths"], ensure_ascii=False), flush=True)
        else:
            print(json.dumps(obs.state, ensure_ascii=False), flush=True)
        return "handled", None

    if cmd == "/reset":
        session.history.clear()
        session.controller.reset_scene()
        print(f"Scene reset ({target_cfg.summary()}). {session.task_state.render_header()}", flush=True)
        return "handled", None

    if cmd == "/playbooks":
        if not session.spec.playbooks:
            print("No playbooks registered for this target.", flush=True)
        else:
            for pb in session.spec.playbooks:
                print(f"- {pb.name}: {pb.summary}", flush=True)
        return "handled", None

    if cmd == "/tool":
        if len(parts) < 2:
            print("Usage: /tool <name> [json_object]", file=sys.stderr, flush=True)
            return "handled", None
        tool_name = parts[1]
        raw_args = parts[2] if len(parts) > 2 else "{}"
        try:
            parsed_args = json.loads(raw_args)
            if not isinstance(parsed_args, dict):
                raise ValueError("Tool arguments must decode to a JSON object")
            out = session.controller.execute_tool(tool_name, parsed_args)
            print(json.dumps(
                {k: v for k, v in out.items() if k not in ("views", "raw_status")},
                ensure_ascii=False,
                indent=2,
            ), flush=True)
        except Exception as exc:
            print(f"Tool error: {exc}", file=sys.stderr, flush=True)
        return "handled", None

    if cmd == "/targets":
        saved = load_saved_targets()
        if extra_targets:
            for k, v in extra_targets.items():
                saved.setdefault(k, {"spec": str(v), "note": "(preset)"})
        print("Built-in local targets:", ", ".join(sorted(BUILTIN_ENV_FACTORIES)), flush=True)
        if saved:
            print("Saved targets:", flush=True)
            for name, row in sorted(saved.items()):
                spec_str = row.get("spec", row) if isinstance(row, dict) else str(row)
                print(f"  - {name}: {spec_str}", flush=True)
        return "handled", None

    if cmd in ("/target", "/connect"):
        if len(parts) < 2:
            print(f"Active target: {target_cfg.summary()}", flush=True)
            return "handled", None
        new_spec = line.strip().split(None, 1)[1]
        new_cfg = parse_target_spec(new_spec, extra_targets=extra_targets)
        return "switch_target", new_cfg

    if cmd == "/profiles":
        rows = profiles.public()
        if not rows:
            print("No saved profiles. Use `python -m api2action_agent.profiles add ...`.", flush=True)
        else:
            for row in rows:
                print(f"- {row['name']} ({row['provider']}:{row['model']}) [{row['id']}]", flush=True)
        return "handled", None

    if cmd in ("/profile", "/model"):
        if len(parts) < 2:
            print(f"Active model: {session.model.provider}:{session.model.model}", flush=True)
            return "handled", None
        prof_name = line.strip().split(None, 1)[1]
        cur_timeout = getattr(session.model, "timeout", None)
        cur_stream = getattr(session.model, "stream", None)
        cur_effort = getattr(session.model, "reasoning_effort", None)
        session.model = profiles.select(
            prof_name,
            timeout=cur_timeout,
            stream=cur_stream,
            reasoning_effort=cur_effort,
        )
        print(f"Switched model to {session.model.provider}:{session.model.model}", flush=True)
        return "handled", None

    print(f"Unknown command: {cmd}. Type /help for available commands.", file=sys.stderr, flush=True)
    return "handled", None


def main(
    argv: list[str] | None = None,
    *,
    extra_targets: Mapping[str, Any] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instruction", nargs="?")
    parser.add_argument(
        "--target",
        "--env",
        dest="target",
        default="piper",
        help="Target spec: built-in env (piper|mujoco-piper|mujoco), saved alias, module:factory, or ssh://host/env",
    )
    parser.add_argument("--ssh", dest="ssh_host", default="", help="Remote SSH host/alias to run web_worker on")
    parser.add_argument("--remote-python", default="", help="Remote Python path when using --ssh")
    parser.add_argument("--remote-dir", default="", help="Remote project directory when using --ssh")
    parser.add_argument(
        "--provider",
        choices=["openai", "claude", "gemini"],
        default=os.getenv("API2ACTION_PROVIDER", "openai"),
    )
    parser.add_argument("--profile", help="Saved API profile name or ID (overrides provider and model)")
    parser.add_argument("--model", default=os.getenv("API2ACTION_MODEL"))
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="HTTP first-byte timeout in seconds per model request (default: 300 or API2ACTION_HTTP_TIMEOUT)",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional OpenAI reasoning_effort (e.g. low|medium|high or API2ACTION_REASONING_EFFORT)",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable SSE streaming for model API requests (or set API2ACTION_STREAM=0)",
    )
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-blind-actions", type=int, default=2)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Enable independent visual verifier before finishing.",
    )
    parser.add_argument("--output", type=Path, default=Path("trajectories"))
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.max_blind_actions < 1:
        parser.error("--max-blind-actions must be positive")
    stream_opt = False if args.no_stream else None
    try:
        target_cfg = parse_target_spec(
            args.target,
            ssh_host=args.ssh_host or None,
            remote_python=args.remote_python or None,
            remote_dir=args.remote_dir or None,
            extra_targets=extra_targets,
        )
        model = (
            profiles.select(
                args.profile,
                timeout=args.timeout,
                stream=stream_opt,
                reasoning_effort=args.reasoning_effort,
            )
            if args.profile
            else Model(
                args.provider,
                args.model,
                timeout=args.timeout,
                stream=stream_opt,
                reasoning_effort=args.reasoning_effort,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))

    interactive = args.instruction is None
    stack, session, traj_path = _open_session_bundle(
        target_cfg,
        model,
        args.output,
        max_steps=args.max_steps,
        max_blind_actions=args.max_blind_actions,
        verify=args.verify,
        interactive=interactive,
    )
    print(traj_path, flush=True)
    try:
        if args.instruction:
            try:
                return 0 if session.run(args.instruction) else 1
            except KeyboardInterrupt:
                session.record("interrupted", active=session.active, outcome="inspect feedback before resuming")
                return 130
            except Exception as exc:
                session.record("error", error=str(exc), active=session.active)
                print(str(exc), file=sys.stderr)
                return 1

        if sys.stdin.isatty():
            print(
                f"[API2Action CLI] target={target_cfg.summary()} | model={session.model.provider}:{session.model.model} "
                "(type /help for commands)",
                file=sys.stderr,
                flush=True,
            )
        while True:
            try:
                prompt_str = f"[{target_cfg.label}] > " if sys.stdin.isatty() else "> "
                line = input(prompt_str).strip()
            except EOFError:
                break
            except KeyboardInterrupt:
                session.record("interrupted", active=session.active, outcome="inspect feedback before resuming")
                return 130
            if not line:
                continue
            if line.startswith("/"):
                try:
                    action, payload = handle_repl_command(
                        line,
                        session,
                        target_cfg,
                        extra_targets=extra_targets,
                    )
                except Exception as exc:
                    print(f"Command error: {exc}", file=sys.stderr, flush=True)
                    continue
                if action == "exit":
                    break
                if action == "switch_target":
                    new_cfg: TargetConfig = payload
                    cur_model = session.model
                    stack.close()
                    target_cfg = new_cfg
                    stack, session, traj_path = _open_session_bundle(
                        target_cfg,
                        cur_model,
                        args.output,
                        max_steps=args.max_steps,
                        max_blind_actions=args.max_blind_actions,
                        verify=args.verify,
                        interactive=True,
                    )
                    print(f"Switched target to {target_cfg.summary()} -> {traj_path}", flush=True)
                continue
            try:
                session.run(line)
            except KeyboardInterrupt:
                session.record("interrupted", active=session.active, outcome="inspect feedback before resuming")
                return 130
            except Exception as exc:
                session.record("error", error=str(exc), active=session.active)
                print(str(exc), file=sys.stderr)
    finally:
        stack.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
