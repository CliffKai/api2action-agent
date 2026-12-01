"""Unified local and SSH-bridged environment target resolution."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from importlib import import_module
import json
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import NamedTemporaryFile
from types import TracebackType
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, unquote, urlsplit

from .base import BaseEnv, CameraView, EnvSpec, Observation, PlaybookSpec, ToolResult, ToolSpec


def _create_piper_env() -> BaseEnv:
    from .envs.piper_env import PiperEnv
    return PiperEnv(auto_capture=True)


def _create_mujoco_env() -> BaseEnv:
    from .envs.mujoco_env import MuJoCoEnv
    return MuJoCoEnv(auto_capture=True)


def _create_sim_piper_env() -> BaseEnv:
    from .envs.sim_piper import SimPiperEnv
    return SimPiperEnv(auto_capture=True)


def _create_libero_piper_env() -> BaseEnv:
    env = _create_sim_piper_env()
    env.scene_path = Path(  # type: ignore[attr-defined]
        os.getenv("API2ACTION_LIBERO_SCENE", str(Path.home() / ".api2action-console/scenes/libero-spatial.xml"))
    )
    return env


BUILTIN_ENV_FACTORIES: dict[str, Callable[[], BaseEnv]] = {
    "mujoco": _create_mujoco_env,
    "mujoco-piper": _create_sim_piper_env,
    "piper": _create_piper_env,
    "libero-spatial-piper": _create_libero_piper_env,
}

DEFAULT_EXTRA_TARGETS: dict[str, Any] = {}


def register_default_targets(targets: Mapping[str, Any]) -> None:
    """Register process-local fallback target aliases (used by private deployment wrappers)."""
    DEFAULT_EXTRA_TARGETS.update(targets)


def targets_file() -> Path:
    override = os.getenv("API2ACTION_TARGETS_FILE")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "api2action" / "targets.json"


def load_saved_targets() -> dict[str, dict[str, Any]]:
    path = targets_file()
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def save_target_entry(
    name: str,
    spec: str,
    *,
    note: str = "",
) -> dict[str, str]:
    clean_name = name.strip()
    clean_spec = spec.strip()
    if not clean_name or clean_name in BUILTIN_ENV_FACTORIES or ":" in clean_name or "/" in clean_name:
        raise ValueError("Target name must be a non-empty alias distinct from built-in environments and URIs")
    # Validate spec syntax before saving.
    parse_target_spec(clean_spec, resolve_saved=False)
    rows = load_saved_targets()
    entry = {"name": clean_name, "spec": clean_spec, "note": note.strip()}
    rows[clean_name] = entry
    path = targets_file()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(rows, tmp, ensure_ascii=False, indent=2)
        tmp_path = Path(tmp.name)
    os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, path)
    return entry


def remove_target_entry(name: str) -> bool:
    rows = load_saved_targets()
    if name not in rows:
        return False
    rows.pop(name)
    path = targets_file()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(rows, tmp, ensure_ascii=False, indent=2)
        tmp_path = Path(tmp.name)
    os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, path)
    return True


@dataclass(frozen=True)
class TargetConfig:
    """Normalized description of either a local environment or a remote SSH worker."""

    label: str
    kind: str  # "local" | "ssh"
    env_spec: str
    host: str = ""
    port: int | None = None
    remote_python: str = "python3"
    remote_dir: str = ""
    env_vars: dict[str, str] = field(default_factory=dict)
    ssh_options: tuple[str, ...] = ()

    @property
    def is_remote(self) -> bool:
        return self.kind == "ssh"

    @property
    def is_hardware(self) -> bool:
        return self.env_spec == "piper"

    def summary(self) -> str:
        if self.is_remote:
            host_part = f"{self.host}:{self.port}" if self.port else self.host
            return f"ssh://{host_part}/{self.env_spec}"
        return self.env_spec


def _shell_path_expr(raw: str) -> str:
    """Quote a remote path while preserving leading ~/ home expansion on the remote shell."""
    if raw == "~":
        return "$HOME"
    if raw.startswith("~/"):
        return "$HOME/" + shlex.quote(raw[2:])
    return shlex.quote(raw)


def build_remote_worker_command(
    env_spec: str,
    *,
    remote_python: str = "python3",
    remote_dir: str = "",
    env_vars: Mapping[str, str] | None = None,
) -> str:
    merged_env: dict[str, str] = {}
    if env_spec != "piper":
        merged_env["MUJOCO_GL"] = "egl"
    if env_vars:
        for k, v in env_vars.items():
            if k and v is not None:
                merged_env[str(k)] = str(v)
    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(merged_env.items()))
    py_expr = _shell_path_expr(remote_python.strip() or "python3")
    worker_cmd = f"exec {py_expr} -u -m api2action_agent.web_worker {shlex.quote(env_spec)}"
    if env_prefix:
        worker_cmd = f"{env_prefix} {worker_cmd}"
    if remote_dir.strip():
        return f"cd {_shell_path_expr(remote_dir.strip())} && {worker_cmd}"
    return worker_cmd


class JsonRpcWorkerEnv:
    """BaseEnv client talking to `api2action_agent.web_worker` over a persistent stdio pipe."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        env_name: str = "",
        on_views: Callable[[list[CameraView]], None] | None = None,
        on_state: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.command = list(command)
        self.env_name = env_name
        self._on_views = on_views
        self._on_state = on_state
        self._closed = False
        self.proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            self.revision: str = self.rpc("revision")
            info = self.rpc("describe")
            self.spec = EnvSpec(
                info["system_prompt"],
                [ToolSpec(**t) for t in info["tools"]],
                [PlaybookSpec(**p) for p in info.get("playbooks", [])],
            )
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> JsonRpcWorkerEnv:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def rpc(self, op: str, **fields: Any) -> Any:
        if self._closed or self.proc.stdin is None or self.proc.stdout is None:
            raise ConnectionError("Remote worker connection is closed.")
        payload = json.dumps(dict(op=op, **fields), allow_nan=False)
        self.proc.stdin.write(payload + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise ConnectionError("Remote environment exited unexpectedly; check remote worker logs and reconnect.")
        reply = json.loads(line)
        if "error" in reply:
            raise ValueError(reply["error"])
        return reply["result"]

    def describe(self) -> EnvSpec:
        return self.spec

    def _decode_views(self, raw_views: list[dict[str, Any]]) -> list[CameraView]:
        views = [
            CameraView(
                v["name"],
                base64.b64decode(v["jpeg_bytes"]),
                float(v["captured_at_monotonic"]),
            )
            for v in raw_views
        ]
        if views and self._on_views is not None:
            self._on_views(views)
        return views

    def observe(self) -> Observation:
        row = self.rpc("observe")
        views = self._decode_views(row.get("views", []))
        state = row.get("state", {})
        if self._on_state is not None:
            self._on_state(state)
        return Observation(state=state, views=views)

    def reset(self) -> Observation:
        if self.env_name == "piper":
            # Physical hardware starts from the current safe pose rather than teleporting joints.
            return self.observe()
        row = self.rpc("reset")
        views = self._decode_views(row.get("views", []))
        state = row.get("state", {})
        if self._on_state is not None:
            self._on_state(state)
        return Observation(state=state, views=views)

    def call_tool(self, name: str, args: dict[str, Any]) -> ToolResult:
        row = self.rpc("tool", name=name, args=args)
        views = self._decode_views(row.get("views", []))
        data = row.get("data") or {}
        if name == "state" and row.get("ok") and self._on_state is not None:
            self._on_state(data)
        return ToolResult(
            ok=bool(row.get("ok")),
            data=data,
            views=views,
            error=row.get("error"),
            hint=row.get("hint"),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        try:
            self.proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        finally:
            if self.proc.stdout is not None:
                try:
                    self.proc.stdout.close()
                except OSError:
                    pass


class SshWorkerEnv(JsonRpcWorkerEnv):
    """Persistent SSH stdio bridge to a remote `api2action_agent.web_worker` process."""

    DEFAULT_SSH_OPTIONS: tuple[str, ...] = (
        "-T",
        "-oBatchMode=yes",
        "-oConnectTimeout=8",
        "-oServerAliveInterval=15",
        "-oServerAliveCountMax=4",
    )

    def __init__(
        self,
        host: str,
        env_spec: str,
        *,
        port: int | None = None,
        remote_python: str = "python3",
        remote_dir: str = "",
        env_vars: Mapping[str, str] | None = None,
        ssh_options: Sequence[str] = (),
        on_views: Callable[[list[CameraView]], None] | None = None,
        on_state: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if not host.strip():
            raise ValueError("SSH host must not be empty")
        cmd = ["ssh", *self.DEFAULT_SSH_OPTIONS]
        if port is not None:
            cmd.extend(["-p", str(int(port))])
        cmd.extend(ssh_options)
        remote_cmd = build_remote_worker_command(
            env_spec,
            remote_python=remote_python,
            remote_dir=remote_dir,
            env_vars=env_vars,
        )
        cmd.extend([host.strip(), remote_cmd])
        super().__init__(cmd, env_name=env_spec, on_views=on_views, on_state=on_state)


def resolve_local_factory(env_spec: str, *, enable_piper_on_connect: bool = False) -> Callable[[], BaseEnv]:
    if env_spec in BUILTIN_ENV_FACTORIES:
        base_factory = BUILTIN_ENV_FACTORIES[env_spec]

        def _create() -> BaseEnv:
            env = base_factory()
            if enable_piper_on_connect and env_spec == "piper":
                env.enable_on_connect = True  # type: ignore[attr-defined]
            return env

        return _create

    module_name, sep, attr_name = env_spec.partition(":")
    if not sep or not module_name or not attr_name:
        raise ValueError(
            f"Unknown environment target {env_spec!r}. Expected one of {sorted(BUILTIN_ENV_FACTORIES)}, "
            "'module:factory', 'ssh://host/env', or a saved target name."
        )
    factory = getattr(import_module(module_name), attr_name)
    if not callable(factory):
        raise ValueError(f"Target factory {env_spec!r} is not callable")
    return factory


def parse_target_spec(
    spec: str,
    *,
    label: str | None = None,
    ssh_host: str | None = None,
    remote_python: str | None = None,
    remote_dir: str | None = None,
    extra_targets: Mapping[str, Any] | None = None,
    resolve_saved: bool = True,
) -> TargetConfig:
    raw = (spec or "").strip()
    if not raw:
        raise ValueError("Target specification cannot be empty")

    # Explicit --ssh override wraps a local env spec into an SSH target.
    if ssh_host and ssh_host.strip():
        if raw.startswith("ssh://"):
            raise ValueError("Cannot combine --ssh with an ssh:// target URI")
        host_str = ssh_host.strip()
        port = None
        if ":" in host_str and not host_str.startswith("["):
            h_part, _, p_part = host_str.rpartition(":")
            if p_part.isdigit():
                host_str, port = h_part, int(p_part)
        return TargetConfig(
            label=label or raw,
            kind="ssh",
            env_spec=raw,
            host=host_str,
            port=port,
            remote_python=(remote_python or "python3").strip() or "python3",
            remote_dir=(remote_dir or "").strip(),
        )

    # Check caller-supplied, process-registered, or saved local target aliases first.
    if resolve_saved and not raw.startswith("ssh://"):
        preset: Any = None
        if extra_targets and raw in extra_targets:
            preset = extra_targets[raw]
        elif raw in DEFAULT_EXTRA_TARGETS:
            preset = DEFAULT_EXTRA_TARGETS[raw]
        else:
            saved = load_saved_targets()
            if raw in saved:
                preset = saved[raw]
        if preset is not None:
            if isinstance(preset, TargetConfig):
                return preset if not label else TargetConfig(
                    label=label,
                    kind=preset.kind,
                    env_spec=preset.env_spec,
                    host=preset.host,
                    port=preset.port,
                    remote_python=remote_python or preset.remote_python,
                    remote_dir=remote_dir if remote_dir is not None else preset.remote_dir,
                    env_vars=dict(preset.env_vars),
                    ssh_options=preset.ssh_options,
                )
            if isinstance(preset, tuple) and len(preset) in (3, 4):
                # Compatibility tuple: (host, python, env[, remote_dir])
                host = str(preset[0])
                py = str(remote_python or preset[1] or "python3")
                env_name = str(preset[2])
                r_dir = str(remote_dir if remote_dir is not None else (preset[3] if len(preset) == 4 else ""))
                return TargetConfig(
                    label=label or raw,
                    kind="ssh",
                    env_spec=env_name,
                    host=host,
                    remote_python=py,
                    remote_dir=r_dir,
                )
            if isinstance(preset, dict):
                if "spec" in preset:
                    resolved = parse_target_spec(
                        str(preset["spec"]),
                        label=label or raw,
                        remote_python=remote_python,
                        remote_dir=remote_dir,
                        resolve_saved=False,
                    )
                    return resolved
                if preset.get("host"):
                    return TargetConfig(
                        label=label or raw,
                        kind="ssh",
                        env_spec=str(preset["env"]),
                        host=str(preset["host"]),
                        port=int(preset["port"]) if preset.get("port") else None,
                        remote_python=str(remote_python or preset.get("python") or "python3"),
                        remote_dir=str(remote_dir if remote_dir is not None else preset.get("dir", "")),
                    )

    if raw.startswith("ssh://"):
        parsed = urlsplit(raw)
        if not parsed.hostname:
            raise ValueError(f"Invalid SSH target URI {raw!r}: missing hostname")
        host_val = f"{unquote(parsed.username)}@{parsed.hostname}" if parsed.username else parsed.hostname
        env_path = unquote(parsed.path.lstrip("/")).strip()
        if not env_path:
            raise ValueError(f"Invalid SSH target URI {raw!r}: missing environment path (e.g. ssh://host/mujoco-piper)")
        query = parse_qs(parsed.query, keep_blank_values=False)
        py = remote_python or (query.get("python", [None])[0]) or "python3"
        r_dir = remote_dir if remote_dir is not None else (query.get("dir", [""])[0])
        env_vars: dict[str, str] = {}
        if "gl" in query and query["gl"]:
            env_vars["MUJOCO_GL"] = query["gl"][0]
        if "scene" in query and query["scene"]:
            env_vars["API2ACTION_LIBERO_SCENE"] = query["scene"][0]
        return TargetConfig(
            label=label or env_path,
            kind="ssh",
            env_spec=env_path,
            host=host_val,
            port=parsed.port,
            remote_python=py,
            remote_dir=r_dir,
            env_vars=env_vars,
        )

    # Validate local built-in or module:factory format (without importing heavy modules yet if built-in).
    if raw not in BUILTIN_ENV_FACTORIES:
        mod_name, sep, attr = raw.partition(":")
        if not sep or not mod_name or not attr:
            raise ValueError(
                f"Unknown target {raw!r}. Use a built-in env ({', '.join(sorted(BUILTIN_ENV_FACTORIES))}), "
                "'module:factory', 'ssh://host/env', or save an alias via `python -m api2action_agent.targets add`."
            )
    return TargetConfig(
        label=label or raw,
        kind="local",
        env_spec=raw,
    )


def open_target(
    config: TargetConfig | str,
    *,
    enable_piper_on_connect: bool = False,
    on_views: Callable[[list[CameraView]], None] | None = None,
    on_state: Callable[[dict[str, Any]], None] | None = None,
) -> BaseEnv:
    cfg = parse_target_spec(config) if isinstance(config, str) else config
    if cfg.is_remote:
        return SshWorkerEnv(
            cfg.host,
            cfg.env_spec,
            port=cfg.port,
            remote_python=cfg.remote_python,
            remote_dir=cfg.remote_dir,
            env_vars=cfg.env_vars,
            ssh_options=cfg.ssh_options,
            on_views=on_views,
            on_state=on_state,
        )
    factory = resolve_local_factory(cfg.env_spec, enable_piper_on_connect=enable_piper_on_connect)
    return factory()


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Manage saved local/SSH execution targets")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List saved target aliases and built-in environments")

    add_p = sub.add_parser("add", help="Save a named local or SSH target alias")
    add_p.add_argument("name", help="Short alias (e.g. sim, libero, hardware)")
    add_p.add_argument("spec", nargs="?", help="Target URI or env name (e.g. ssh://gpu-box/mujoco-piper)")
    add_p.add_argument("--ssh", dest="ssh_host", help="Remote SSH host or ssh_config alias")
    add_p.add_argument("--env", dest="env_name", default="mujoco-piper", help="Remote environment name (with --ssh)")
    add_p.add_argument("--remote-python", default="", help="Remote Python interpreter path (with --ssh)")
    add_p.add_argument("--remote-dir", default="", help="Remote working directory (with --ssh)")
    add_p.add_argument("--note", default="", help="Optional human-readable note")

    rm_p = sub.add_parser("remove", help="Remove a saved target alias")
    rm_p.add_argument("name")

    args = parser.parse_args()
    if args.command == "list":
        saved = load_saved_targets()
        for name, row in sorted(saved.items()):
            print(name, row.get("spec", ""), row.get("note", ""), sep="\t")
        if not saved:
            print("No saved targets. Built-in local targets:", ", ".join(sorted(BUILTIN_ENV_FACTORIES)))
        return 0
    if args.command == "add":
        if args.ssh_host:
            from urllib.parse import urlencode

            query: dict[str, str] = {}
            if args.remote_python:
                query["python"] = args.remote_python
            if args.remote_dir:
                query["dir"] = args.remote_dir
            q_str = ("?" + urlencode(query)) if query else ""
            spec = f"ssh://{args.ssh_host.strip()}/{args.env_name.strip()}{q_str}"
        elif args.spec:
            spec = args.spec
        else:
            parser.error("Provide either a target SPEC or --ssh HOST")
        entry = save_target_entry(args.name, spec, note=args.note)
        print(f"{entry['name']}\t{entry['spec']}")
        return 0
    if args.command == "remove":
        if not remove_target_entry(args.name):
            parser.error(f"Unknown saved target: {args.name}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
