"""Browser console (Entrypoint A) supporting local environments, saved targets, and remote SSH workers."""
import argparse
import atexit
import base64
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from threading import Event, Lock, Thread
import time
from urllib.parse import urlsplit
from uuid import uuid4

from . import profiles as web_profiles
from .prompt import build_system_prompt
from .providers import Model
from .session import Session, exposed_tools
from .targets import open_target, parse_target_spec
from .web_worker import revision

env_factories = {}
dashboard = None
gate = Lock()
lock = Lock()
stop = Event()
remote = None
session = None
active_model = None
agent_thread = None
RECORDS_DIR = Path("trajectories") / "web-console"
MODULE_ROOT = str(Path(__file__).resolve().parent)
events = deque(maxlen=60)
status = dict(
    target=None,
    connection=None,
    tools=[],
    views=[],
    state={},
    prompt="",
    playbooks=[],
    model_request=None,
    busy=False,
    revision=revision()[:12],
    module_dir=MODULE_ROOT,
)


def update(**fields):
    with lock:
        status.update(fields)


def note(event, **fields):
    with lock:
        events.append(dict(event=event, **fields))


def show_views(views):
    update(views=[dict(name=v.name, jpeg=base64.b64encode(v.jpeg_bytes).decode("ascii")) for v in views])


class ManagedEnvironment:
    """Wraps any local or SSH-bridged `BaseEnv` for the browser console."""

    def __init__(self, factory):
        self.stack = ExitStack()
        env = factory()
        if hasattr(env, "__enter__"):
            env = self.stack.enter_context(env)
        elif hasattr(env, "close"):
            self.stack.callback(env.close)
        self.env = env
        self.revision = getattr(env, "revision", None)

    def describe(self):
        return self.env.describe()

    def observe(self):
        obs = self.env.observe()
        update(state=obs.state)
        show_views(obs.views)
        return obs

    reset = observe

    def reset_scene(self):
        obs = self.env.reset()
        update(state=obs.state)
        show_views(obs.views)

    def call_tool(self, name, args):
        if stop.is_set():
            raise ValueError("任务已停止")
        result = self.env.call_tool(name, args)
        if result.views:
            show_views(result.views)
        if name == "state" and result.ok:
            update(state=result.data)
        return result

    def close(self):
        self.stack.close()


LocalEnvironment = ManagedEnvironment


class ConsoleModel(Model):
    def on_request(self, data):
        update(model_request=data)

    def should_stop(self):
        return stop.is_set()


class OperatorSession(Session):
    def _call_model(self):
        if stop.is_set():
            raise ValueError("任务已停止")
        reply = super()._call_model()
        if stop.is_set():
            raise ValueError("任务已停止")
        return reply

    def record(self, event, **fields):
        super().record(event, **fields)
        note(event, **fields)


def _abort_active_run():
    stop.set()
    with lock:
        model_ref = active_model
    if model_ref is not None and hasattr(model_ref, "abort"):
        model_ref.abort()


def disconnect():
    global remote, session, active_model
    _abort_active_run()
    if remote:
        remote.close()
    if session:
        try:
            session.log.close()
        except Exception:
            pass
    remote = session = active_model = None
    update(target=None, connection=None, tools=[], views=[], state={}, prompt="", playbooks=[], model_request=None)


atexit.register(disconnect)


def _start_agent_background(run_session, run_model, instruction):
    global active_model, agent_thread
    with lock:
        active_model = run_model

    def _worker():
        global active_model
        try:
            run_session.run(instruction)
        except Exception as exc:
            err_text = str(exc)
            try:
                run_session.record("error", error=err_text, active=run_session.active)
            except Exception:
                note("error", error=err_text)
        finally:
            with lock:
                if active_model is run_model:
                    active_model = None
            update(busy=False)
            gate.release()

    t = Thread(target=_worker, name="api2action-console-agent", daemon=True)
    agent_thread = t
    t.start()


def perform(path, body):
    global remote, session
    if path == "profile":
        return web_profiles.save(body)
    if path == "connect":
        target = body["target"]
        if target not in env_factories:
            raise ValueError("未知环境")
        if status["connection"] != body.get("connection"):
            raise ValueError("连接已更改，请刷新页面")
        disconnect()
        with lock:
            events.clear()
        remote = ManagedEnvironment(env_factories[target])
        try:
            remote.observe()
            spec = remote.describe()
        except Exception:
            disconnect()
            raise
        tools = exposed_tools(spec)
        update(target=target, connection=uuid4().hex, tools=[asdict(t) for t in tools],
               prompt=build_system_prompt(spec), playbooks=[asdict(p) for p in spec.playbooks])
    else:
        if not remote or body.get("connection") != status["connection"]:
            raise ValueError("连接已更改，请刷新页面")
        if path == "disconnect":
            disconnect()
        elif path == "reset":
            if session:
                session.log.close()
                session = None
            update(model_request=None)
            remote.reset_scene()
            note("reset", target=status["target"])
        elif path == "observe":
            remote.observe()
        elif path == "tool":
            name, args = body["name"], body["args"]
            if not isinstance(args, dict):
                raise ValueError("参数需要 JSON 对象")
            if name == "read_playbook":
                result = next(p.content for p in remote.describe().playbooks if p.name == args.get("name"))
                note(name, content=result)
                return {"content": result}
            if name not in {t.name for t in remote.describe().tools}:
                raise ValueError("未知工具")
            result = remote.call_tool(name, args)
            data = dict(ok=result.ok, data=result.data, error=result.error, hint=result.hint)
            note(name, args=args, **data)
            return data
        elif path == "agent":
            instruction = body["instruction"].strip()
            if not instruction:
                raise ValueError("请输入任务")
            max_steps = body.get("max_steps", 100)
            if type(max_steps) is not int or max_steps < 1:
                raise ValueError("最大步数必须是正整数")
            req_timeout = body.get("timeout")
            req_effort = body.get("reasoning_effort")
            if body.get("profile"):
                saved = web_profiles.load().get(body["profile"])
                if saved is None:
                    raise ValueError("配置已不存在")
                body = saved
            model = ConsoleModel(
                body.get("provider", "openai"),
                body.get("model") or os.getenv("API2ACTION_MODEL"),
                api_key=body.get("key"),
                base_url=body.get("base"),
                timeout=req_timeout,
                reasoning_effort=req_effort,
            )
            if session and (session.model.provider, session.model.model, session.model.url) != (model.provider, model.model, model.url):
                session.log.close()
                session = None
            if not session:
                directory = RECORDS_DIR / uuid4().hex
                directory.mkdir(mode=0o700, parents=True)
                session = OperatorSession(
                    remote,
                    model,
                    directory,
                    (directory / "trajectory.jsonl").open("x", encoding="utf-8"),
                    max_steps,
                    max_thinking_turns=2,
                )
            session.max_steps = max_steps
            session.model = model
            _start_agent_background(session, model, instruction)
            return {"ok": True, "started": True}
        else:
            raise ValueError("未知接口")
    return {"ok": True}


class Handler(BaseHTTPRequestHandler):
    def send(self, code, data, mime="application/json"):
        raw = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def valid(self):
        host = self.headers.get("Host")
        return bool(host) and self.headers.get("Origin") in (None, "http://" + host, "https://" + host)

    def do_GET(self):
        if not self.valid():
            return self.send(403, {})
        if self.path == "/":
            if dashboard is not None:
                return self.send(200, dashboard, "text/html")
            return self.send(200, Path(__file__).with_name("console.html").read_bytes(), "text/html")
        if dashboard is not None:
            return self.send(404, {})
        if self.path == "/api/profiles":
            return self.send(200, web_profiles.public())
        if self.path == "/api/status":
            with lock:
                result = dict(status, events=list(events), targets=list(env_factories))
            return self.send(200, result)
        self.send(404, {})

    def do_POST(self):
        if dashboard is not None:
            return self.send(404, {})
        if not self.valid() or self.headers.get_content_type() != "application/json":
            return self.send(403, {})
        released_to_bg = False
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length < 100000:
                raise ValueError("请求长度无效")
            body = json.loads(self.rfile.read(length))
            if self.path == "/api/stop":
                if body.get("connection") != status["connection"]:
                    raise ValueError("连接已更改")
                _abort_active_run()
                return self.send(200, {"ok": True})
            if not gate.acquire(False):
                return self.send(409, {"error": "环境正忙"})
            try:
                stop.clear()
                update(busy=True)
                result = perform(self.path.removeprefix("/api/"), body)
                released_to_bg = bool(isinstance(result, dict) and result.get("started"))
            finally:
                if not released_to_bg:
                    update(busy=False)
                    gate.release()
        except Exception as exc:
            note("error", error=str(exc))
            return self.send(400, {"error": str(exc)})
        self.send(200, result)

    def log_message(self, *args):
        pass


def build_dashboard(endpoints):
    options = []
    seen = set()
    for entry in endpoints:
        label, _, url = entry.partition("=")
        parsed = urlsplit(url)
        if not label or label in seen or parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("--endpoint requires a unique NAME=HTTP_URL")
        seen.add(label)
        options.append(f'<option value="{escape(url, quote=True)}">{escape(label)}</option>')
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    return template.replace("<!-- endpoints -->", "".join(options)).encode()


def _target_console_factory(spec_str: str):
    cfg = parse_target_spec(spec_str)

    def _create():
        return open_target(cfg, enable_piper_on_connect=True)

    return _create


def register_console_targets(entries: list[str]) -> dict[str, object]:
    factories: dict[str, object] = {}
    for entry in entries:
        label, sep, spec_str = entry.partition("=")
        if not sep:
            spec_str = entry
            parsed_cfg = parse_target_spec(spec_str)
            label = parsed_cfg.label if len(entries) > 1 else "environment"
        if not label or label in factories or not spec_str:
            raise ValueError("--target/--env requires a unique [NAME=]TARGET_SPEC")
        factories[label] = _target_console_factory(spec_str)
    return factories


def _watch_local_sources(local_revision: str, restart_argv: list[str]) -> None:
    while True:
        time.sleep(2)
        if not gate.acquire(False):
            continue
        try:
            if revision() != local_revision:
                target = status["target"] or ""
                disconnect()
                os.environ["API2ACTION_RECONNECT"] = target
                os.execv(sys.executable, restart_argv)
        except Exception as exc:
            note("reload_error", error=str(exc))
        finally:
            gate.release()


def main(argv=None):
    global dashboard
    env_factories.clear()
    dashboard = None

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--target",
        "--env",
        dest="targets",
        action="append",
        metavar="[NAME=](ENV|ALIAS|MODULE:FACTORY|ssh://HOST/ENV)",
    )
    modes.add_argument("--endpoint", action="append", metavar="NAME=HTTP_URL")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--no-reload", action="store_true", help="Disable automatic source hot-reload when idle")
    args = parser.parse_args(argv)
    try:
        if args.endpoint:
            dashboard = build_dashboard(args.endpoint)
        else:
            env_factories.update(register_console_targets(args.targets or []))
    except (ValueError, ImportError, AttributeError) as exc:
        parser.error(str(exc))

    reconnect_target = os.environ.pop("API2ACTION_RECONNECT", "")
    if reconnect_target and reconnect_target in env_factories:
        try:
            perform("connect", {"target": reconnect_target, "connection": None})
        except Exception as exc:
            note("connection_error", error=str(exc))

    print(
        f"[API2Action Console] http://{args.host}:{args.port} | rev={revision()[:12]} | module={MODULE_ROOT}",
        file=sys.stderr,
        flush=True,
    )
    if argv is None and not args.no_reload:
        restart_cmd = [sys.executable, "-m", "api2action_agent.web_console", *sys.argv[1:]]
        Thread(target=_watch_local_sources, args=(revision(), restart_cmd), daemon=True).start()

    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
