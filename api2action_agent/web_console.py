"""Browser console for a deployment-supplied environment factory."""
import atexit
import base64
from collections import deque
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import argparse
from contextlib import ExitStack
from importlib import import_module
from threading import Event, Lock
from .prompt import build_system_prompt
from uuid import uuid4

from . import profiles as web_profiles
from .providers import Model
from .session import Session, exposed_tools

env_factory = None
gate = Lock()
lock = Lock()
stop = Event()
remote = None
session = None
RECORDS_DIR = Path("trajectories") / "web-console"
events = deque(maxlen=60)
status = dict(target=None, connection=None, tools=[], views=[], state={}, prompt="", playbooks=[], model_request=None, busy=False)


def update(**fields):
    with lock:
        status.update(fields)


def note(event, **fields):
    with lock:
        events.append(dict(event=event, **fields))


def show_views(views):
    update(views=[dict(name=v.name, jpeg=base64.b64encode(v.jpeg_bytes).decode("ascii")) for v in views])


class LocalEnvironment:
    def __init__(self, factory):
        self.stack = ExitStack()
        env = factory()
        if hasattr(env, "__enter__"):
            env = self.stack.enter_context(env)
        elif hasattr(env, "close"):
            self.stack.callback(env.close)
        self.env = env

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


class ConsoleModel(Model):
    def on_request(self, data):
        update(model_request=data)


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


def disconnect():
    global remote, session
    if remote:
        remote.close()
    if session:
        session.log.close()
    remote = session = None
    update(target=None, connection=None, tools=[], views=[], state={}, prompt="", playbooks=[], model_request=None)


atexit.register(disconnect)


def perform(path, body):
    global remote, session
    if path == "profile":
        return web_profiles.save(body)
    if path == "connect":
        target = body["target"]
        if target != "environment":
            raise ValueError("未知环境")
        disconnect()
        with lock:
            events.clear()
        remote = LocalEnvironment(env_factory)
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
            if body.get("profile"):
                saved = web_profiles.load().get(body["profile"])
                if saved is None:
                    raise ValueError("配置已不存在")
                # Only use a stored secret with its saved provider and endpoint.
                body = saved
            model = ConsoleModel(body.get("provider", "openai"), body.get("model") or os.getenv("API2ACTION_MODEL"),
                          api_key=body.get("key"), base_url=body.get("base"))
            if session and (session.model.provider, session.model.model, session.model.url) != (model.provider, model.model, model.url):
                session.log.close()
                session = None
            if not session:
                directory = RECORDS_DIR / uuid4().hex
                directory.mkdir(mode=0o700, parents=True)
                session = OperatorSession(remote, model, directory, (directory / "trajectory.jsonl").open("x", encoding="utf-8"), max_steps)
            session.max_steps = max_steps
            session.model = model
            return {"completed": session.run(instruction)}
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
            return self.send(200, Path(__file__).with_name("console.html").read_bytes(), "text/html")
        if self.path == "/api/profiles":
            return self.send(200, web_profiles.public())
        if self.path == "/api/status":
            with lock:
                result = dict(status, events=list(events))
            return self.send(200, result)
        self.send(404, {})

    def do_POST(self):
        if not self.valid() or self.headers.get_content_type() != "application/json":
            return self.send(403, {})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length < 100000:
                raise ValueError("请求长度无效")
            body = json.loads(self.rfile.read(length))
            if self.path == "/api/stop":
                if body.get("connection") != status["connection"]:
                    raise ValueError("连接已更改")
                stop.set()
                return self.send(200, {"ok": True})
            if not gate.acquire(False):
                return self.send(409, {"error": "环境正忙"})
            try:
                stop.clear()
                update(busy=True)
                result = perform(self.path.removeprefix("/api/"), body)
            finally:
                update(busy=False)
                gate.release()
        except Exception as exc:
            note("error", error=str(exc))
            return self.send(400, {"error": str(exc)})
        self.send(200, result)

    def log_message(self, *args):
        pass



def main():
    global env_factory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True, metavar="MODULE:FACTORY")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    module, _, name = args.env.partition(":")
    if not module or not name:
        parser.error("--env requires MODULE:FACTORY")
    env_factory = getattr(import_module(module), name)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
