"""Persistent environment over an SSH/stdio JSON-RPC channel."""
import base64
from contextlib import redirect_stdout
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys

from .runner import ENV_REGISTRY


def encode(value):
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    raise TypeError(type(value).__name__)


def revision():
    root = Path(__file__).resolve().parent
    files = sorted(p for p in root.rglob("*")
                   if p.suffix in {".py", ".md", ".xml"} and not p.name.startswith("._"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    wire = sys.stdout
    name = sys.argv[1]
    factory = ENV_REGISTRY["mujoco-piper" if name == "libero-spatial-piper" else name]
    environment = factory()
    if name == "libero-spatial-piper":
        environment.scene_path = Path(
            os.getenv("API2ACTION_LIBERO_SCENE", str(Path.home() / ".api2action-console/scenes/libero-spatial.xml"))
        )
    if name == "piper":
        environment.enable_on_connect = True
    with redirect_stdout(sys.stderr), environment as env:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                op = request["op"]
                if op == "revision":
                    print(json.dumps({"result": revision()}), file=wire, flush=True)
                    continue
                if op == "describe":
                    result = env.describe()
                elif op == "observe":
                    result = env.observe()
                elif op in ("home_start", "home_status", "home_hold") and name == "piper":
                    from .web_home import home_command
                    result = home_command(env, op)
                elif op == "reset" and name != "piper":
                    result = env.reset()
                elif op == "tool":
                    result = env.call_tool(request["name"], request["args"])
                else:
                    raise ValueError("unknown operation")
                response = {"result": asdict(result)}
            except Exception as exc:
                response = {"error": str(exc)}
            print(json.dumps(response, default=encode, allow_nan=False), file=wire, flush=True)


if __name__ == "__main__":
    main()
