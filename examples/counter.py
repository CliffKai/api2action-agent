"""Offline example: ask the environment for a counter reading."""
from pathlib import Path
from tempfile import TemporaryDirectory

from api2action_agent import Reply, Session
from api2action_agent.base import EnvSpec, Observation, ToolResult, ToolSpec


class Counter:
    def describe(self):
        tool = ToolSpec("read_counter", "Read the counter", {"type": "object"}, mutates_state=False)
        return EnvSpec("Read the counter when asked.", [tool])

    def observe(self):
        return Observation({}, [])

    reset = observe

    def call_tool(self, name, args):
        if name != "read_counter":
            return ToolResult(False, error="unknown tool")
        return ToolResult(True, {"count": 7})


class OfflineModel:
    def respond(self, spec, history, images, *, system_prompt, tools):
        if history[-1]["kind"] == "user":
            return Reply("", [{"id": "1", "name": "read_counter", "args": {}}], {})
        result = history[-1]["results"][0]["status"]
        return Reply(f"Counter reads {result['data']['count']}.", [], {})


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        path = Path(directory)
        with (path / "trajectory.jsonl").open("w") as log:
            session = Session(Counter(), OfflineModel(), path, log, max_steps=3)
            raise SystemExit(0 if session.run("Read the counter.") else 1)
