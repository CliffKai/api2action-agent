import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from api2action_agent import Session
from examples.counter import Counter, OfflineModel


class SessionTest(unittest.TestCase):
    def test_offline_tool_result_reaches_model(self):
        with TemporaryDirectory() as directory:
            log = io.StringIO()
            session = Session(Counter(), OfflineModel(), Path(directory), log, max_steps=3)
            self.assertTrue(session.run("Read the counter."))
            events = [json.loads(line) for line in log.getvalue().splitlines()]
            result, = [e for e in events if e["event"] == "tool_result"]
            self.assertEqual(result["status"]["data"], {"count": 7})
            self.assertEqual(events[-1]["reason"], "model_finished")
            self.assertEqual(events[-1]["steps"], 1)
