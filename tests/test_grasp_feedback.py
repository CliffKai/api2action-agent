import unittest

from api2action_agent.context import TaskState, compact_history


class GraspFeedbackTest(unittest.TestCase):
    def test_explicit_feedback_survives_summary_and_legacy_results(self):
        state = TaskState()
        for grasped in (True, False):
            status = {"ok": True, "data": {"grasped": grasped, "stalled": True}}
            state.update_tool_result(status, None)
            self.assertIn(f"last_grasped={str(grasped).lower()}", state.render_header())
            turn = {"kind": "assistant", "results": [{"name": "grip", "status": status}]}
            history = compact_history([{}, turn, {}], max_full_turns=2, keep_recent=1)
            self.assertIs(history[1]["results"][0]["status"]["data"]["grasped"], grasped)
        state.update_tool_result({"ok": True, "data": {"stalled": True}}, None)
        self.assertNotIn("last_grasped=", state.render_header())
