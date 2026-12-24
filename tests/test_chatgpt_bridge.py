"""Unit tests for StoryForge ChatGPT <-> Antigravity Bridge."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from storyforge.chatgpt_bridge import (
    ChatGPTClient,
    AntigravityClient,
    BridgeState,
    BridgeOrchestrator,
    get_git_diff,
)


class TestChatGPTBridge(unittest.TestCase):

    def test_chatgpt_client_offline_mode(self):
        client = ChatGPTClient(api_key=None)
        self.assertFalse(client.is_live)

        # Test blueprint generation
        blueprint, err = client.send_message("Architectural Blueprint for feature", "Initial strategy")
        self.assertIsNone(err)
        data = json.loads(blueprint)
        self.assertIn("plan", data)
        self.assertIn("acceptance_criteria", data)

        # Test code review: test passed
        review_pass, err = client.send_message("Review", "TEST SUITE: PASSED\nGIT DIFF: modified")
        self.assertIsNone(err)
        data_pass = json.loads(review_pass)
        self.assertTrue(data_pass["approved"])
        self.assertGreaterEqual(data_pass["score"], 80)

        # Test code review: test failed
        review_fail, err = client.send_message("Review", "TEST SUITE: FAILED\nErrors detected")
        self.assertIsNone(err)
        data_fail = json.loads(review_fail)
        self.assertFalse(data_fail["approved"])

    def test_bridge_state_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / ".bridge_state.json"
            state = BridgeState.load_or_create("Optimize Ken Burns", state_file)
            self.assertEqual(state.objective, "Optimize Ken Burns")
            self.assertEqual(state.status, "INITIALIZING")

            state.antigravity_conversation_id = "test-conv-123"
            state.round_history.append({"round": 1, "approved": True, "score": 90})
            state.save()

            self.assertTrue(state_file.is_file())

            # Reload and verify
            reloaded = BridgeState.load_or_create("New objective", state_file)
            self.assertEqual(reloaded.antigravity_conversation_id, "test-conv-123")
            self.assertEqual(len(reloaded.round_history), 1)

    @patch("storyforge.chatgpt_bridge.AntigravityClient.execute_prompt")
    @patch("storyforge.chatgpt_bridge.run_project_tests")
    def test_orchestrator_feedback_loop(self, mock_tests, mock_agy):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / ".bridge_state.json"
            report_file = Path(tmpdir) / "REPORT.md"

            # Round 1: Tests fail -> Rejected by ChatGPT
            # Round 2: Tests pass -> Approved by ChatGPT
            mock_agy.side_effect = [
                ("Implemented initial changes", None),
                ("Fixed test failures", None),
            ]
            mock_tests.side_effect = [
                (False, "AssertionError in test_x"),
                (True, "11 passed"),
                (True, "11 passed"),  # Report check
            ]

            orchestrator = BridgeOrchestrator(
                objective="Verify automated review loop",
                openai_key=None,
                max_review_rounds=3,
                state_file=state_file,
                report_file=report_file,
                start_server=False,
            )

            code = orchestrator.run()
            self.assertEqual(code, 0)
            self.assertEqual(orchestrator.state.status, "APPROVED")
            self.assertEqual(len(orchestrator.state.round_history), 2)
            self.assertFalse(orchestrator.state.round_history[0]["approved"])
            self.assertTrue(orchestrator.state.round_history[1]["approved"])
            self.assertTrue(report_file.is_file())


if __name__ == "__main__":
    unittest.main()
