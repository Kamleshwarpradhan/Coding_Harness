"""Unit tests for context.py."""

import unittest
from types import SimpleNamespace

from google.genai import types

import context


def _user(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def _model(text: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part.from_text(text=text)])


def _fc(name: str, cid: str) -> types.Content:
    return types.Content(
        role="model",
        parts=[types.Part(function_call=types.FunctionCall(name=name, args={"path": "a.py"}, id=cid))],
    )


def _fr(name: str, cid: str, result: str) -> types.Content:
    return types.Content(
        role="user",
        parts=[types.Part.from_function_response(name=name, response={"result": result}, id=cid)],
    )


class ContextTests(unittest.TestCase):
    def test_split_preserves_tool_pairs(self) -> None:
        history = [
            _user("turn 1"),
            _fc("read_file", "c1"),
            _fr("read_file", "c1", "x" * 600),
            _model("ans 1"),
            _user("turn 2"),
            _fc("read_file", "c2"),
            _fr("read_file", "c2", "y" * 600),
            _model("ans 2"),
            _user("turn 3"),
            _model("ans 3"),
        ]
        older, recent = context.split_history_by_user_turns(history, keep_recent_turns=2)
        self.assertEqual(len(older), 4)
        self.assertEqual(len(recent), 6)
        self.assertTrue(context.is_user_prompt(recent[0]))
        self.assertEqual(recent[0].parts[0].text, "turn 2")

    def test_compact_old_tool_outputs_keeps_recent_turns_intact(self) -> None:
        history = [
            _user("turn 1"),
            _fc("read_file", "c1"),
            _fr("read_file", "c1", "x" * 600),
            _model("ans 1"),
            _user("turn 2"),
            _fc("read_file", "c2"),
            _fr("read_file", "c2", "y" * 600),
            _model("ans 2"),
            _user("turn 3"),
            _model("ans 3"),
        ]
        saved = context.compact_old_tool_outputs(history, keep_recent_turns=2, max_old_chars=200)
        self.assertEqual(saved, 600)
        self.assertIn("compacted earlier", history[2].parts[0].function_response.response["result"])
        self.assertEqual(history[2].parts[0].function_response.id, "c1")
        self.assertEqual(history[6].parts[0].function_response.response["result"], "y" * 600)

    def test_stats_and_summarize_older_history(self) -> None:
        stats = context.SessionStats()
        usage_main = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=2000, candidates_token_count=40, total_token_count=2040
        )
        usage_helper = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=300, candidates_token_count=50, total_token_count=350
        )
        stats.record(usage_main)
        fake_client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **kw: SimpleNamespace(
                    text="- Read a.py", usage_metadata=usage_helper
                )
            )
        )
        history = [_user("t1"), _model("a1"), _user("t2"), _model("a2"), _user("t3"), _model("a3")]
        compacted, did = context.summarize_older_history(
            fake_client, "m", history, stats, keep_recent_turns=2
        )
        self.assertTrue(did)
        self.assertEqual(len(compacted), 6)
        self.assertEqual(stats.compactions, 1)
        # Helper call must not overwrite last_prompt_tokens
        self.assertEqual(stats.last_prompt_tokens, 2000)


if __name__ == "__main__":
    unittest.main()
