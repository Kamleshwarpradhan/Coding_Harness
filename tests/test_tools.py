"""Unit tests for tools.py."""

import tempfile
import unittest
from pathlib import Path

import tools


class ToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.orig_root = tools.WORKSPACE_ROOT
        self.tmp = tempfile.TemporaryDirectory()
        tools.WORKSPACE_ROOT = Path(self.tmp.name).resolve()

    def tearDown(self) -> None:
        tools.WORKSPACE_ROOT = self.orig_root
        self.tmp.cleanup()

    def test_workspace_boundary_and_protected_paths(self) -> None:
        self.assertIn("outside the workspace", tools.run_tool("read_file", {"path": "../secret.txt"}))
        self.assertIn(
            "protected path",
            tools.run_tool("write_file", {"path": ".env", "content": "X=1"}, approve_fn=lambda *_: True),
        )
        self.assertIn(
            "protected path",
            tools.run_tool("write_file", {"path": ".sessions/a.json", "content": "{}"}, approve_fn=lambda *_: True),
        )

    def test_write_list_read_and_exact_edit(self) -> None:
        # Approval is fail-closed by default
        self.assertEqual(
            tools.run_tool("write_file", {"path": "app.py", "content": "x = 1\nx = 1\n"}),
            "Error: action denied by user.",
        )

        wrote = tools.run_tool(
            "write_file",
            {"path": "sub/app.py", "content": "x = 1\nx = 1\n"},
            approve_fn=lambda *_: True,
        )
        self.assertIn("Wrote", wrote)

        listing = tools.run_tool("list_files", {})
        self.assertIn("sub/app.py", listing)

        # Ambiguous edit must fail
        dup = tools.run_tool(
            "edit_file",
            {"path": "sub/app.py", "old_text": "x = 1", "new_text": "x = 2"},
            approve_fn=lambda *_: True,
        )
        self.assertIn("matched 2 times", dup)

        # Unique edit succeeds
        ok = tools.run_tool(
            "edit_file",
            {"path": "sub/app.py", "old_text": "x = 1\nx = 1", "new_text": "x = 1\nx = 2"},
            approve_fn=lambda *_: True,
        )
        self.assertIn("Edited", ok)
        self.assertEqual(tools.run_tool("read_file", {"path": "sub/app.py"}), "x = 1\nx = 2\n")

    def test_run_command_and_truncation(self) -> None:
        self.assertEqual(
            tools.run_tool("run_command", {"command": "echo nope"}),
            "Error: action denied by user.",
        )
        out = tools.run_tool(
            "run_command",
            {"command": "python3 -c \"print('ok')\""},
            approve_fn=lambda *_: True,
        )
        self.assertIn("exit_code: 0", out)
        self.assertIn("ok", out)

        capped = tools.truncate_output("z" * 150, limit=50)
        self.assertTrue(capped.startswith("z" * 50))
        self.assertIn("truncated 100 chars", capped)

    def test_schema_validation(self) -> None:
        self.assertIn("unknown tool", tools.run_tool("nope", {}))
        self.assertIn("missing required argument", tools.run_tool("read_file", {}))
        self.assertIn("must be a string", tools.run_tool("read_file", {"path": 123}))
        self.assertIn("unexpected argument", tools.run_tool("read_file", {"path": "a", "extra": "b"}))


if __name__ == "__main__":
    unittest.main()
