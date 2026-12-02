import unittest

from wsp.launch_editor import build, prompt


class LaunchTests(unittest.TestCase):
    def test_isolation_flags_and_models(self):
        for editor, model in [("sonnet", "claude-sonnet-5-5"), ("opus", "claude-opus-5-5"), ("fable", "claude-fable-5-2")]:
            session, config, command, env = build(editor, "math", 1, "123")
            self.assertEqual(command[command.index("--model") + 1], model)
            self.assertEqual(command[command.index("--tools") + 1], "")
            self.assertEqual(command[command.index("--allowedTools") + 1], "mcp__wsp__*")
            self.assertEqual(command[command.index("--setting-sources") + 1], "")
            self.assertEqual(command[command.index("--max-turns") + 1], "200")
            self.assertIn("--strict-mcp-config", command)
            self.assertEqual(command[command.index("--system-prompt") + 1], prompt("math"))
            self.assertTrue(str(session).endswith(f"runs/editing/{editor}-math-r1"))
        self.assertEqual(env["MCP_TOOL_TIMEOUT"], "3600000")

    def test_smoke_session_is_separate_and_capped(self):
        session, config, _, _ = build("sonnet", "coding", 0, "123", smoke=1024)
        args = config["mcpServers"]["wsp"]["args"]
        self.assertTrue(str(session).endswith("sonnet-coding-r0-smoke"))
        self.assertEqual(args[args.index("--smoke-max-tokens") + 1], "1024")
        self.assertTrue(args[args.index("--remote-session") + 1].endswith("/editing/sonnet-coding-r0-smoke"))

    def test_prompts_identical_apart_from_domain_and_free_of_hints(self):
        math, coding = prompt("math"), prompt("coding")
        self.assertEqual(len(math.splitlines()), len(coding.splitlines()))
        for text in (math, coding):
            self.assertIn("10 passes", text)
            self.assertNotIn("{", text.replace("\\boxed{}", ""))
            for hint in ("layer 15", "layers 15", "Wait", "loop", "repetit"):
                self.assertNotIn(hint, text)


if __name__ == "__main__":
    unittest.main()
