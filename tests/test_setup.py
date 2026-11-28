import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wsp.editor import PracticeSession, editable
from wsp.grade import candidate, math_grade
from wsp.io import digest, write
from wsp.run import partition, run, seed_for


class SetupTests(unittest.TestCase):
    def test_reasoning_partition_and_grading(self):
        self.assertEqual(partition(r"\boxed{3}"), (r"\boxed{3}", ""))
        self.assertEqual(partition("a</think>b</think>c"), ("a</think>b", "c"))
        self.assertEqual(math_grade(r"\boxed{\frac{1}{2}}", "0.5"), "correct")
        self.assertEqual(math_grade(r"\boxed{2}", "3"), "wrong")
        self.assertEqual(math_grade("", "3"), "no_answer")
        self.assertEqual(seed_for("a"), seed_for("a"))

    def test_code_candidate(self):
        self.assertEqual(candidate("def f():\n return 1", "f")[0], "candidate")
        self.assertEqual(candidate("def f(:", "f")[0], "syntax_error")
        self.assertEqual(candidate("def other():\n return 1", "f")[0], "no_code")

    def test_practice_isolation_and_budget(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            rows = [{"id": "train", "prompt": "example"}]
            write(path / "data/practice/gsm8k.json", {"rows": rows, "checksum": digest(rows)})
            session = PracticeSession(path / "editor", path / "data", "math")
            execute = lambda *_: {"ok": True}
            with self.assertRaises(ValueError):
                session.request("x", "generate", ["evaluation"], "base", execute)
            for index in range(10):
                session.request(str(index), "generate", ["train"], "base", execute)
            self.assertEqual(session.request("9", "generate", ["train"], "base", execute), {"ok": True})
            with self.assertRaises(RuntimeError):
                session.request("10", "generate", ["train"], "base", execute)

    def test_tensor_allowlist(self):
        self.assertTrue(editable("model.language_model.layers.15.mlp.down_proj.weight"))
        self.assertFalse(editable("model.language_model.layers.15.input_layernorm.weight"))
        self.assertFalse(editable("lm_head.weight"))
        self.assertFalse(editable("model.language_model.norm.weight"))


    def test_generation_resumes_only_missing_task(self):
        calls = []
        stopped = True

        class Engine:
            def __init__(self, **_):
                pass

            def get_tokenizer(self):
                return SimpleNamespace(apply_chat_template=lambda messages, **_: messages[0]["content"])

            def generate(self, prompts, params, **_):
                nonlocal stopped
                prompt, = prompts
                if prompt.startswith("second") and stopped:
                    stopped = False
                    raise RuntimeError("simulated interruption")
                calls.append(prompt.splitlines()[0])
                record = SimpleNamespace(text=r"work</think> \boxed{2}", token_ids=[1, 2], finish_reason="stop")
                return [SimpleNamespace(outputs=[record])]

        torch = SimpleNamespace(version=SimpleNamespace(cuda="fixture"),
                                cuda=SimpleNamespace(get_device_name=lambda _: "fixture"))
        engine = SimpleNamespace(LLM=Engine, SamplingParams=SimpleNamespace, __version__="fixture")
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"torch": torch, "vllm": engine}):
            root = Path(directory)
            rows = [{"id": name, "prompt": name} for name in ("first", "second")]
            write(root / "data/practice/gsm8k.json", {"rows": rows, "checksum": digest(rows)})
            args = SimpleNamespace(dataset="gsm8k", formal=False, limit=2, max_tokens=16, batch=1,
                                   data=root / "data", output=root / "run", checkpoint=None)
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                run(args)
            run(args)
            run(args)
            self.assertEqual(calls, ["first", "second"])
            self.assertEqual(len(list((args.output / "outputs").glob("*.json"))), 2)
