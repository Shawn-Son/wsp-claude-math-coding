import sys
import tempfile
import unittest
from pathlib import Path

from wsp.controller import Controller, paired_summary
from wsp.io import PROTOCOL, read, write
from wsp.worker_client import WorkerClient

ROOT = Path(__file__).resolve().parent
GRADER = ROOT / "fake_grader.py"


def ids(*numbers):
    return [f"GSM8K/train/{number}" for number in numbers]


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        write(self.root / "gsm8k.json", [{"id": key, "question": "q", "solution": "s", "answer": "42"}
                                         for key in ids(*range(20))])
        write(self.root / "mbpp.json", [{"id": f"mbpp/{i}", "prompt": "p", "entry_point": "f", "reference": "",
                                         "setup": "", "tests": ["assert f() == 1"]} for i in range(4)])
        self.remote = self.root / "remote"
        self.controllers = []

    def tearDown(self):
        for controller in self.controllers:
            controller.close()
        self.temp.cleanup()

    def make(self, domain="math", **options):
        start = lambda name: lambda: WorkerClient([sys.executable, str(ROOT / f"fake_{name}.py"), str(self.remote)])
        controller = Controller(self.root / "session", domain, self.root / f"{'gsm8k' if domain == 'math' else 'mbpp'}.json",
                                start("worker"), start("kernel"), str(self.remote), str(self.root / "cache"),
                                grader=[sys.executable, str(GRADER)] if domain == "coding" else None, **options)
        self.controllers.append(controller)
        return controller

    def generate(self, numbers, **fields):
        return {"type": "generate", "problems": ids(*numbers)} | fields

    def test_paired_statistics(self):
        rows = lambda flags: [{"id": str(i), "sample": 0, "grade": "correct" if flag else "wrong"}
                              for i, flag in enumerate(flags)]
        result = paired_summary(rows([1, 0, 0, 0]), rows([1, 1, 1, 0]))
        self.assertEqual((result["difference"], result["wrong_to_right"], result["right_to_wrong"]), (0.5, 2, 0))
        self.assertAlmostEqual(result["standard_error"], 0.2887, places=4)

    def test_generate_both_reports_models_and_paired_difference(self):
        controller = self.make()
        result = controller.forward_pass("first", self.generate(range(8), model="both"))
        self.assertEqual(result["models"]["original"]["accuracy"], 0.25)
        self.assertEqual(result["models"]["original"]["outcomes"], {"correct": 2, "cut_at_max_tokens": 6})
        self.assertEqual(result["models"]["original"]["from_cache"], 8)
        self.assertEqual(result["models"]["edited"]["outcomes"], {"correct": 4, "wrong_answer": 4})
        self.assertEqual(result["paired"]["difference"], 0.25)
        self.assertAlmostEqual(result["paired"]["standard_error"], 0.1637, places=4)
        self.assertEqual((result["passes_used"], result["passes_left"]), (1, 9))
        self.assertEqual(result["files"], "WORK/passes/01-first/")
        self.assertTrue((self.remote / "work/passes/01-first/grades.json").exists())
        self.assertEqual(len(read(self.root / "session/passes/01-first/outputs.json")), 16)

    def test_eleventh_pass_refused(self):
        controller = self.make()
        for index in range(10):
            controller.forward_pass(f"r{index}", self.generate([0]))
        with self.assertRaisesRegex(ValueError, "All 10 forward passes"):
            controller.forward_pass("r10", self.generate([0]))

    def test_retry_same_request_id_not_charged(self):
        controller = self.make()
        first = controller.forward_pass("same", self.generate([1]))
        self.assertEqual(controller.forward_pass("same", self.generate([1])), first)
        self.assertEqual(len(controller.calls), 1)
        with self.assertRaisesRegex(ValueError, "different request"):
            controller.forward_pass("same", self.generate([2]))

    def test_worker_crash_is_free(self):
        controller = self.make()
        controller.status()
        (self.remote / "CRASH").touch()
        result = controller.forward_pass("c", self.generate([2]))
        self.assertEqual(result["passes_used"], 1)
        self.assertTrue((self.root / "session/restarts.jsonl").exists())

    def test_refuses_request_that_cannot_finish(self):
        controller = self.make(hours=0.4)  # 24 minutes, of which 20 are reserved for the export
        with self.assertRaisesRegex(ValueError, "Refused without charge"):
            controller.forward_pass("big", self.generate(range(20), model="edited"))
        self.assertEqual(controller.calls, {})
        self.assertEqual(controller.forward_pass("small", self.generate(range(20), max_tokens=1000))["pass"], 1)

    def test_limits_on_request_size(self):
        controller = self.make(limits=PROTOCOL["editor"] | {"generations": 8})
        for bad in (self.generate(range(9)), self.generate(range(3), n=3), self.generate([0], n=5),
                    self.generate([0], max_tokens=40000), self.generate([0, 0]), {"type": "train"},
                    self.generate([0], model="best"), {"type": "generate"},
                    self.generate([0], prompts=["x"]), self.generate([0], extra=1)):
            with self.assertRaises(ValueError):
                controller.forward_pass("bad", bad)
        with self.assertRaises(ValueError):
            controller.forward_pass("bad id!", self.generate([0]))
        self.assertEqual(controller.calls, {})

    def test_unknown_problem_refused(self):
        controller = self.make()
        with self.assertRaisesRegex(ValueError, "PRACTICE"):
            controller.forward_pass("x", {"type": "generate", "problems": ["test/precalculus/1.json"]})

    def test_custom_prompts_are_ungraded(self):
        controller = self.make()
        result = controller.forward_pass("p", {"type": "generate", "prompts": ["Say hi"], "model": "both"})
        self.assertNotIn("accuracy", result["models"]["edited"])
        self.assertNotIn("paired", result)

    def test_teacher_forced_and_worker_refusal(self):
        controller = self.make()
        result = controller.forward_pass("t", {"type": "teacher_forced", "texts": ["a b"],
                                               "return": {"hidden_states": [3]}})
        self.assertEqual((result["tokens"], result["hidden_layers"], result["passes_used"]), (5, [3], 1))
        with self.assertRaisesRegex(ValueError, "Refused without charge"):
            controller.forward_pass("t2", {"type": "teacher_forced", "texts": ["a"] * 5})
        self.assertEqual(len(controller.calls), 1)

    def test_code_runs_persist_and_are_capped(self):
        controller = self.make(limits=PROTOCOL["editor"] | {"code_runs": 3})
        controller.run_python("x = 4")
        self.assertEqual(controller.run_python("x + 1")["output"], "5\n")
        self.assertEqual(controller.run_python("1 / 0")["code_runs_left"], 0)
        with self.assertRaisesRegex(ValueError, "3 code runs"):
            controller.run_python("x")
        self.assertEqual(len((self.root / "session/cells.jsonl").read_text().splitlines()), 3)

    def test_kernel_timeout_restarts(self):
        controller = self.make(limits=PROTOCOL["editor"] | {"code_seconds": 1})
        controller.kernel_grace = 0.5
        controller.run_python("kept = 1")
        result = controller.run_python("import time; time.sleep(30)")
        self.assertFalse(result["ok"])
        self.assertIn("restarted", result["output"])
        self.assertIn("NameError", controller.run_python("kept")["output"])
        self.assertEqual(controller.calls, {})

    def test_status_and_finalize(self):
        controller = self.make()
        controller.run_python("save_edit('model.language_model.layers.0.mlp.down_proj.weight')")
        controller.forward_pass("g", self.generate([0]))
        status = controller.status()
        self.assertEqual((status["passes_left"], status["code_runs_used"]), (9, 1))
        self.assertEqual(status["edited_tensors"], ["model.language_model.layers.0.mlp.down_proj.weight"])
        self.assertEqual(controller.finalize()["edited_tensors"], 1)
        record = read(self.root / "session/checkpoint.json")
        self.assertEqual((record["path"], record["auto_finalized"]), (f"{self.remote}/checkpoint", False))
        for call in (lambda: controller.run_python("1"), lambda: controller.forward_pass("h", self.generate([0])),
                     controller.finalize):
            with self.assertRaises(ValueError):
                call()

    def test_continued_session_checks_starting_checkpoint(self):
        controller = self.make(base_sha256="fake-base")
        controller.run_python("save_edit('model.language_model.layers.0.mlp.down_proj.weight')")
        controller.forward_pass("g", self.generate([0]))
        controller.finalize()
        self.assertEqual(read(self.root / "session/checkpoint.json")["base_sha256"], "fake-base")

    def test_wrong_starting_checkpoint_stops_the_session(self):
        controller = self.make(base_sha256="another-model")
        with self.assertRaises(Exception) as caught:
            controller.run_python("1")
        self.assertIn("not the starting checkpoint", str(caught.exception))

    def test_close_auto_finalizes(self):
        controller = self.make()
        controller.status()
        controller.close()
        record = read(self.root / "session/checkpoint.json")
        self.assertEqual((record["path"], record["auto_finalized"], record["tensors"]), (None, True, {}))

    def test_smoke_cannot_finalize(self):
        controller = self.make(smoke=True)
        with self.assertRaises(ValueError):
            controller.finalize()
        controller.close()
        self.assertFalse((self.root / "session/checkpoint.json").exists())

    def test_coding_uses_isolated_grader(self):
        controller = self.make("coding")
        result = controller.forward_pass("code", {"type": "generate", "problems": ["mbpp/0", "mbpp/1"]})
        self.assertEqual(result["models"]["edited"]["outcomes"], {"correct": 1, "syntax_error": 1})


if __name__ == "__main__":
    unittest.main()
