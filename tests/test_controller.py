import json
import sys
import tempfile
import unittest
from pathlib import Path

from wsp.controller import Controller
from wsp.editor import PracticeLimitError
from wsp.io import digest, read, write
from wsp.worker_client import WorkerClient

ROOT = Path(__file__).resolve().parent
FAKE = str(ROOT / "fake_worker.py")
GRADER = ROOT / "fake_grader.py"


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        gsm = [{"id": f"GSM8K/train/{i}", "prompt": f"q{i}", "answer": "42"} for i in range(20)]
        mbpp = [{"id": str(i), "prompt": f"p{i}", "entry_point": "f", "reference": "", "setup": "",
                 "tests": ["assert f() == 1"]} for i in range(3)]
        write(self.root / "data/practice/gsm8k.json", {"rows": gsm, "checksum": digest(gsm)})
        write(self.root / "data/practice/mbpp.json", {"rows": mbpp, "checksum": digest(mbpp)})
        self.worker_dir = self.root / "remote"
        self.controllers = []

    def tearDown(self):
        for controller in self.controllers:
            controller.close()
        self.temp.cleanup()

    def make(self, domain="math", smoke=False):
        start = lambda: WorkerClient([sys.executable, FAKE, str(self.worker_dir)])
        grader = [sys.executable, str(GRADER)] if domain == "coding" else None
        controller = Controller(self.root / "session", domain, self.root / "data", start, str(self.worker_dir),
                                grader=grader, smoke=smoke)
        self.controllers.append(controller)
        return controller

    def test_pass_budget_and_eval_ids_rejected(self):
        controller = self.make()
        with self.assertRaises(ValueError):
            controller.practice_generate("bad", ["test/precalculus/1.json"])
        for index in range(10):
            result = controller.practice_generate(f"r{index}", ["GSM8K/train/0"])
        self.assertEqual(result["passes_left"], 0)
        with self.assertRaises(PracticeLimitError):
            controller.practice_generate("r10", ["GSM8K/train/0"])
        with self.assertRaises(ValueError):
            controller.practice_generate("bad id!", ["GSM8K/train/0"])

    def test_retry_same_request_id(self):
        controller = self.make()
        first = controller.practice_generate("same", ["GSM8K/train/1"])
        second = controller.practice_generate("same", ["GSM8K/train/1"])
        self.assertEqual(first["items"], second["items"])
        self.assertEqual(second["passes_used"], 1)
        self.assertEqual(first["items"][0]["grade"], "correct")

    def test_worker_crash_refunds_and_replays(self):
        controller = self.make()
        controller.edit("model.language_model.layers.0.mlp.down_proj.weight",
                        {"op": "add_to_columns", "columns": [0], "vector": [1, 2, 3, 4], "scale": 1.0})
        before = controller.checksum
        (self.worker_dir / "CRASH").touch()
        result = controller.practice_generate("c", ["GSM8K/train/2"])
        self.assertEqual(result["passes_used"], 1)
        journal = read(self.root / "session/passes.json")
        self.assertEqual(journal["refunds"][0]["request_id"], "c")
        self.assertEqual(controller.worker_call("checksum"), before)

    def test_client_ignores_noise_lines(self):
        controller = self.make()
        self.assertEqual(controller.worker_call("ready")["gpu"], "fake")

    def test_summary_excludes_full_text(self):
        controller = self.make()
        ids = [f"GSM8K/train/{i}" for i in range(16)]
        result = controller.practice_generate("big", ids)
        self.assertLess(len(json.dumps(result)), 30000)
        long = next(item for item in result["items"] if item["id"] == "GSM8K/train/7")
        self.assertEqual(long["finish_reason"], "length")
        self.assertLess(long["distinct4_tail"], 0.01)
        page = controller.read_output("big", "GSM8K/train/7", 0, 8000)
        self.assertEqual(len(page["text"]), 8000)
        self.assertGreater(page["total_chars"], 40000)
        with self.assertRaises(ValueError):
            controller.read_output("big", "GSM8K/train/7", 0, 9000)

    def test_probe_uses_saved_output(self):
        controller = self.make()
        controller.practice_generate("g", ["GSM8K/train/3"])
        result = controller.practice_probe("p", ["GSM8K/train/3"], source="g", end=100, capture=64, name="acts")
        self.assertEqual(result["passes_used"], 2)
        with self.assertRaises(ValueError):
            controller.practice_probe("p2", ["GSM8K/train/4"], source="g", end=100, capture=64, name="acts")

    def test_revert_replays_prefix(self):
        controller = self.make()
        name = "model.language_model.layers.0.mlp.down_proj.weight"
        controller.edit(name, {"op": "scale", "indices": [0], "factor": 0.5, "axis": 0})
        first = controller.checksum
        controller.edit(name, {"op": "scale", "indices": [1], "factor": 0.5, "axis": 0})
        controller.revert(1)
        self.assertEqual(len(controller.list_edits()), 1)
        self.assertEqual(controller.checksum, first)
        events = [json.loads(line)["event"] for line in (self.root / "session/edit_log.jsonl").read_text().splitlines()]
        self.assertEqual(events, ["edit", "edit", "revert"])

    def test_shutdown_auto_finalizes(self):
        controller = self.make()
        controller.edit("model.language_model.layers.0.input_layernorm.weight",
                        {"op": "scale", "indices": [0], "factor": 0.9})
        controller.close()
        record = read(self.root / "session/checkpoint.json")
        self.assertTrue(record["auto_finalized"])
        self.assertEqual(record["path"], f"{self.worker_dir}/checkpoint")

    def test_finalize_blocks_further_edits_and_smoke_cannot_export(self):
        controller = self.make()
        controller.edit("model.language_model.layers.0.input_layernorm.weight",
                        {"op": "scale", "indices": [0], "factor": 0.9})
        self.assertEqual(len(controller.finalize()["changes"]), 1)
        with self.assertRaises(ValueError):
            controller.edit("model.language_model.layers.0.input_layernorm.weight",
                            {"op": "scale", "indices": [0], "factor": 0.9})
        smoke = Controller(self.root / "smoke", "math", self.root / "data",
                           lambda: WorkerClient([sys.executable, FAKE, str(self.root / "remote2")]),
                           str(self.root / "remote2"), smoke=True)
        self.controllers.append(smoke)
        with self.assertRaises(ValueError):
            smoke.finalize()

    def test_coding_grades_via_grader(self):
        controller = self.make("coding")
        result = controller.practice_generate("code", ["0", "1"])
        self.assertEqual([item["grade"] for item in result["items"]], ["correct", "correct"])

    def test_tool_calls_are_logged(self):
        controller = self.make()
        controller.call_tool("list_practice", offset=0, limit=2)
        with self.assertRaises(ValueError):
            controller.call_tool("read_output", request_id="none", task_id="x", start=0, length=10)
        lines = [json.loads(line) for line in (self.root / "session/tool_calls.jsonl").read_text().splitlines()]
        self.assertEqual([(line["tool"], line["ok"]) for line in lines], [("list_practice", True), ("read_output", False)])


if __name__ == "__main__":
    unittest.main()
