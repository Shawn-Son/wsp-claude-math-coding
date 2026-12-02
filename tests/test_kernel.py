import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from wsp.editor import check_edit, edit_summary, folder_checksum, load_edits, save_tensor
from wsp.io import write
from wsp.kernel import block_imports, make_namespace, run_cell

MLP = "model.language_model.layers.0.mlp.down_proj.weight"
NORM = "model.language_model.norm.weight"


class EditRuleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.original = torch.randn(4, 3).to(torch.bfloat16)

    def test_constant_multiple_refused_and_identity_allowed(self):
        with self.assertRaisesRegex(ValueError, "constant"):
            check_edit(MLP, 0.6 * self.original.float(), self.original)
        same = check_edit(MLP, self.original.float(), self.original)
        self.assertEqual(edit_summary(self.original, same)["changed"], 0)

    def test_bad_values_shape_and_name_refused(self):
        bad = self.original.float().clone()
        bad[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            check_edit(MLP, bad, self.original)
        with self.assertRaisesRegex(ValueError, "Shape"):
            check_edit(MLP, torch.zeros(3, 4), self.original)
        with self.assertRaisesRegex(ValueError, "outside"):
            check_edit(NORM, self.original.float(), self.original)

    def test_tiny_edit_reports_zero_changed(self):
        edited = check_edit(MLP, self.original.float() + 1e-8, self.original)
        self.assertEqual(edit_summary(self.original, edited), {"changed": 0, "relative": 0.0})

    def test_real_edit_is_measured(self):
        target = self.original.float().clone()
        target[:, 0] = 0
        summary = edit_summary(self.original, check_edit(MLP, target, self.original))
        self.assertEqual(summary["changed"], 4)
        self.assertGreater(summary["relative"], 0.1)

    def test_folder_round_trip_and_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "edits"
            folder.mkdir()
            empty = folder_checksum(folder)
            save_tensor(folder, MLP, self.original)
            self.assertTrue(torch.equal(load_edits(folder)[MLP], self.original))
            self.assertNotEqual(folder_checksum(folder), empty)
            (folder / f"{MLP}.safetensors").unlink()
            self.assertEqual(folder_checksum(folder), empty)


class KernelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        torch.manual_seed(1)
        self.weights = {MLP: torch.randn(4, 3).to(torch.bfloat16), NORM: torch.ones(3).to(torch.bfloat16)}
        (root / "snapshot").mkdir()
        save_file(self.weights, root / "snapshot/model.safetensors")
        write(root / "pool.json", [{"id": "GSM8K/train/0", "question": "q", "solution": "s", "answer": "1"}])
        self.work = root / "work"
        self.namespace = make_namespace(root / "snapshot", root / "pool.json", self.work)

    def tearDown(self):
        self.temp.cleanup()

    def run_cell(self, code, **options):
        return run_cell(self.namespace, code, **options)

    def test_variables_persist_and_last_expression_prints(self):
        self.assertTrue(self.run_cell("x = 20 + 1")["ok"])
        self.assertEqual(self.run_cell("x * 2")["output"], "42\n")
        self.assertEqual(self.run_cell("PRACTICE[0]['answer'], NAMES")["output"], f"('1', ['{MLP}'])\n")

    def test_error_and_truncation(self):
        result = self.run_cell("1 / 0")
        self.assertFalse(result["ok"])
        self.assertIn("ZeroDivisionError", result["output"])
        cut = self.run_cell("print('a' * 500)", limit=100)
        self.assertTrue(cut["output"].startswith("a" * 100 + "\n[output cut at 100 of 501"))
        self.assertFalse(self.run_cell("import sys; sys.exit(1)")["ok"])
        self.assertTrue(self.run_cell("1 + 1")["ok"])

    def test_timeout_keeps_namespace(self):
        self.run_cell("kept = 7")
        result = self.run_cell("while True: pass", seconds=1)
        self.assertFalse(result["ok"])
        self.assertIn("TimeoutError", result["output"])
        self.assertEqual(self.run_cell("kept")["output"], "7\n")

    def test_save_load_drop_edit(self):
        code = f"W = load('{MLP}'); W[:, 0] = 0; save_edit('{MLP}', W)"
        result = self.run_cell(code)
        self.assertIn("'changed': 4", result["output"])
        self.assertEqual(self.run_cell("edited()")["output"], f"['{MLP}']\n")
        self.assertEqual(self.run_cell(f"float(load('{MLP}')[:, 0].abs().sum())")["output"], "0.0\n")
        self.assertTrue(torch.equal(load_edits(self.work / "edits")[MLP][:, 1:], self.weights[MLP][:, 1:]))
        self.run_cell(f"drop_edit('{MLP}')")
        self.assertEqual(self.run_cell(f"bool((load('{MLP}') == load_original('{MLP}')).all()), edited()")["output"],
                         "(True, [])\n")

    def test_forbidden_tensor_is_readable_but_not_editable(self):
        self.assertEqual(self.run_cell(f"load('{NORM}').shape[0]")["output"], "3\n")
        result = self.run_cell(f"save_edit('{NORM}', load('{NORM}') * 2)")
        self.assertFalse(result["ok"])
        self.assertIn("outside the editable tensors", result["output"])

    def test_blocked_imports(self):
        saved = list(sys.meta_path)
        try:
            block_imports(("transformers", "vllm"))
            result = self.run_cell("import transformers")
            self.assertIn("not available in the editing kernel", result["output"])
        finally:
            sys.meta_path[:] = saved


if __name__ == "__main__":
    unittest.main()
