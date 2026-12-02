import unittest

import torch

from wsp.ops import apply_edit, vector_op, weight_query


def weight(dtype=torch.float32):
    return torch.arange(12, dtype=torch.float32).reshape(4, 3).to(dtype)


class EditTests(unittest.TestCase):
    def test_add_to_columns(self):
        w = weight()
        result = apply_edit(w, {"op": "add_to_columns", "columns": [1], "vector": [1, 2, 3, 4], "scale": 2.0}, {})
        self.assertEqual(w[:, 1].tolist(), [3, 8, 13, 18])
        self.assertEqual(w[:, 0].tolist(), [0, 3, 6, 9])
        self.assertEqual(result["changed"], 4)
        self.assertAlmostEqual(result["l2"], (4 + 16 + 36 + 64) ** 0.5, places=5)

    def test_rank1_update(self):
        w = weight()
        apply_edit(w, {"op": "rank1_update", "u": [1, 0, 0, 0], "v": [0, 0, 1], "alpha": -2.0}, {})
        self.assertEqual(w[0].tolist(), [0, 1, 0])
        self.assertEqual(w[1].tolist(), [3, 4, 5])

    def test_project_out_output_and_idempotent(self):
        w = weight()
        op = {"op": "project_out", "vector": [2, 0, 0, 0], "side": "output", "strength": 1.0}
        apply_edit(w, op, {})
        self.assertEqual(w[0].tolist(), [0, 0, 0])
        self.assertEqual(w[1].tolist(), [3, 4, 5])
        self.assertEqual(apply_edit(w, op, {})["changed"], 0)

    def test_project_out_input(self):
        w = weight()
        apply_edit(w, {"op": "project_out", "vector": [0, 0, 1], "side": "input", "strength": 1.0}, {})
        self.assertEqual(w[:, 2].tolist(), [0, 0, 0, 0])
        self.assertEqual(w[:, 0].tolist(), [0, 3, 6, 9])

    def test_scale_rows_columns_and_entries(self):
        w = weight()
        apply_edit(w, {"op": "scale", "indices": [1], "factor": 0.0, "axis": 0}, {})
        self.assertEqual(w[1].tolist(), [0, 0, 0])
        apply_edit(w, {"op": "scale", "indices": [0], "factor": 2.0, "axis": 1}, {})
        self.assertEqual(w[:, 0].tolist(), [0, 0, 12, 18])
        norm = torch.ones(3)
        apply_edit(norm, {"op": "scale", "indices": [2], "factor": 0.5}, {})
        self.assertEqual(norm.tolist(), [1, 1, 0.5])

    def test_add_vector_1d(self):
        norm = torch.ones(3)
        apply_edit(norm, {"op": "add_vector", "vector": [1, 0, -1], "scale": 0.5}, {})
        self.assertEqual(norm.tolist(), [1.5, 1, 0.5])

    def test_named_vectors_are_resolved_and_inlined(self):
        w = weight()
        result = apply_edit(w, {"op": "rank1_update", "u": "dir", "v": [0, 1, 0], "alpha": 1.0},
                            {"dir": torch.tensor([1.0, 0, 0, 0])})
        self.assertEqual(result["resolved"]["u"], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(w[0].tolist(), [0, 2, 2])

    def test_tiny_edit_reports_zero_changed(self):
        w = weight(torch.bfloat16) + 100
        result = apply_edit(w, {"op": "add_to_columns", "columns": [0], "vector": [1e-8] * 4, "scale": 1.0}, {})
        self.assertEqual(result["changed"], 0)

    def test_shape_mismatch_and_nonfinite_leave_weight_unchanged(self):
        w = weight()
        with self.assertRaises(ValueError):
            apply_edit(w, {"op": "add_to_columns", "columns": [0], "vector": [1, 2], "scale": 1.0}, {})
        with self.assertRaises(ValueError):
            apply_edit(w, {"op": "add_to_columns", "columns": [0], "vector": [float("inf")] * 4, "scale": 1.0}, {})
        with self.assertRaises(ValueError):
            apply_edit(w, {"op": "add_to_columns", "columns": [3], "vector": [1] * 4, "scale": 1.0}, {})
        with self.assertRaises(ValueError):
            apply_edit(w, {"op": "unknown"}, {})
        self.assertTrue(torch.equal(w, weight()))


class VectorTests(unittest.TestCase):
    def acts(self):
        # 2 layers, 4 positions, hidden 3; positions belong to items 0,0,1,1
        resid = torch.tensor([[[1., 0, 0], [3, 0, 0], [0, 1, 0], [0, 3, 0]],
                              [[1., 1, 0], [1, 1, 0], [0, 0, 1], [0, 0, 3]]])
        return {"set": {"kinds": {"resid": resid}, "item": torch.tensor([0, 0, 1, 1]),
                        "position": torch.tensor([10, 11, 20, 21])}}

    def test_mean_diff_cosine_normalize_get(self):
        store, acts = {}, self.acts()
        vector_op(store, acts, {"op": "mean", "set": "set", "kind": "resid", "layer": 0, "items": [0], "out": "a"})
        self.assertEqual(store["a"].tolist(), [2, 0, 0])
        vector_op(store, acts, {"op": "mean", "set": "set", "kind": "resid", "layer": 0,
                                "positions": [21, 22], "out": "b"})
        self.assertEqual(store["b"].tolist(), [0, 3, 0])
        vector_op(store, acts, {"op": "diff", "a": "a", "b": "b", "out": "d"})
        self.assertEqual(store["d"].tolist(), [2, -3, 0])
        self.assertAlmostEqual(vector_op(store, acts, {"op": "cosine", "a": "a", "b": "b"})["cosine"], 0.0)
        vector_op(store, acts, {"op": "normalize", "a": "a", "out": "n"})
        self.assertEqual(store["n"].tolist(), [1, 0, 0])
        self.assertEqual(vector_op(store, acts, {"op": "get", "name": "d", "offset": 1, "count": 2})["values"], [-3, 0])
        self.assertIn("d", vector_op(store, acts, {"op": "list"})["vectors"])

    def test_pca(self):
        store, acts = {}, self.acts()
        result = vector_op(store, acts, {"op": "pca", "set": "set", "kind": "resid", "layer": 1, "k": 2, "out": "pc"})
        self.assertEqual(result["names"], ["pc0", "pc1"])
        self.assertAlmostEqual(store["pc0"].norm().item(), 1.0, places=5)

    def test_unknown_names_raise(self):
        with self.assertRaises(ValueError):
            vector_op({}, self.acts(), {"op": "diff", "a": "x", "b": "y", "out": "z"})
        with self.assertRaises(ValueError):
            vector_op({}, self.acts(), {"op": "get", "name": "x", "offset": 0, "count": 5000})


class WeightQueryTests(unittest.TestCase):
    def test_stats_svd_apply(self):
        store, w = {}, weight()
        stats = weight_query(w, {"op": "stats", "axis": 0}, store)
        self.assertEqual(stats["top"][0]["index"], 3)
        svd = weight_query(w, {"op": "svd", "k": 2, "out": "s"}, store)
        self.assertEqual(len(svd["singular_values"]), 2)
        self.assertEqual(store["s_u0"].shape[0], 4)
        self.assertEqual(store["s_v0"].shape[0], 3)
        result = weight_query(w, {"op": "apply", "vector": [1, 0, 0], "side": "right", "out": "y"}, store)
        self.assertEqual(store["y"].tolist(), [0, 3, 6, 9])
        self.assertEqual(result["top"][0]["index"], 3)
        weight_query(w, {"op": "apply", "vector": [1, 0, 0, 0], "side": "left", "out": "z"}, store)
        self.assertEqual(store["z"].tolist(), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
