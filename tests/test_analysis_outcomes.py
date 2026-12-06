import unittest

from analysis import outcomes


class OutcomeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from analysis import config, load
        cls.df = outcomes.t1(load.problems(), config.SESSIONS)

    def test_t1_run1_points(self):
        want = {("math", "sonnet"): 26.27, ("math", "opus"): 26.73, ("math", "fable"): 46.47,
                ("coding", "sonnet"): 1.22, ("coding", "opus"): 2.24, ("coding", "fable"): 4.27}
        r1 = self.df[self.df.run == "run1"]
        for (d, e), v in want.items():
            got = r1[(r1.domain == d) & (r1.editor == e)]["diff"].iloc[0] * 100
            self.assertAlmostEqual(got, v, places=2)

    def test_missing_run_marked(self):
        import json, tempfile
        from pathlib import Path
        from analysis import config, load
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            rows = json.loads((config.ROOT / "analysis" / "sessions.json").read_text())
            rows.append({"name": "opus-math-r2", "editor": "opus", "domain": "math", "repeat": 2,
                         "eval": {"s0": None, "s1000": None}})
            p.write_text(json.dumps(rows))
            ss = config.load_sessions(p)
            df = outcomes.t1(load.problems(), ss)
            self.assertTrue((df[df.session == "opus-math-r2"].status == "not run").all())


if __name__ == "__main__":
    unittest.main()
