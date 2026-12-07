import unittest
from types import SimpleNamespace
from unittest import mock

import pandas as pd

from analysis import config, rounds

PARENT = SimpleNamespace(name="p", domain="math")
CHILD = SimpleNamespace(name="c", domain="math")


def answers(run, session, correct, states=None):
    """Two problems (a, b) x 3 samples; correct and states are listed a0 a1 a2 b0 b1 b2."""
    states = states or ["finished"] * 6
    return [{"domain": "math", "run": run, "session": session, "problem": p, "sample": s,
             "correct": correct[3 * i + s], "state": states[3 * i + s]}
            for i, p in enumerate("ab") for s in range(3)]


class CrossSeedTests(unittest.TestCase):
    def table(self):
        cut = ["finished", "finished", "finished", "cut_think", "cut_think", "finished"]
        rows = (answers("s0", "p", [1, 1, 1, 0, 0, 0], cut) + answers("s0", "c", [1, 1, 1, 0, 0, 0])
                + answers("s1000", "p", [1, 0, 1, 0, 0, 0]) + answers("s1000", "c", [1, 1, 1, 1, 0, 0]))
        smp = pd.DataFrame(rows)
        smp["correct"] = smp.correct.astype(bool)
        with mock.patch.object(rounds, "pairs", return_value=[(PARENT, CHILD)]):
            return rounds.t27(smp).set_index(["selected_in", "selection"])

    def test_selection_in_one_run_measurement_in_the_other(self):
        t = self.table()
        row = t.loc[("run1", "answers correct in round 1")]  # a0-a2 selected in s0, measured in s1000
        self.assertEqual(row.n, 3)
        self.assertAlmostEqual(row.round1, 2 / 3)
        self.assertAlmostEqual(row.round2, 1.0)
        self.assertAlmostEqual(row.r2_minus_r1, 1 / 3)

    def test_finished_and_problem_selections(self):
        t = self.table()
        fin = t.loc[("run1", "answers finished in round 1")]  # a0-a2 and b2
        self.assertEqual(fin.n, 4)
        self.assertAlmostEqual(fin.r2_minus_r1, 1 / 4)
        solid = t.loc[("run1", "problems solved in >= 2 of 3 by round 1")]
        self.assertEqual(solid.n, 1)
        self.assertAlmostEqual(solid.r2_minus_r1, 1 / 3)
        unsolved = t.loc[("run1", "problems solved in 0 of 3 by round 1")]
        self.assertAlmostEqual(unsolved.round2, 1 / 3)

    def test_both_directions_present(self):
        t = self.table().reset_index()
        self.assertEqual(set(zip(t.selected_in, t.measured_in)), {("run1", "run2"), ("run2", "run1")})


@unittest.skipUnless(config.out("data", "samples_rounds.csv").exists(), "needs results/data/samples_rounds.csv")
class RecordedRoundTwoTests(unittest.TestCase):
    """The committed round-2 sample table reproduces the reported figures."""

    @classmethod
    def setUpClass(cls):
        cls.smp = rounds.samples(rebuild=False)

    def test_t21_finished_share_and_accuracy(self):
        t = rounds.t21(self.smp)
        r2 = t[(t.domain == "math") & (t.run == "run1") & (t.model == "round2")].iloc[0]
        self.assertAlmostEqual(r2.accuracy, 879 / 1500)
        self.assertAlmostEqual(r2.finished, 0.9013, places=4)
        self.assertAlmostEqual(r2.gain, 0.04533, places=5)

    def test_t27_math_all_problems_equals_t20(self):
        t = rounds.t27(self.smp)
        row = t[(t.domain == "math") & (t.selected_in == "run2") & (t.selection == "all problems")].iloc[0]
        self.assertAlmostEqual(row.r2_minus_r1, 0.04533, places=5)  # measured in run 1 = T20 run 1
        solid = t[(t.domain == "math") & (t.selected_in == "run1")
                  & (t.selection == "problems solved in >= 2 of 3 by round 1")].iloc[0]
        self.assertGreater(solid.lo, 0)


if __name__ == "__main__":
    unittest.main()
