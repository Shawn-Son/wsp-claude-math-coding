import random
import time
import unittest

import numpy as np

from analysis import stats, text


class StatsTests(unittest.TestCase):
    def test_bootstrap_reproducible(self):
        d = np.random.default_rng(1).normal(0.1, 1, 200)
        self.assertEqual(stats.paired_bootstrap(d), stats.paired_bootstrap(d))
        z = stats.paired_bootstrap(np.zeros(50))
        self.assertEqual((z["lo"], z["hi"]), (0.0, 0.0))

    def test_holm(self):
        self.assertEqual([round(x, 10) for x in stats.holm([0.01, 0.04, 0.03])], [0.03, 0.06, 0.06])

    def test_mcnemar(self):
        self.assertAlmostEqual(stats.mcnemar_exact(0, 10), 0.001953125)
        self.assertEqual(stats.mcnemar_exact(0, 0), 1.0)


class TextTests(unittest.TestCase):
    def test_loop_found(self):
        r = text.loop("intro words here " + "abc def\n" * 50)
        self.assertTrue(r["is_loop"])
        self.assertEqual(r["period_chars"], 8)
        self.assertEqual(r["onset_char"], len("intro words here "))

    def test_loop_partial_last_copy(self):
        self.assertTrue(text.loop("x" * 3 + ("Does it work? Yes.\n" * 20)[:-5])["is_loop"])

    def test_no_loop_fast(self):
        rnd = random.Random(0)
        s = "".join(rnd.choice("abcdefghij klmnop\n") for _ in range(60000))
        t = time.time()
        self.assertFalse(text.loop(s)["is_loop"])
        self.assertLess(time.time() - t, 0.5)

    def test_code_features(self):
        self.assertEqual(text.code_features("no code")["blocks"], 0)
        two = "```python\na=1\n```\ntext\n```python\nb=2\n```"
        self.assertEqual(text.code_features(two)["blocks"], 2)
        self.assertTrue(text.code_features("  ```python\nx\n```")["starts_with_fence"])
        self.assertTrue(text.code_features("Here is the code:\n```python\nx\n```")["starts_with_here"])

    def test_markers(self):
        m = text.markers("Wait, hmm. Let me double-check. wait. Alternatively x. awaited")
        self.assertEqual(m, {"wait": 2, "alternatively": 1, "let_me_check": 1, "hmm": 1})

    def test_state(self):
        self.assertEqual(text.state({"finish_reason": "stop", "raw": "a"}), "finished")
        self.assertEqual(text.state({"finish_reason": "length", "raw": "a</think>b"}), "cut_answer")
        self.assertEqual(text.state({"finish_reason": "length", "raw": "ab"}), "cut_think")


if __name__ == "__main__":
    unittest.main()
