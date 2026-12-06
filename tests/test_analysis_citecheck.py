import unittest

from analysis import citecheck, records


class CiteTests(unittest.TestCase):
    S = "opus-math-r1"

    def test_quote_whitespace_normalized(self):
        good = {"x": {"claim": "c", "where": ["cell:2"], "quote": "print(type(PRACTICE),   len(PRACTICE))"}}
        self.assertEqual(citecheck.check(good, self.S), [])
        bad = {"x": {"claim": "c", "where": ["cell:2"], "quote": "print(type(PRACTICE), len(SOMETHING))"}}
        self.assertEqual(len(citecheck.check(bad, self.S)), 1)

    def test_unknown_location_fails(self):
        self.assertEqual(len(citecheck.check({"x": {"claim": "c", "where": ["cell:9999"]}}, self.S)), 1)
        self.assertEqual(len(citecheck.check({"x": {"claim": "c", "where": []}}, self.S)), 1)

    def test_norm(self):
        self.assertEqual(records.norm("a  b\nC"), "a b c")


if __name__ == "__main__":
    unittest.main()
