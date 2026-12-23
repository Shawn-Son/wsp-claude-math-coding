"""The README: no personal or course names, working figure links, the report's key numbers."""
import hashlib
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
FIGURES = ["hero", "forest", "decomposition", "layers", "kl"]

# Words and word pairs that must not appear in public files (a name, a school, a course,
# a cluster), stored only as the first 16 hex digits of the SHA-256 of their lower-case form.
FORBIDDEN_DIGESTS = {"8da3a8cb561c9992", "192c4e5030b918cc", "648b4a1fdb300546",
                     "6cdfceaef795a9b3", "9138711f080c11a5", "a50bd7823d41d953",
                     "ed32681210f9c3c7", "a1cf23bab9c4c981"}


def _digest(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def forbidden_words(text):
    words = re.findall(r"[a-z]+", text.lower())
    grams = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
    return sorted({g for g in grams if _digest(g) in FORBIDDEN_DIGESTS})


class ReadmeTests(unittest.TestCase):
    def test_no_personal_or_course_strings(self):
        for f in ["README.md", "analysis/readme_figs.py", "analysis/README.md",
                  "tests/test_readme.py", "tests/test_readme_figs.py"]:
            self.assertEqual(forbidden_words((ROOT / f).read_text()), [], f)

    def test_no_personal_or_course_strings_in_any_tracked_file(self):
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
        names = [n for n in listed.stdout.decode().split("\0") if n]
        if not names:
            self.skipTest("not a git checkout")
        hits = {}
        for n in names:
            path = ROOT / n
            text = path.read_text(errors="ignore") if path.is_file() else ""
            found = forbidden_words(n + "\n" + text)
            if found:
                hits[n] = len(found)
        self.maxDiff = None
        self.assertEqual(hits, {})

    def test_image_paths_exist(self):
        found = re.findall(r'(?:src|srcset)="([^"]+)"', README)
        found += re.findall(r"\]\(([^)\s]+\.(?:svg|png))\)", README)
        self.assertTrue(found)
        for p in found:
            self.assertTrue((ROOT / p).exists(), p)

    def test_every_figure_has_both_themes(self):
        for n in FIGURES:
            self.assertIn(f"results/figures/readme/{n}-dark.svg", README)
            self.assertIn(f"results/figures/readme/{n}-light.svg", README)

    def test_key_numbers_and_pipeline(self):
        for s in ["7.6%", "33.9%", "34.3%", "54.1%", "58.6%", "20 evaluations", "```mermaid"]:
            self.assertIn(s, README)

    def test_relative_links_resolve(self):
        for p in re.findall(r"\]\((?!https?://|#)([^)\s#]+)", README):
            self.assertTrue((ROOT / p).exists(), p)

    def test_test_count_matches_a_clone(self):
        self.assertIn("125 tests run from a clone; 11 more need the undistributed data", README)

    def test_claims_stay_within_the_report(self):
        self.assertIn("up to sevenfold", README)
        self.assertNotIn("jumps sevenfold", README)
        self.assertNotIn("close the gap", README)
        self.assertNotIn("any training are refused", README)


if __name__ == "__main__":
    unittest.main()
