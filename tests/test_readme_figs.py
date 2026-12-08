"""README figures: data match the report, and every figure renders in both themes."""
import tempfile
import unittest
from pathlib import Path

from analysis import readme_figs

NAMES = ["hero", "forest", "decomposition", "layers", "kl"]


class ReadmeFigureDataTests(unittest.TestCase):
    def test_hero_rows_and_accuracy(self):
        h = readme_figs.hero_data()
        self.assertEqual(list(h.model), ["Baseline", "Sonnet 5.5", "Opus 5.5", "Fable 5.2",
                                         "Fable 5.2 round 2"])
        for v, want in zip(h.correct * 100, [7.6, 33.9, 34.3, 54.1, 58.6]):
            self.assertAlmostEqual(v, want, delta=0.05)
        self.assertAlmostEqual(h.cut_thinking.iloc[0] * 100, 92.4, delta=0.05)

    def test_hero_shares_sum_to_one(self):
        h = readme_figs.hero_data()
        for s in h[["correct", "finished_wrong", "cut_answering", "cut_thinking"]].sum(axis=1):
            self.assertAlmostEqual(s, 1.0, places=9)

    def test_forest_matches_table_one(self):
        f = readme_figs.forest_data()
        self.assertEqual(len(f), 12)
        r1 = f[f.run == "run1"].set_index(["domain", "editor"])
        self.assertAlmostEqual(r1.loc[("math", "fable"), "diff"], 46.5, delta=0.05)
        self.assertAlmostEqual(r1.loc[("coding", "fable"), "lo"], 0.8, delta=0.05)
        r2 = f[f.run == "run2"].set_index(["domain", "editor"])
        self.assertAlmostEqual(r2.loc[("math", "opus"), "diff"], 28.7, delta=0.05)

    def test_decomposition_matches_report(self):
        d = readme_figs.decomposition_data().set_index("editor")
        for e, fin, acc in [("sonnet", 26.7, -1.1), ("opus", 27.8, -1.6), ("fable", 54.2, -8.2)]:
            self.assertAlmostEqual(d.loc[e, "finishing"], fin, delta=0.05)
            self.assertAlmostEqual(d.loc[e, "accuracy"], acc, delta=0.05)

    def test_layers_match_table_two(self):
        l = readme_figs.layers_data()
        self.assertEqual(set(l[l.session == "fable-math"].layer),
                         set(range(9, 14)) | set(range(16, 23)))
        self.assertEqual(set(l[l.session == "opus-math"].layer), {15, 19})
        self.assertTrue((l[l.session == "opus-math"].kind == "attn").all())
        self.assertIn("fable-math R2", set(l.session))

    def test_kl_matches_report(self):
        k = readme_figs.kl_data().set_index("editor")
        for e, away in [("sonnet", 0.007), ("opus", 0.026), ("fable", 0.040)]:
            self.assertAlmostEqual(k.loc[e, "away"], away, delta=0.0006)
        self.assertAlmostEqual(k.loc["fable", "before_wait"], 8.02, delta=0.005)


def _contrast(a, b):
    def lum(h):
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted([lum(a), lum(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class ReadmeFigureLookTests(unittest.TestCase):
    def _fig(self, name, theme="light"):
        import matplotlib.pyplot as plt
        th = readme_figs.THEMES[theme]
        with plt.rc_context():
            readme_figs._style(th)
            fig = readme_figs.DRAW[name](th)
        self.addCleanup(plt.close, fig)
        return fig

    def test_hero_band_sits_behind_the_bars(self):
        ax = self._fig("hero").axes[0]
        bar_z = min(p.get_zorder() for c in ax.containers for p in c)
        band_z = [p.get_zorder() for p in ax.patches if p not in sum(map(list, ax.containers), [])]
        self.assertTrue(band_z and max(band_z) < bar_z)

    def test_hero_legend_does_not_call_every_cut_a_loop(self):
        labels = [t.get_text() for t in self._fig("hero").axes[0].get_legend().get_texts()]
        self.assertFalse(any("loop" in s for s in labels), labels)

    def test_decomposition_shows_the_cut_term(self):
        texts = " ".join(t.get_text() for t in self._fig("decomposition").axes[0].texts)
        for v in ["+0.7", "+0.5"]:
            self.assertIn(v, texts)

    def test_grey_segment_is_visible_and_differs_from_grid(self):
        for th in readme_figs.THEMES.values():
            self.assertGreaterEqual(_contrast(th["grey"], th["page"]), 2.0)
            self.assertNotEqual(th["grey"], th["grid"])


class ReadmeFigureRenderTests(unittest.TestCase):
    def test_render_is_deterministic(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            readme_figs.render_all(Path(a))
            readme_figs.render_all(Path(b))
            self.assertEqual(Path(a, "hero-dark.svg").read_text(), Path(b, "hero-dark.svg").read_text())

    def test_committed_svgs_match_a_fresh_render(self):
        with tempfile.TemporaryDirectory() as d:
            for p in readme_figs.render_all(Path(d)):
                committed = readme_figs.OUT / p.name
                self.assertEqual(committed.read_text(), p.read_text(), p.name)

    def test_render_writes_both_themes_without_text_elements(self):
        with tempfile.TemporaryDirectory() as d:
            paths = readme_figs.render_all(Path(d))
            self.assertEqual(sorted(p.name for p in paths),
                             sorted(f"{n}-{t}.svg" for n in NAMES for t in ["light", "dark"]))
            for p in paths:
                self.assertNotIn("<text", p.read_text())
            self.assertNotEqual(Path(d, "hero-light.svg").read_text(),
                                Path(d, "hero-dark.svg").read_text())


if __name__ == "__main__":
    unittest.main()
