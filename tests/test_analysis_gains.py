"""analysis/gains: the stated-answer rule, loop starts, the split of a gain, and the result files built from them."""
import re

import numpy as np
import pandas as pd
import pytest

from analysis import config, text
from analysis.gains import equal_length, loops, robustness, stated_answers as sa, written_by_length

GAINS = config.ROOT / "results" / "gains"
TOLERANCE = dict(rtol=1e-9, atol=1e-9)


def csv(name):
    return pd.read_csv(GAINS / f"{name}.csv", low_memory=False)


# ------------------------------------------------------------------ the rule
@pytest.mark.parametrize("line, want", [
    ("So the answer is 66.", ["66"]),
    ("Final Answer: $15x - 80$.", ["$15x - 80$"]),
    (r"**Answer:** \frac{3}{4}", [r"\frac{3}{4}"]),
    ("The answer would be 12 (if we count twice)", ["12"]),
    ("the answer is B", ["B"]),
    (r"thus \boxed{ 7 } holds", [r"\boxed{7}"]),
    (r"The answer is \boxed{7}.", [r"\boxed{7}"]),             # counted once, as a box
    ("The answer is a number.", []),                            # neither a number nor a formula
    ("I will write the answer: ...", []),
    (r"put it in \boxed{answer}", []),
    ("x = 5, so 5 it is", []),                                  # a result that is not called the answer
])
def test_what_counts_as_a_stated_answer(line, want):
    assert [x for _, _, x in sa.stated(line)] == want


def test_statements_come_in_order_of_appearance():
    t = "The answer is 3.\nNo.\n" r"\boxed{4}" "\nWait, the answer is 5."
    assert [(k, x) for _, k, x in sa.stated(t)] == [("cue", "3"), ("box", r"\boxed{4}"), ("cue", "5")]


def test_grading_of_statements():
    pytest.importorskip("math_verify")
    assert sa.right("$15x - 80$", "15x - 80") and sa.right(r"\boxed{\frac{1}{2}}", r"\frac{1}{2}")
    assert not sa.right("16", "15")
    assert sa.right("not 49", "49")                             # known limit: a negation is counted


def test_reference_is_not_found_inside_a_longer_number():
    assert sa.occurs("x=125", "125") and not sa.occurs("x=1250", "125") and not sa.occurs("x=-125", "125")
    assert not sa.occurs("x=125.5", "125") and sa.occurs(sa.norm(r"\dfrac{1}{2} = x"), sa.norm(r"\frac{1}{2}"))


@pytest.mark.parametrize("t, a, words", [
    ("we get 125 here", "125", 3), ("we get 1250 or -125", "125", np.nan), ("x is 0.125 or x125", "125", np.nan),
    ("so 1,125", "125", 2), ("so $12 5$", "125", 3),            # known limits: commas and spaces are not boundaries
    (r"half is $\dfrac{1}{2}$ of it", r"\frac{1}{2}", 3), ("no 125.7 but 125.", "125", 4),
])
def test_first_written(t, a, words):
    got = written_by_length.first_written(written_by_length.spaced(t), a)
    assert got == words or (np.isnan(got) and np.isnan(words))


# ------------------------------------------------------------------ loops
def test_loop_start_of_a_plain_loop():
    s = "Let x be 3. " + "Wait, x is 3.\n" * 40 + "Wait, x"
    assert loops.loop_start(s) == loops.exhaustive(s) == len("Let x be 3. ")


def test_loop_start_when_the_text_ends_inside_a_run_of_spaces():
    block = "| 1 | 2 |" + " " * 60 + "\n"
    s = "Some reasoning first. " + block * 30 + block[:50]
    want = loops.exhaustive(s)
    assert loops.loop_start(s) == want <= len("Some reasoning first. ")
    assert text.loop(s)["onset_char"] > want + 1000             # the simpler detector takes the run of spaces


def test_loop_start_of_a_block_longer_than_2000_characters():
    rng = np.random.default_rng(0)
    block = "".join(rng.choice(list("abcdefgh "), 2600))
    s = "Start. " + block * 3
    assert loops.loop_start(s) == loops.exhaustive(s) >= 0 and not text.loop(s)["is_loop"]


def test_no_loop():
    s = " ".join(str(i * i) for i in range(400))
    assert loops.loop_start(s) == loops.exhaustive(s) == -1
    assert loops.loop_start("again and again and ") == -1       # two copies are not a loop


# ------------------------------------------------------------------ the split
def answers(rows):
    cols = ["run", "model", "problem", "sample", "state", "correct", "words", "chars", "statements"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows])


def test_split_on_a_made_up_example():
    """The unedited model states 7 (right) at word 50 and loops at word 100. The edited model states it at word 40
    in problem a (sooner does not count: both have it by word 100) and only at word 300 in problem b (longer)."""
    rows = []
    for run in sa.RUNS:
        for i in range(3):
            rows += [(run, "baseline", "a", i, "cut_think", False, 100, 500, "50|250|1"),
                     (run, "baseline", "b", i, "cut_think", False, 100, 500, "")]
            for m in sa.MODELS[1:]:
                rows += [(run, m, "a", i, "finished", True, 80, 400, "40|200|1"),
                         (run, m, "b", i, "finished", True, 400, 2000, "300|1500|1")]
    s = equal_length.split(answers(rows), [("words", "last", False)])
    x = s[["gain", "finishing", "longer", "sooner"]].drop_duplicates()
    assert x.values.tolist() == [[100.0, 50.0, 50.0, 0.0]]


def test_value_at_a_length():
    a = (100, [(20, 0), (60, 1), (90, 0)], 1.0)
    assert [equal_length.value(a, T) for T in (10, 30, 70, 95, 100)] == [0, 0, 1, 0, 1]
    assert [equal_length.value(a, T, "any") for T in (10, 70, 95)] == [0, 1, 1]


# ------------------------------------------------------------------ the files in results/gains
def test_no_answer_text_in_the_files():
    text_columns = {"run", "model", "problem", "state", "statements", "last_right", "any_right", "last_box_right",
                    "control_last", "long_reference", "reference_in_question", "contains", "first_any_right", "loop"}
    for name in ("loops", "stated_per_answer", "length_per_answer", "written_per_answer"):
        d = csv(name)
        assert {c for c in d.columns if not pd.api.types.is_numeric_dtype(d[c])} <= text_columns, name
        for c in ("last_right", "any_right", "contains", "loop", "first_any_right"):
            if c in d:
                assert set(d[c].dropna().astype(str)) <= {"True", "False", "1.0", "0.0"}, (name, c)
    assert csv("length_per_answer").statements.dropna().map(
        lambda s: bool(re.fullmatch(r"\d+\|\d+\|[01](;\d+\|\d+\|[01])*", s))).all()


def same(got, name, keys):
    want = csv(name)
    assert list(got.columns) == list(want.columns)
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want, check_dtype=False, **TOLERANCE)
    assert not want.duplicated(keys).any()


def test_stated_tables_follow_from_the_per_answer_file():
    t = sa.tables(csv("stated_per_answer"))
    same(t["scores"], "stated_scores", ["run", "model"])
    same(t["gained"], "stated_gained", ["run", "model"])
    same(t["position"], "stated_position", ["run"])


def test_split_follows_from_the_per_answer_file():
    got = equal_length.split(csv("length_per_answer"), [("words", "last", False)])
    want = csv("length_split").head(len(got))
    pd.testing.assert_frame_equal(got, want, check_dtype=False, **TOLERANCE)


def test_parts_of_the_split_add_up_to_the_gain():
    s = csv("length_split")
    assert np.allclose(s.finishing + s.longer + s.sooner, s.gain)
    scores = csv("stated_scores").set_index(["run", "model"]).gain
    assert np.allclose(s.gain, [scores[r, m] for r, m in zip(s.run, s.model)])


def test_scores_agree_with_the_planned_tables():
    t1 = pd.read_csv(config.ROOT / "results" / "tables" / "T1_outcomes.csv")
    s = csv("stated_scores").set_index(["run", "model"]).score
    for r in t1[(t1.domain == "math") & (t1.run != "pooled")].itertuples():
        run = {"run1": "s0", "run2": "s1000"}[r.run]
        assert s[run, r.session] == pytest.approx(100 * r.score)
        assert s[run, "baseline"] == pytest.approx(100 * r.baseline)


def test_an_edit_without_effect_gives_zero_when_both_models_are_stopped():
    p = csv("placebo")
    p = p[(p.stopped == "both at the shorter") & (p.unedited == p.in_place_of_edited)]
    assert len(p) == 2 and np.allclose(p[["sooner", "longer"]], 0)


def test_coding_gain_without_the_recalled_problems():
    got = robustness.coding_recalled()
    same(got, "coding_recalled", ["run", "editor"])
    x = got[(got.run == "s0") & (got.editor == "sonnet")].iloc[0]
    assert (x.problems, round(x.gain, 1), round(x.gain_lo, 1), round(x.gain_hi, 1)) == (152, 0.2, -4.2, 4.6)


# ------------------------------------------------------------------ the README against the files
FIRST = ["sonnet-math-r1", "opus-math-r1", "fable-math-r1"]
README = " ".join((config.ROOT / "README.md").read_text().split())


def both_runs(table, model, column, form="{:.1f}"):
    return " / ".join(form.format(table.loc[(run, model), column]) for run in sa.RUNS)


def test_readme_table_of_the_cut_answers():
    scores = csv("stated_scores").set_index(["run", "model"])
    s = csv("length_split")
    s = s[(s.unit == "words") & (s.rule == "last")]
    share = {}
    for way in ("edited", "both"):
        x = s[s.stopped.str.startswith(way) & s.model.isin([FIRST[0], FIRST[2]])]
        v = 100 * x.sooner / x.gain
        share[way] = f"{v.min():.0f}% to {v.max():.0f}%"
    assert f"sooner makes up {share['both']} of their gains" in README
    assert f"sooner makes up {share['edited']} of Sonnet's and Fable's gains" in README
    placebo = csv("placebo")
    placebo = placebo[(placebo.unedited == placebo.in_place_of_edited) & placebo.stopped.str.startswith("edited")].sooner
    assert "gets {:.1f} and {:.1f} points of sooner instead of 0".format(*placebo).replace("-", "−") in README
    s = s[s.stopped.str.startswith("both")].set_index(["run", "model"])
    for label, table, column in (("Score as measured (%)", scores, "score"),
                                 ("Credited score (%)", scores, "score_credited"),
                                 ("Gain (points)", s, "gain"), ("– finishing", s, "finishing"),
                                 ("– longer", s, "longer"), ("– sooner", s, "sooner")):
        line = next(x for x in (config.ROOT / "README.md").read_text().splitlines() if x.startswith(f"| {label}"))
        first = both_runs(table, "baseline", column) if table is scores else ""
        assert [c.strip() for c in line.split("|")[2:-1]] == [first] + [both_runs(table, m, column) for m in FIRST]


def test_readme_sentences_on_the_cut_answers():
    s = csv("stated_scores").set_index(["run", "model"])
    b = [s.loc[(run, "baseline")] for run in sa.RUNS]
    assert f"in {b[0].last_right:.1f}% (run 1) and {b[1].last_right:.1f}% (run 2) of the unedited model's" in README
    assert f"right in {b[0].control_last:.1f}% and {b[1].control_last:.1f}%" in README
    assert f"boxes finds {b[0].last_box_right:.1f}%" in README
    shrink = [100 * (1 - s.gain_credited[run, m] / s.gain[run, m]) for run in sa.RUNS for m in FIRST]
    assert f"removes {min(shrink):.0f}% to {max(shrink):.0f}% of the gains" in README

    # what removing the loop could explain, over all ways of matching lengths and of counting right results
    d, w = csv("length_split"), csv("written_split")
    w = w[(w.counted == "seen") & w.gain.notna()]
    share = pd.concat([pd.Series(100 * (d.finishing + d.longer).values / d.gain.values, d.model),
                       pd.Series(100 * (w.finishing + w.longer).values / w.gain.values, w.model),
                       pd.Series(100 * (1 - w.sooner_both_stopped / w.gain).values, w.model)])
    two = share[["sonnet-math-r1", "fable-math-r1"]]
    assert f"only {two.min():.0f}% to {two.max():.0f}% of the other two" in README

    wait, words = (csv(n).set_index(["run", "model"]) for n in ("wait_words", "length_text"))
    n = [wait.before_loop["s0", m] for m in sa.MODELS[:4]]
    assert n[3] < 0.05 and f"about {n[0]:.0f} times per 1,000 words; Sonnet's model writes it {n[1]:.0f} times, " \
                           f"Opus's {n[2]:.0f} times and Fable's almost never" in README
    n = [words.think_mean["s0", m] for m in sa.MODELS[:4]]
    assert f"{n[0]:,.0f} words on average in run 1, against {n[1]:,.0f} (Sonnet), {n[2]:,.0f} (Opus) and " \
           f"{n[3]:,.0f} (Fable)" in README


def test_readme_sentence_on_closes_after_a_repetition():
    c = pd.read_csv(config.ROOT / "results" / "data" / "closing.csv", low_memory=False)
    c = c[(c.session == "fable-math-r1") & (c.run == "s0")]
    right, after = c.correct.astype(str) == "True", c.after_repeat.astype(str) == "True"
    assert (f"Of the {len(c):,} answers in which Fable's model closed its reasoning in run 1, {after.sum()} did so "
            f"right after a line that they already contained at least twice; {100 * right[after].mean():.0f}% of these "
            f"were correct, against {100 * right[~after].mean():.0f}% of the others") in README
    finished = c.state == "finished"
    assert (f"{100 * (1 - right[finished].mean()):.0f}% of the finished answers are wrong, and "
            f"{100 * (~finished).sum() / 1500:.0f}% of all answers close their reasoning but are then cut") in README
