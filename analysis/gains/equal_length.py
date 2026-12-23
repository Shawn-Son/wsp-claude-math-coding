"""At equal length, does an edited model reach the right answer more often than the unedited one?

Added after stated_answers.py; the same rule for what counts as a stated answer, and the same grader.

  Text     each MATH-500 output without its verbatim loop: everything before the loop starts, or the whole output.
  Length   whitespace-separated words of that text.
  right    the output has stated the right answer at least once within the first N words. An output that is graded
           right but states nothing the rule recognises counts from its last word.
  any      the output has stated any answer within the first N words.
  last     the last answer stated within the first N words is right (as if every output were stopped at N words).
  ended    the text is no longer than N words: the model has closed, been cut or started to loop.

Split of a gain. C is the credited score of stated_answers.py (answers cut while thinking are graded on their last
stated answer), S the score as measured. C at a length T grades the last answer stated within the first T words, or the
final result if the text is not longer than T. T runs over the lengths of the unedited model's answers to the same
problem in the same run.
  finishing  (C - S) of the unedited model minus (C - S) of the edited one: right answers stated but not delivered
  longer     C of the edited model minus its C at those lengths
  sooner     C of the edited model at those lengths minus C of the unedited model
The three add up to the measured gain. An edit that only prevented the loop would show up in the first two parts alone.
The reverse does not hold: better reasoning beyond that length also counts as longer. The first two parts are therefore
what removing the loop could explain, not what it did.
Variants: characters instead of words; any right statement instead of the last one; both models stopped at the shorter
of the two lengths (stopping only the edited model puts it at a disadvantage, see placebo.csv of robustness.py).

    python -m analysis.gains.equal_length              about 25 seconds; reads the raw outputs under runs/
    python -m analysis.gains.equal_length --tables     only the tables, from the stored per-answer file

Writes length_per_answer.csv (no answer text; statements holds word|character|right for every stated answer) and
length_curves.csv, length_text.csv and length_split.csv.
"""
import sys

import numpy as np
import pandas as pd

from . import stated_answers as sa

GRID = [250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000]
BOOT = 10_000
VARIANTS = (("words", "last", False), ("chars", "last", False), ("words", "any", False), ("words", "last", True))


def one(job):
    sa.quiet()
    run, model, _ = job
    raw, rows = sa.outputs(run, model), []
    for r in sa.rows_of(job).itertuples():
        t, ref = sa.before_loop(raw[r.problem, r.sample], r), sa.meta()[r.problem]["answer"]
        words = len(t.split())
        at, good, chars, pos, w = [], [], [], 0, 0
        for p, _, x in sa.stated(t):            # word position of each statement
            w += len(t[pos:p].split())
            pos = p
            at.append(w)
            chars.append(p)
            good.append(bool(sa.right(x, ref)))
        first_right = next((a for a, g in zip(at, good) if g), words if r.correct else np.nan)
        row = dict(run=run, model=model, problem=r.problem, sample=r.sample, state=r.state, correct=r.correct,
                   words=words, think_words=len(t.split("</think>")[0].split()), first_any=at[0] if at else np.nan,
                   first_any_right=good[0] if at else np.nan, first_right=first_right, chars=len(t),
                   statements=";".join(f"{a}|{c}|{int(g)}" for a, c, g in zip(at, chars, good)))
        for n in GRID:
            k = [g for a, g in zip(at, good) if a <= n]
            row[f"last_{n}"] = float(k[-1]) if k else float(r.correct and words <= n)
        rows.append(row)
    return rows


def curves(d):
    ids, rng = sorted(d.problem.unique()), np.random.default_rng(12)
    draw = rng.integers(0, len(ids), (BOOT, len(ids)))

    def mean(x, v):
        return v.groupby(x.problem).mean().reindex(ids).to_numpy(float)

    rows = []
    for run in sa.RUNS + ["both"]:
        base = {}
        for m in sa.MODELS:
            x = d[(d.model == m) & ((d.run == run) | (run == "both"))]
            for n in GRID:
                v = {"right": mean(x, (x.first_right <= n).astype(float)),
                     "any": mean(x, (x.first_any <= n).astype(float)), "last": mean(x, x[f"last_{n}"])}
                f = x[x.first_any <= n]
                first = f.first_any_right.astype(str).isin(["True", "1.0"])
                row = dict(run=run, model=m, words=n, ended=100 * (x.words <= n).mean(), n_first=len(f),
                           first_statement_right=100 * first.mean())
                for k, a in v.items():
                    if m == "baseline":
                        base[k, n] = a
                    e = a - base[k, n]
                    b = e[draw].mean(1)
                    row.update({k: 100 * a.mean(), f"{k}_diff": 100 * e.mean(), f"{k}_lo": 100 * np.percentile(b, 2.5),
                                f"{k}_hi": 100 * np.percentile(b, 97.5)})
                rows.append(row)
    return pd.DataFrame(rows)


def text(d):
    g = d.groupby(["run", "model"], sort=False)
    return g.agg(words_mean=("words", "mean"), words_median=("words", "median"), think_mean=("think_words", "mean"),
                 think_median=("think_words", "median"),
                 reached=("first_right", lambda s: 100 * s.notna().mean())).reset_index()


def statements(r, unit="words"):
    """[(position, right)] of one row of length_per_answer.csv."""
    st = [tuple(map(int, x.split("|"))) for x in str(r.statements).split(";") if "|" in x]
    return [(s[0] if unit == "words" else s[1], s[2]) for s in st]


def value(a, T, rule="last"):
    """Grade of the answer a = (length, statements, final grade, ...) when it is stopped at length T."""
    if a[0] <= T:
        return a[2]
    k = [g for p, g in a[1] if p <= T]
    return float(any(k)) if rule == "any" else float(k[-1]) if k else 0.0


def split(d, variants=VARIANTS):
    """finishing + longer + sooner = gain, for every edited model and run."""
    ids, rng = sorted(d.problem.unique()), np.random.default_rng(13)
    draw = rng.integers(0, len(ids), (BOOT, len(ids)))
    rows = []
    for unit, rule, both in variants:
        A = {}
        for r in d.itertuples():
            st, ok = statements(r, unit), str(r.correct) == "True"
            if rule == "any":
                final = float(ok or any(g for _, g in st))
            else:
                final = float(st[-1][1] if st else 0) if r.state == "cut_think" else float(ok)
            A.setdefault((r.run, r.model, r.problem), []).append((getattr(r, unit), st, final, float(ok)))
        for run in sa.RUNS:
            for m in sa.MODELS[1:]:
                v = []
                for q in ids:
                    B, E = A[run, "baseline", q], A[run, m, q]
                    Sb, Se, Cb, Ce = (np.mean([a[i] for a in X]) for X, i in ((B, 3), (E, 3), (B, 2), (E, 2)))
                    at = np.mean([value(e, b[0], rule) for b in B for e in E])
                    base = np.mean([value(b, e[0], rule) for b in B for e in E]) if both else Cb
                    v.append((Se - Sb, (Cb - Sb) - (Ce - Se), at - base, (Ce - at) - (Cb - base)))
                v = np.array(v)
                assert np.allclose(v[:, 0], v[:, 1:].sum(1))
                b = v[draw].mean(1)
                row = dict(unit=unit, rule=rule, run=run, model=m,
                           stopped="both at the shorter" if both else "edited at the unedited length")
                for i, k in enumerate(("gain", "finishing", "sooner", "longer")):
                    row.update({k: 100 * v[:, i].mean(), f"{k}_lo": 100 * np.percentile(b[:, i], 2.5),
                                f"{k}_hi": 100 * np.percentile(b[:, i], 97.5)})
                rows.append(row)
    s = pd.DataFrame(rows)
    return s[["unit", "rule", "stopped"] + [c for c in s.columns if c not in ("unit", "rule", "stopped")]]


def run(only_tables=False):
    if not only_tables:
        sa.parallel(one, sa.jobs()).to_csv(sa.out("length_per_answer.csv"), index=False)
    d = pd.read_csv(sa.out("length_per_answer.csv"), low_memory=False)
    curves(d).to_csv(sa.out("length_curves.csv"), index=False)
    text(d).to_csv(sa.out("length_text.csv"), index=False)
    s = split(d)
    s.to_csv(sa.out("length_split.csv"), index=False)
    print(s[["unit", "rule", "stopped", "run", "model", "gain", "finishing", "longer", "sooner"]].round(1)
          .to_string(index=False))


if __name__ == "__main__":
    run("--tables" in sys.argv)
