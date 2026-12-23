"""Do the edited models find the right answer sooner, or do they only say sooner that it is the answer?

A check on the "sooner" part of equal_length.py. That part uses stated answers ("the answer is ..."). Here the reference
answer only has to be WRITTEN somewhere in the text, stated or not.

  Problems  those whose reference has at least 3 characters after normalisation and does not occur in the question
            (short references such as "5" turn up by chance).
  Text      as in equal_length.py: the output without its verbatim loop. Length in words.
  written   the reference occurs in the text and is not part of a longer number or word. White space, $ and commas
            separate nothing here: 125 is also found in "12 5" and "1,125". No answer in this study is affected.
  stated    a stated answer (rule of stated_answers.py, any statement) is right.
  seen      written, or stated in another form.
  Control   the same search for the reference of another problem from the same set.

The split of equal_length.py (finishing, longer, sooner), with every answer credited in which the right answer was seen,
next to the same split for stated answers on the same problems. sooner_both_stopped stops both models at the shorter of
their two lengths. shrink = by how much crediting makes the gain smaller (%); removal_share = finishing + longer as a
share of the gain (%).

    python -m analysis.gains.written_by_length              about 15 seconds; reads the raw outputs under runs/
                                                            and length_per_answer.csv
    python -m analysis.gains.written_by_length --tables     only the tables, from the two per-answer files

Writes written_per_answer.csv (no answer text), written_curves.csv and written_split.csv.
"""
import random
import re
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from . import stated_answers as sa

GRID = [250, 500, 750, 1000, 1500, 2000, 3000]
PARTS = 2


def spaced(t):
    """stated_answers.norm without the removal of $ and white space."""
    for a, b in (('\\dfrac', '\\frac'), ('\\tfrac', '\\frac'), ('\\left', ''), ('\\right', ''), ('\\!', ''),
                 ('\\,', ' '), ('\\ ', ' '), ('\\;', ' '), ('\\%', '%'), ('^\\circ', ''), ('^{\\circ}', ''),
                 ('\\displaystyle', '')):
        t = t.replace(a, b)
    return re.sub(r'\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}', r'\1', t)


def first_written(t, a):
    """Number of words up to the first place where a (normalised) is written in t, or nan."""
    keep = np.frombuffer(t.encode('utf-32-le'), dtype=np.uint32)
    solid = ~np.isin(keep, [ord(c) for c in ' \t\n\r\x0b\x0c$\xa0\u2009\u202f'])
    where = np.flatnonzero(solid)
    s = ''.join(map(chr, keep[where]))
    i = s.find(a)
    while i >= 0:
        j = i + len(a)
        l = s[i - 1] if i and where[i] - where[i - 1] == 1 else ' '
        r = s[j] if j < len(s) and where[j] - where[j - 1] == 1 else ' '
        r2 = s[j + 1] if j + 1 < len(s) and where[j + 1] - where[j] == 1 else ' '
        minus = i and s[i - 1] == '-' and a[0].isdigit()
        if not (minus or (a[0].isalnum() and (l.isalnum() or l == '.')) or (a[-1].isalnum() and r.isalnum())
                or (a[-1].isdigit() and r in '.,' and r2.isdigit())):
            return len(t[:where[j - 1] + 1].split())
        i = s.find(a, i + 1)
    return np.nan


@lru_cache(None)
def problems():
    n = {i: sa.norm(r["answer"]) for i, r in sa.meta().items()}
    return sorted(i for i in n if len(n[i]) >= 3 and np.isnan(first_written(spaced(sa.meta()[i]["prompt"]), n[i])))


def one(job):
    run, model, part = job
    raw, ids, rng, rows = sa.outputs(run, model), problems(), random.Random(100 + part), []
    d = sa.table()
    d = d[(d.run == run) & (d.session == model) & d.problem.isin(ids[part::PARTS])]
    for r in d.itertuples():
        t, ref, other = spaced(sa.before_loop(raw[r.problem, r.sample], r)), sa.norm(sa.meta()[r.problem]["answer"]), r.problem
        while sa.norm(sa.meta()[other]["answer"]) == ref:
            other = rng.choice(ids)
        rows.append(dict(run=run, model=model, problem=r.problem, sample=r.sample, written=first_written(t, ref),
                         control=first_written(t, sa.norm(sa.meta()[other]["answer"]))))
    return rows


def tables(d, answers):
    """(curves, split) from the rows of written_per_answer.csv and of length_per_answer.csv."""
    key = ["run", "model", "problem", "sample"]
    d = d.merge(answers[key + ["words", "first_right", "correct"]], on=key, validate="one_to_one")
    d["seen"] = d[["written", "first_right"]].min(axis=1)          # written anywhere, or stated in another form
    d["correct"] = d.correct.astype(str).eq("True").astype(float)
    ids, rng = sorted(d.problem.unique()), np.random.default_rng(14)
    draw = rng.integers(0, len(ids), (10_000, len(ids)))

    def ci(v):
        return 100 * v.mean(), *(100 * np.percentile(v[draw].mean(1), [2.5, 97.5]))

    A = {k: {c: x.sort_values(["problem", "sample"])[c].to_numpy(float).reshape(len(ids), 3)
             for c in ("seen", "written", "control", "first_right", "words", "correct")}
         for k, x in d.groupby(["run", "model"])}
    curves, split = [], []
    for run in sa.RUNS:
        U = A[run, "baseline"]
        for m in sa.MODELS:
            E = A[run, m]
            for n in GRID:
                row = dict(run=run, model=m, words=n, control=100 * (E["control"] <= n).mean())
                for k, c in (("seen", "seen"), ("stated", "first_right")):
                    e = (E[c] <= n).mean(1)
                    diff = ci(e - (U[c] <= n).mean(1))
                    row.update(dict(zip((k, f"{k}_diff", f"{k}_lo", f"{k}_hi"), (100 * e.mean(), *diff))))
                curves.append(row)
            for k, c in (("seen", "seen"), ("stated", "first_right")):
                Ce, Cu = np.isfinite(E[c]).mean(1), np.isfinite(U[c]).mean(1)
                Se, Su = E["correct"].mean(1), U["correct"].mean(1)
                row = dict(run=run, model=m, counted=k, problems=len(ids), score=100 * Se.mean(),
                           credited=100 * Ce.mean(), control=100 * np.isfinite(E["control"]).mean())
                if m != "baseline":
                    T, L = U["words"][:, :, None], E["words"][:, None, :]
                    e, u = E[c][:, None, :], U[c][:, :, None]
                    at, short = (e <= T).mean((1, 2)), np.minimum(T, L)
                    for name, v in (("gain", Se - Su), ("credited_gain", Ce - Cu),
                                    ("finishing", (Cu - Su) - (Ce - Se)), ("longer", Ce - at), ("sooner", at - Cu),
                                    ("sooner_both_stopped", (e <= short).mean((1, 2)) - (u <= short).mean((1, 2)))):
                        row.update(dict(zip((name, f"{name}_lo", f"{name}_hi"), ci(v))))
                    row["shrink"] = 100 * (1 - row["credited_gain"] / row["gain"])
                    row["removal_share"] = 100 * (row["finishing"] + row["longer"]) / row["gain"]
                split.append(row)
    return pd.DataFrame(curves), pd.DataFrame(split)


def run(only_tables=False):
    if not only_tables:
        sa.parallel(one, sa.jobs(parts=PARTS)).to_csv(sa.out("written_per_answer.csv"), index=False)
    c, s = tables(pd.read_csv(sa.out("written_per_answer.csv")),
                  pd.read_csv(sa.out("length_per_answer.csv"), low_memory=False))
    c.to_csv(sa.out("written_curves.csv"), index=False)
    s.to_csv(sa.out("written_split.csv"), index=False)
    print(s[["run", "model", "counted", "score", "credited", "control", "gain", "finishing", "longer", "sooner",
             "sooner_both_stopped", "shrink", "removal_share"]].round(1).to_string(index=False))


if __name__ == "__main__":
    run("--tables" in sys.argv)
