"""Had the model already stated the right answer when its reasoning was cut?

The rule below was written after reading run-1 outputs of the unedited model only. It was then applied unchanged to
run 2 and to every edited model.

  Answers  MATH-500 answers cut while thinking (token limit reached, no </think>).
  Text     the reasoning before the verbatim loop starts (loops.py); the whole reasoning if there is no loop.
  Stated   a non-empty \\boxed{...}, or what follows "answer is", "answer:", "final answer:", "the answer would be",
           "answer = " and the like on the same line.
  Right    the LAST stated answer, graded with the study's own grader (wsp.grade.math_grade, Math-Verify).
  Control  the same statement graded against the reference answer of another, randomly drawn problem.

The credited score counts a cut answer as right if its last stated answer is right, and every other answer as it was
measured. Known limits: the rule misses answers put in other words, and it counts conditional and negated statements
("the answer is not 49") as answers. Its output was not validated by hand.

    python -m analysis.gains.stated_answers              about 40 seconds; reads the raw outputs under runs/
    python -m analysis.gains.stated_answers --tables     only the tables, from the stored per-answer file

Writes stated_per_answer.csv (no answer text) and stated_scores, _cross_run, _gained, _by_level and _position.csv.
"""
import logging
import random
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from .. import config, load

MODELS = ["baseline", "sonnet-math-r1", "opus-math-r1", "fable-math-r1", "fable-math-r1-round2"]
RUNS = ["s0", "s1000"]
PARTS = 4
BOOT = 10_000
KEY = ["run", "session", "problem", "sample"]


def out(name):
    return config.out("gains", name)


# ------------------------------------------------------------------ the rule (do not change)
CUE = re.compile(r'(?:final answer|the answer|answer)\b[*_`"\s]*(?:is|:|=|would be|should be|must be)[*_`"\s]*:?\s*'
                 r'([^\n]+)', re.I)
BAD = re.compile(r'^(|\.{2,}|…|\\?l?dots|answer|final answer|your answer|the answer|result|the result|x|value|number'
                 r'|ans)$', re.I)


def boxed(t):
    found = []
    for m in re.finditer(r'\\boxed\s*\{', t):
        d, i = 1, m.end()
        while i < len(t) and d:
            d += (t[i] == '{') - (t[i] == '}')
            i += 1
        if d == 0:
            found.append((m.start(), t[m.end():i - 1].strip()))
    return found


def stated(t):
    """[(position, 'box' or 'cue', text)] in order of appearance."""
    o = [(p, 'box', '\\boxed{' + x + '}') for p, x in boxed(t) if not BAD.match(x)]
    for m in CUE.finditer(t):
        x = m.group(1).strip()
        if '\\boxed' in x:
            continue
        x = re.split(r'(?<=[^\d\s])\.\s|\.$|\?\s|\s\(|;', x)[0].strip(' *_`".')
        if re.search(r'[\d\\]', x) or re.fullmatch(r'\(?[A-Z]\)?|[a-z]', x) or '$' in x:
            o.append((m.start(), 'cue', x[:160]))
    return sorted(o)


@lru_cache(None)
def right(x, reference):
    from wsp.grade import math_grade
    try:
        if '$' in x or '\\boxed' in x:
            return math_grade(x, reference) == 'correct'
        return math_grade('$' + x + '$', reference) == 'correct' or math_grade(x, reference) == 'correct'
    except Exception:
        return False


# ------------------------------------------------------------------ looser measure: the reference occurs in the text
def norm(t):
    for a, b in (('\\dfrac', '\\frac'), ('\\tfrac', '\\frac'), ('\\left', ''), ('\\right', ''), ('\\!', ''),
                 ('\\,', ''), ('\\ ', ''), ('\\;', ''), ('$', ''), ('\\%', '%'), ('^\\circ', ''), ('^{\\circ}', ''),
                 ('\\displaystyle', '')):
        t = t.replace(a, b)
    t = re.sub(r'\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}', r'\1', t)
    return re.sub(r'\s+', '', t)


def occurs(text, a):
    """a occurs in text (both normalised) and is not part of a longer number or word."""
    i = text.find(a)
    while i >= 0:
        l = text[i - 1] if i else ' '
        r = text[i + len(a)] if i + len(a) < len(text) else ' '
        r2 = text[i + len(a) + 1] if i + len(a) + 1 < len(text) else ' '
        bad = ((a[0].isalnum() and (l.isalnum() or l in '.')) or (a[-1].isalnum() and r.isalnum())
               or (a[-1].isdigit() and r in '.,' and r2.isdigit()) or (a[0].isdigit() and l == '-'))
        if not bad:
            return True
        i = text.find(a, i + 1)
    return False


# ------------------------------------------------------------------ data
def meta():
    """{problem: row with prompt, answer and level}; data/ is not distributed (wsp/data.py prepares it)."""
    return load.problem_meta("math")


def outputs(run, model):
    """{(problem, sample): raw text} of one evaluation; runs/ is not distributed."""
    rows = load.outputs(load.eval_path("math", run, model))
    return {(p, s["index"]): s["raw"] for p, samples in rows.items() for s in samples}


def published():
    """The math answers of the five models in results/data/, one row per answer."""
    a, b = (pd.read_csv(config.OUT / "data" / f, low_memory=False) for f in ("samples.csv", "samples_rounds.csv"))
    d = pd.concat([a[a.domain == "math"], b[(b.domain == "math") & (b.session == MODELS[-1])]], ignore_index=True)
    d = d.drop_duplicates(KEY)
    return d.assign(correct=d.correct.astype(str) == "True", loop=d.loop.astype(str) == "True")


def table():
    """published(), with the loop starts of loops.py in place of its own."""
    x = pd.read_csv(out("loops.csv")).rename(columns={"model": "session", "start": "loop_onset"})
    d = published().drop(columns=["loop", "loop_onset"])
    d = d.merge(x[KEY + ["loop_onset"]], on=KEY, how="left", validate="one_to_one")
    d["loop_onset"] = d.loop_onset.fillna(-1).astype(int)
    return d.assign(loop=d.loop_onset >= 0)


def rows_of(job):
    """The rows of table() for one (run, model, part); a part is every PARTS-th problem."""
    run, model, part = job
    d = table()
    return d[(d.run == run) & (d.session == model) & d.problem.isin(sorted(meta())[part::PARTS])]


def before_loop(text, r):
    return text[:r.loop_onset] if r.loop else text


def jobs(models=MODELS, parts=PARTS):
    return [(r, m, p) for r in RUNS for m in models for p in range(parts)]


def parallel(work, todo, workers=8):
    """One table from the rows that work(job) returns for every job."""
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame([row for part in ex.map(work, todo) for row in part])


def quiet():
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)


# ------------------------------------------------------------------ per answer
def one(job):
    quiet()
    run, model, part = job
    raw, ids, rng, rows = outputs(run, model), sorted(meta()), random.Random(part), []
    for r in rows_of(job).itertuples():
        row = dict(run=run, model=model, problem=r.problem, sample=r.sample, level=r.level, state=r.state,
                   correct=r.correct)
        if r.state == "cut_think":
            t, ref = before_loop(raw[r.problem, r.sample], r), meta()[r.problem]["answer"]
            st = stated(t)
            other = r.problem
            while other == r.problem:
                other = rng.choice(ids)
            distinct = list(dict.fromkeys(x for _, _, x in st))
            box = [x for _, k, x in st if k == "box"]
            first = next((p for p, _, x in st if right(x, ref)), None)
            n = norm(ref)
            row.update(loop=r.loop, chars_before_loop=len(t), n_stated=len(st),
                       last_right=bool(st) and right(st[-1][2], ref),
                       any_right=any(right(x, ref) for x in distinct[-60:]),
                       last_box_right=bool(box) and right(box[-1], ref),
                       control_last=bool(st) and right(st[-1][2], meta()[other]["answer"]), first_right_char=first,
                       long_reference=len(n) >= 3, reference_in_question=occurs(norm(meta()[r.problem]["prompt"]), n),
                       contains=occurs(norm(t), n))
        rows.append(row)
    return rows


# ------------------------------------------------------------------ tables
def tables(d):
    """The five tables, as {name: DataFrame}, from the per-answer rows."""
    ids, rng, d = sorted(d.problem.unique()), np.random.default_rng(11), d.copy()
    draw = rng.integers(0, len(ids), (BOOT, len(ids)))
    for c in ("last_right", "any_right", "last_box_right", "control_last", "contains", "long_reference",
              "reference_in_question"):
        d[c] = d[c].map({True: True, "True": True}).fillna(False).astype(bool)
    d["credited"] = np.where(d.state == "cut_think", d.last_right, d.correct)
    m = {(r, n, k): x.groupby("problem")[k].mean().reindex(ids).to_numpy(float)
         for (r, n), x in d.groupby(["run", "model"]) for k in ("correct", "credited")}

    def ci(v):
        lo, hi = np.percentile(v[draw].mean(1), [2.5, 97.5])
        return 100 * v.mean(), 100 * lo, 100 * hi

    rows = []
    for r in RUNS:
        for n in MODELS:
            x = d[(d.run == r) & (d.model == n)]
            c = x[x.state == "cut_think"]
            q = c[c.long_reference & ~c.reference_in_question]
            a, b = m[r, n, "correct"], m[r, n, "credited"]
            a0, b0 = m[r, "baseline", "correct"], m[r, "baseline", "credited"]
            g, h, e = ci(a - a0), ci(b - b0), ci((b - b0) - (a - a0))
            rows.append(dict(run=r, model=n, score=100 * a.mean(), score_credited=100 * b.mean(), cut_thinking=len(c),
                             states_an_answer=100 * (c.n_stated > 0).mean(), last_right=100 * c.last_right.mean(),
                             any_right=100 * c.any_right.mean(), last_box_right=100 * c.last_box_right.mean(),
                             control_last=100 * c.control_last.mean(), contains_reference=100 * q.contains.mean(),
                             contains_n=len(q), gain=g[0], gain_lo=g[1], gain_hi=g[2], gain_credited=h[0],
                             gain_credited_lo=h[1], gain_credited_hi=h[2], change=e[0], change_lo=e[1],
                             change_hi=e[2]))
    scores, rows, gained = pd.DataFrame(rows), [], []
    level = d.drop_duplicates("problem").set_index("problem").level.reindex(ids).to_numpy()
    for a, b in (("s0", "s1000"), ("s1000", "s0")):
        k = np.rint(3 * m[a, "baseline", "credited"]).astype(int)
        for name, sel in (("0 of 3", k == 0), ("1 of 3", k == 1), ("2 or 3 of 3", k >= 2)):
            rows.append(dict(grouped_in=a, scored_in=b, group=name, problems=int(sel.sum()),
                             **{n: 100 * m[b, n, "correct"][sel].mean() for n in MODELS}))
        for n in MODELS[1:]:
            g = (m[a, n, "correct"] > .5) & (m[a, "baseline", "correct"] < .5)
            other = m[b, "baseline", "credited"] > 0
            only = other & (m[b, "baseline", "correct"] == 0)          # reached, but only inside cut reasoning
            unsolved = (m[a, n, "correct"] < .5) & (m[a, "baseline", "correct"] < .5)
            matched = sum((level[g] == l).mean() * other[level == l].mean() for l in np.unique(level[g]))
            gained.append(dict(run=a, model=n, gained=int(g.sum()), stated_in_other_run=100 * other[g].mean(),
                               only_in_cut_text=100 * only[g].mean(), still_unsolved=int(unsolved.sum()),
                               still_unsolved_stated=100 * other[unsolved].mean(), level_matched=100 * matched,
                               all_problems=100 * other.mean(),
                               # share of answers that reach the right answer on these problems, in the other run
                               baseline_reaches=100 * m[b, "baseline", "credited"][g].mean(),
                               edited_reaches=100 * m[b, n, "credited"][g].mean()))
    b = d[(d.model == "baseline") & (d.state == "cut_think")]
    by_level = b.groupby(["run", "level"]).agg(answers=("last_right", "size"), last_right=("last_right", "mean"))
    w = b[b.first_right_char.notna() & (b.loop.astype(str) == "True")]
    w = w.assign(share=w.first_right_char / w.chars_before_loop, rest=w.chars_before_loop - w.first_right_char)
    return dict(scores=scores, cross_run=pd.DataFrame(rows), gained=pd.DataFrame(gained),
                by_level=by_level.reset_index(), position=w.groupby("run")[["share", "rest"]].median().reset_index())


def run(only_tables=False):
    if not only_tables:
        parallel(one, jobs()).to_csv(out("stated_per_answer.csv"), index=False)
    t = tables(pd.read_csv(out("stated_per_answer.csv"), low_memory=False))
    for name, df in t.items():
        df.to_csv(out(f"stated_{name}.csv"), index=False)
    cols = ["run", "model", "score", "score_credited", "last_right", "control_last", "gain", "gain_credited",
            "gain_credited_lo", "gain_credited_hi"]
    print(t["scores"][cols].round(1).to_string(index=False))


if __name__ == "__main__":
    run("--tables" in sys.argv)
