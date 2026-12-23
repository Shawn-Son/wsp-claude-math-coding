"""How much do the credited scores depend on the rule in stated_answers.py? Comparison only: the rule stays.

    python -m analysis.gains.rule_variants     about 40 seconds; reads the raw outputs under runs/

Writes rule_variants.csv: credited score of the unedited model and credited gain of every edit, per rule and run.
"""
import re
from collections import Counter

import pandas as pd

from . import stated_answers as sa

HYPO = re.compile(r'(?:would|should|must) be', re.I)
# strict variant: a statement is dropped when its own sentence is conditional, hedged or a question
HEDGE = re.compile(r'\b(?:if|whether|unless|maybe|perhaps|suppose|assum\w*|meant?|means|recall|could|might|would|should'
                   r'|usually|another|other|similar|typical\w*|common)\b', re.I)
RULES = ("last (main rule)", "first", "most frequent", "last, without 'would/should/must be'", "last, outright only",
         "last, boxed only", "any", "last, also when cut while answering")


def outright(t, s):
    p = s[0]
    start = max(t.rfind(c, 0, p) + len(c) for c in ('\n', '. ', '? ', '! '))
    end = t.find('\n', p)
    line = t[p:end if end >= 0 else len(t)]
    first = re.split(r'(?<=[^\d\s])\.\s|(?<=\d)\.\s', line)[0]
    return not HEDGE.search(t[start:p] + line[:25]) and '?' not in first


def one(job):
    sa.quiet()
    run, model, _ = job
    raw, rows = sa.outputs(run, model), []
    for r in sa.rows_of(job).itertuples():
        ok, ref = float(r.correct), sa.meta()[r.problem]["answer"]
        v = dict.fromkeys(RULES, ok)
        if r.state != "finished":
            t = sa.before_loop(raw[r.problem, r.sample], r)
            st = sa.stated(t)

        def grade(s):
            return float(sa.right(s, ref)) if s else 0.0

        if r.state == "cut_think":
            firm = [s for s in st if s[1] == "box" or not HYPO.search(t[s[0]:s[0] + 40])]
            box = [s for s in st if s[1] == "box"]
            common = Counter(x for _, _, x in st).most_common(1)
            last = grade(st[-1][2] if st else "")
            v = dict(zip(RULES, (
                last, grade(st[0][2] if st else ""), grade(common[0][0] if common else ""),
                grade(firm[-1][2] if firm else ""),
                grade(next((s[2] for s in reversed(st) if outright(t, s)), "")), grade(box[-1][2] if box else ""),
                max([grade(x) for x in dict.fromkeys(x for _, _, x in st)] or [0.0]), last)))
        elif r.state == "cut_answer":
            v[RULES[-1]] = max(ok, float(bool(st) and sa.right(st[-1][2], ref)))
        rows.append(dict(run=run, model=model, **v))
    return rows


def run():
    models = sa.MODELS[:4]
    m = 100 * sa.parallel(one, sa.jobs(models)).groupby(["run", "model"]).mean()
    rows = []
    for v in RULES:
        for r in sa.RUNS:
            b = m.loc[(r, "baseline"), v]
            rows.append(dict(rule=v, run=r, baseline=b,
                             **{f"gain_{n.split('-')[0]}": m.loc[(r, n), v] - b for n in models[1:]}))
    t = pd.DataFrame(rows)
    t.to_csv(sa.out("rule_variants.csv"), index=False)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    run()
