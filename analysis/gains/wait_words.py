"""How often does each model write "Wait" on MATH-500, with the verbatim loops left out?

    python -m analysis.gains.wait_words     about 10 seconds; reads the raw outputs under runs/

Writes wait_words.csv: occurrences per 1,000 words in the whole output, in the text before the loop, and in finished
answers; and, on problems that both models finished at least once, in the finished answers of both.
"""
import re

import pandas as pd

from . import stated_answers as sa

WAIT = re.compile(r"\bwait\b", re.I)


def one(job):
    run, model = job
    raw, d, rows = sa.outputs(run, model), sa.table(), []
    for r in d[(d.run == run) & (d.session == model)].itertuples():
        t = raw[r.problem, r.sample]
        p = sa.before_loop(t, r)
        rows.append(dict(run=run, model=model, problem=r.problem, state=r.state, waits=len(WAIT.findall(t)),
                         words=len(t.split()), waits_before=len(WAIT.findall(p)), words_before=len(p.split())))
    return rows


def rate(x, a="waits", b="words"):
    return 1000 * x[a].sum() / x[b].sum()


def run():
    d = sa.parallel(one, [(r, m) for r in sa.RUNS for m in sa.MODELS], 5)
    f, rows = d[d.state == "finished"], []
    for r in sa.RUNS:
        base = f[(f.run == r) & (f.model == "baseline")]
        for m in sa.MODELS:
            x, g = d[(d.run == r) & (d.model == m)], f[(f.run == r) & (f.model == m)]
            k = set(base.problem) & set(g.problem)
            rows.append(dict(run=r, model=m, whole=rate(x), before_loop=rate(x, "waits_before", "words_before"),
                             finished=rate(g), both_finished=len(k), both_baseline=rate(base[base.problem.isin(k)]),
                             both_edited=rate(g[g.problem.isin(k)])))
    o = pd.DataFrame(rows)
    o.to_csv(sa.out("wait_words.csv"), index=False)
    print(o.round(1).to_string(index=False))


if __name__ == "__main__":
    run()
