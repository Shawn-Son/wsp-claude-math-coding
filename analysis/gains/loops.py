"""Where does the loop of a cut answer start?

A loop is one block of text, repeated word for word at least three times, up to the end of a cut answer. It starts at
the earliest point from which this holds, for any length of the block (at least 4 characters).

results/data/samples.csv also has a loop start, from analysis/text.py. That detector takes the shortest block that fits
and stops looking at 2,000 characters. If an answer is cut inside a long run of spaces or dots that is itself a part of
the repeated block, it takes this run for the loop and misses the real start; and it does not see longer blocks. This
concerns about 1 in 100 cut answers. The modules of this package use the starts written here (stated_answers.table()).

    python -m analysis.gains.loops             about 15 seconds; reads the raw outputs under runs/
    python -m analysis.gains.loops --check     compares 300 answers with an exhaustive search

Writes loops.csv, one row per cut MATH-500 answer: start (-1: no loop) and published_start, the one in samples.csv.
"""
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import stated_answers as sa

TAILS = (12, 48, 200, 800, 3200)


def start_for(a, p):
    """Start of the stretch at the end of a that repeats with period p."""
    differ = np.flatnonzero(a[:-p] != a[p:])
    return int(differ[-1]) + 1 if len(differ) else 0


def loop_start(s, tails=TAILS, most=400):
    """Earliest start over the periods suggested by earlier copies of the last characters, or -1."""
    n, best = len(s), -1
    a = np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32)
    for k in tails:
        if n < 3 * k // 2:
            break
        tail, end = s[-k:], n - 1
        for _ in range(most):
            i = s.rfind(tail, 0, end)
            if i < 0:
                break
            p, end = n - k - i, i + k - 1
            if p < 4:
                continue
            if 3 * p > n:
                break
            if s[n - 3 * p:n - p] == s[n - 2 * p:]:
                j = start_for(a, p)
                best = j if best < 0 else min(best, j)
                break
    return best


def exhaustive(s):
    """The same with every possible period."""
    n, a = len(s), np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32)
    if n < 12:
        return -1
    ok = np.ones(n - 8, bool)
    for k in range(8):                                     # ends of earlier copies of the last 8 characters
        ok &= a[7 - k:n - 1 - k] == a[n - 1 - k]
    found = [start_for(a, p) for p in (n - 8 - np.flatnonzero(ok))[::-1]
             if p >= 4 and 3 * p <= n and s[n - 3 * p:n - p] == s[n - 2 * p:]]
    return min(found) if found else -1


def cut(job):
    run, model = job
    d = sa.published()
    return sa.outputs(run, model), d[(d.run == run) & (d.session == model) & (d.state != "finished")]


def one(job):
    raw, d = cut(job)
    return [dict(run=job[0], model=job[1], problem=r.problem, sample=r.sample, state=r.state,
                 published_start=int(r.loop_onset) if r.loop else -1,
                 start=loop_start(raw[r.problem, r.sample])) for r in d.itertuples()]


def check(job):
    raw, d = cut(job)
    keys = random.Random(5).sample(list(zip(d.problem, d["sample"])), min(30, len(d)))
    return sum(loop_start(raw[k]) != exhaustive(raw[k]) for k in keys), len(keys)


JOBS = [(r, m) for r in sa.RUNS for m in sa.MODELS]


def run():
    d = sa.parallel(one, JOBS, 5)
    d.to_csv(sa.out("loops.csv"), index=False)
    both = d[(d.start >= 0) & (d.published_start >= 0)]
    moved = (both.start - both.published_start).abs() > 5
    print(f"loops: {(d.start >= 0).sum()} of {len(d)} cut answers; in samples.csv {(d.published_start >= 0).sum()}; "
          f"start moved by more than 5 characters: {moved.sum()} of {len(both)}")


if __name__ == "__main__":
    if "--check" in sys.argv:
        with ProcessPoolExecutor(5) as ex:
            print("differs from the exhaustive search: %d of %d" % tuple(map(sum, zip(*ex.map(check, JOBS)))))
    else:
        run()
