"""Statistics fixed by docs/analysis-plan.md: paired bootstrap over problems, Holm, exact McNemar."""
import numpy as np
from scipy import stats as st

from .config import BOOT_REPS, SEED


def paired_bootstrap(diff, reps=BOOT_REPS, seed=SEED):
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(reps, len(diff)))
    boot = np.round(diff[idx].mean(axis=1), 12)  # ties at 0 must not depend on float rounding
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi),
            "p": float(min(1.0, max(p, 1 / reps)))}


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()


def mcnemar_exact(b, c):
    if b + c == 0:
        return 1.0
    return float(st.binomtest(min(b, c), b + c, 0.5).pvalue)


def mde(diff, alpha=0.05, power=0.8):
    diff = np.asarray(diff, dtype=float)
    z = st.norm.ppf(1 - alpha / 2) + st.norm.ppf(power)
    return float(z * diff.std(ddof=1) / np.sqrt(len(diff)))


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
