# AirAttn: Sum-Only Over-the-Air Attention for Private and Scalable Edge LLM Inference
# Author: Huang Zhen
# Last modified: 2026-11-25
"""Macro F1 over the three datasets and paired bootstrap intervals (Section VI-A): 10^4 resamples with a fixed seed;
with several channel draws per question, the two-level bootstrap resamples the questions and then their draws."""
import random

import numpy as np

DATASETS = ("hotpotqa", "2wiki", "musique")
BOOT, SEED = 10000, 20261103


def by_ds(recs):
    return {d: [r for r in recs if r["dataset"] == d] for d in DATASETS}


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def macro(groups, key, metric="f1"):
    """Macro F1 (%): the mean over the datasets of the mean F1 of trajectory `key`."""
    return mean([100 * mean([r[metric][key] for r in groups[d]]) for d in DATASETS if groups[d]])


def boot_diff(groups, ka, kb, metric="f1"):
    """Macro difference (ka - kb) and its 95% paired bootstrap interval, resampling the questions within the
    datasets."""
    rng = random.Random(SEED)
    diffs = {d: [r[metric][ka] - r[metric][kb] for r in groups[d]] for d in DATASETS if groups[d]}
    point = mean([100 * mean(v) for v in diffs.values()])
    stats = []
    for _ in range(BOOT):
        stats.append(mean([100 * mean([v[rng.randrange(len(v))] for _ in range(len(v))]) for v in diffs.values()]))
    stats.sort()
    return point, stats[int(0.025 * BOOT)], stats[int(0.975 * BOOT) - 1]


def boot2(reals, ka, kb, metric="f1"):
    """Macro difference (ka - kb) over the channel draws `reals` (lists of records aligned by question) and its 95%
    interval by the two-level paired bootstrap: within every dataset the questions are drawn with replacement, then for
    every drawn question its draws are drawn with replacement, the differences are averaged and the datasets
    macro-averaged, 10^4 times; with one draw it is boot_diff."""
    if len(reals) == 1:
        return boot_diff(by_ds(reals[0]), ka, kb, metric)
    rng = np.random.default_rng(SEED)
    nr, point, stats = len(reals), [], []
    for d in DATASETS:
        idx = [i for i, r in enumerate(reals[0]) if r["dataset"] == d]
        if not idx:
            continue
        D = np.array([[100 * (reals[j][i][metric][ka] - reals[j][i][metric][kb]) for j in range(nr)] for i in idx])
        point.append(D.mean())
        qi = rng.integers(0, len(idx), size=(BOOT, len(idx)))
        ri = rng.integers(0, nr, size=(BOOT, len(idx), nr))
        stats.append(D[qi[..., None], ri].mean(axis=(1, 2)))
    st = np.sort(np.mean(stats, axis=0))
    return float(np.mean(point)), float(st[int(0.025 * BOOT)]), float(st[int(0.975 * BOOT) - 1])


def rmean(reals, f, key=None):
    """Mean of f(records) over the draws that hold the trajectory `key` (all draws when key is None)."""
    vals = [f(rr) for rr in reals if key is None or key in rr[0]["f1"]]
    return float(np.mean(vals))


TS_GRID = [(t, s) for t in (1.0, 0.8, 0.6, 0.4) for s in (1.0, 0.8, 0.6, 0.4)]   # (T, S) pairs of the APE grid


def select_temperature(recs):
    """(T, S) with the largest macro F1 of exact aggregation on the calibration questions, ties to the earlier pair of
    TS_GRID; recs hold the trajectories g_par_1_<T>_<S> (scripts/run_supplementary.py, run q3cal)."""
    def macro_grid(k):
        by = {d: [r["f1"][k] for r in recs if r["dataset"] == d] for d in DATASETS}
        return sum(100 * sum(v) / len(v) for v in by.values() if v) / sum(1 for v in by.values() if v)
    sc = [(macro_grid(f"g_par_1_{t}_{s}"), -i, t, s) for i, (t, s) in enumerate(TS_GRID)]
    best = max(sc)
    return {"n": len(recs), "temp": best[2], "scale": best[3], "macro_f1": best[0],
            "grid": {f"{t}_{s}": round(m, 2) for m, _, t, s in sc}}
