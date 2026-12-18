"""Shared utilities for the predictive supply-chain risk intelligence experiments.

Paths default to the project's shared folder and can be overridden with the
SCRI_DATA and SCRI_RESULTS environment variables, so the pipeline can be rerun
on any machine.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

DATA = os.environ.get("SCRI_DATA", "/mnt/project-files/data")
RESULTS = os.environ.get("SCRI_RESULTS", "/mnt/project-files/results")
TAB = os.path.join(RESULTS, "tables")
FIG = os.path.join(RESULTS, "figures")
for _d in (TAB, FIG):
    os.makedirs(_d, exist_ok=True)

SEED = 20261216
RNG = np.random.default_rng(SEED)

# Validated categorical palette (fixed order, never cycled)
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#8a8a8a"
INK = "#191919"
INK2 = "#666666"

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.6,
    "legend.frameon": False, "font.family": "DejaVu Sans", "axes.prop_cycle": matplotlib.cycler(color=PAL),
})


def savefig(fig, name):
    path = os.path.join(FIG, name if name.endswith(".png") else name + ".png")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def savetab(df, name, index=False, float_format="%.4f"):
    path = os.path.join(TAB, name if name.endswith(".csv") else name + ".csv")
    df.to_csv(path, index=index, float_format=float_format)
    return path


def savejson(obj, name):
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    return path


# ---------------------------------------------------------------- statistics
def diebold_mariano(e1, e2, h=1, power=2):
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction.

    e1, e2 are forecast errors of model 1 and model 2. A negative statistic means
    model 1 has lower loss. Returns (statistic, two-sided p-value).
    """
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    d = np.abs(e1) ** power - np.abs(e2) ** power
    T = len(d)
    dbar = d.mean()
    def acov(k):
        return np.sum((d[k:] - dbar) * (d[:T - k] - dbar)) / T
    var = acov(0) + 2 * sum(acov(k) for k in range(1, h))
    if var <= 0:
        var = acov(0)
    dm = dbar / np.sqrt(var / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dm * hln
    p = 2 * stats.t.sf(np.abs(stat), df=T - 1)
    return float(stat), float(p)


def mcnemar(y, p1, p2):
    """Exact/continuity-corrected McNemar test on two classifiers' hard predictions."""
    c1 = (p1 == y)
    c2 = (p2 == y)
    b = int(np.sum(c1 & ~c2))
    c = int(np.sum(~c1 & c2))
    if b + c == 0:
        return 0.0, 1.0, b, c
    if b + c < 25:
        p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
        return float("nan"), p, b, c
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return float(chi2), float(stats.chi2.sf(chi2, 1)), b, c


def bootstrap_ci(metric, y, s, n_boot=1000, alpha=0.05, rng=None, block=None):
    """Percentile bootstrap CI for metric(y, s). Optional moving-block bootstrap for series."""
    rng = rng or np.random.default_rng(SEED)
    y, s = np.asarray(y), np.asarray(s)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        if block:
            starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
            idx = np.concatenate([np.arange(st, st + block) for st in starts])[:n]
        else:
            idx = rng.integers(0, n, n)
        try:
            vals.append(metric(y[idx], s[idx]))
        except ValueError:
            continue
    vals = np.asarray(vals, float); vals = vals[np.isfinite(vals)]
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y, s)), float(lo), float(hi)


def paired_bootstrap_diff(metric, y, s1, s2, n_boot=1000, rng=None, block=None):
    """Bootstrap distribution of metric(model1) - metric(model2); returns diff, CI, p (two-sided)."""
    rng = rng or np.random.default_rng(SEED)
    y, s1, s2 = map(np.asarray, (y, s1, s2))
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        if block:
            starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
            idx = np.concatenate([np.arange(st, st + block) for st in starts])[:n]
        else:
            idx = rng.integers(0, n, n)
        try:
            diffs.append(metric(y[idx], s1[idx]) - metric(y[idx], s2[idx]))
        except ValueError:
            continue
    diffs = np.asarray(diffs, float); diffs = diffs[np.isfinite(diffs)]
    d0 = metric(y, s1) - metric(y, s2)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return float(d0), float(lo), float(hi), float(min(1.0, p))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def expected_calibration_error(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)
