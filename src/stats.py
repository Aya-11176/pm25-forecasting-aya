"""Statistical analysis (protocol section 7): bootstrap CIs, paired Wilcoxon, Holm-Bonferroni, permutation tests."""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from . import config as C


def mean_sd(x):
    x = np.asarray(x, float); return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else np.nan


def boot_ci_mean(x, n_boot=C.N_BOOT, seed=C.SEED, alpha=.05):
    """Percentile bootstrap CI of the mean of a small sample (e.g. 5 fold scores). Narrow and optimistic when n=5."""
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def cluster_boot_rmse(y, p, groups, n_boot=C.N_BOOT, seed=C.SEED, alpha=.05):
    """95% CI of pooled RMSE, resampling STATIONS (clusters) with replacement - respects within-station dependence."""
    y, p, g = np.asarray(y, float), np.asarray(p, float), np.asarray(groups)
    ids = np.unique(g); se = {i: ((y[g == i] - p[g == i]) ** 2).sum() for i in ids}; n = {i: (g == i).sum() for i in ids}
    S = np.array([se[i] for i in ids]); N = np.array([n[i] for i in ids]); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    r = np.sqrt(S[idx].sum(1) / N[idx].sum(1))
    return float(np.sqrt(S.sum() / N.sum())), float(np.quantile(r, alpha / 2)), float(np.quantile(r, 1 - alpha / 2))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def paired_wilcoxon(a, b):
    """Two-sided paired Wilcoxon signed-rank (exact when n small). Returns W, p, rank-biserial r."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0): return 0.0, 1.0, 0.0
    res = stats.wilcoxon(d, alternative="two-sided", method="auto", zero_method="wilcox")
    nz = d[d != 0]; ranks = stats.rankdata(np.abs(nz))
    wp, wm = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    return float(res.statistic), float(res.pvalue), float((wp - wm) / (wp + wm))


def exact_min_p(n):
    """Smallest attainable two-sided exact Wilcoxon p-value with n paired observations."""
    return 2.0 / 2 ** n


def sign_flip_permutation(d, n_perm=C.N_PERM, seed=C.SEED):
    """Paired permutation test on differences: randomly flip signs, statistic = mean difference (two-sided)."""
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    if len(d) <= 12:                                            # enumerate all 2^n sign patterns exactly
        signs = np.array(list(itertools.product([-1, 1], repeat=len(d))))
        null = (signs * d).mean(1)
    else:
        null = (rng.choice([-1, 1], size=(n_perm, len(d))) * d).mean(1)
    obs = d.mean()
    return float((np.sum(np.abs(null) >= abs(obs) - 1e-12) + (0 if len(d) <= 12 else 1)) / (len(null) + (0 if len(d) <= 12 else 1)))


def paired_comparison(name_a, name_b, fold_a, fold_b, station_a=None, station_b=None, metric="rmse"):
    """One comparison (A vs B, lower is better). fold_*: arrays over the 5 folds; station_*: per-station metric (optional)."""
    d = np.asarray(fold_a, float) - np.asarray(fold_b, float)
    W, p, r = paired_wilcoxon(fold_a, fold_b); lo, hi = boot_ci_mean(d)
    out = {"model_a": name_a, "model_b": name_b, "metric": metric, "level": "fold (n=%d)" % len(d), "n_pairs": len(d),
           "mean_a": float(np.mean(fold_a)), "mean_b": float(np.mean(fold_b)), "mean_diff_a_minus_b": float(d.mean()),
           "diff_ci95_low": lo, "diff_ci95_high": hi, "wilcoxon_W": W, "p_wilcoxon": p, "effect_size_rank_biserial": r,
           "p_permutation": sign_flip_permutation(d), "min_attainable_p": exact_min_p(len(d)),
           "a_better_in_n_pairs": int((d < 0).sum())}
    rows = [out]
    if station_a is not None:
        ds = np.asarray(station_a, float) - np.asarray(station_b, float)
        W, p, r = paired_wilcoxon(station_a, station_b); lo, hi = boot_ci_mean(ds)
        rows.append({"model_a": name_a, "model_b": name_b, "metric": metric, "level": "station (n=%d)" % len(ds), "n_pairs": len(ds),
                     "mean_a": float(np.mean(station_a)), "mean_b": float(np.mean(station_b)), "mean_diff_a_minus_b": float(ds.mean()),
                     "diff_ci95_low": lo, "diff_ci95_high": hi, "wilcoxon_W": W, "p_wilcoxon": p, "effect_size_rank_biserial": r,
                     "p_permutation": sign_flip_permutation(ds), "min_attainable_p": 0.0, "a_better_in_n_pairs": int((ds < 0).sum())})
    return rows


def station_rmse(oof: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
    s = df.loc[oof["row_id"], C.STATION].to_numpy()
    e2 = pd.Series((oof["y"].to_numpy() - oof["pred"].to_numpy()) ** 2, index=s)
    return np.sqrt(e2.groupby(level=0).mean())


# ----------------------------------------------------------------------------------- ranking stability
def spearman_rank(a: pd.Series, b: pd.Series):
    j = a.index.intersection(b.index); return float(stats.spearmanr(a[j], b[j])[0])


def jaccard_topk(a: pd.Series, b: pd.Series, k: int):
    j = a.index.intersection(b.index)
    A, B = set(a[j].nlargest(k).index), set(b[j].nlargest(k).index)
    return len(A & B) / len(A | B)


def overlap_topk(a: pd.Series, b: pd.Series, k: int):
    j = a.index.intersection(b.index)
    return len(set(a[j].nlargest(k).index) & set(b[j].nlargest(k).index)) / k
