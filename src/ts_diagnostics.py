"""Time-series diagnostics implemented with numpy/scipy only (statsmodels is not required).

* pairwise_autocorr  : correlation between PM2.5(t) and PM2.5(t-k) over observed pairs
* acf / pacf         : on a contiguous daily segment
* ljung_box          : portmanteau test for autocorrelation (chi-square)
* adf                : Augmented Dickey-Fuller (constant), MacKinnon (1994) approximate p-values
* contiguous_runs    : longest block of consecutive observed days per station
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from . import config as C


def pairwise_autocorr(df: pd.DataFrame, col: str = C.TARGET, lags=(1, 2, 3, 7), method="pearson") -> pd.DataFrame:
    """Pooled and per-station-median correlation of col(t) with col(t-k); only genuine calendar pairs."""
    rows = []
    for k in lags:
        a = df[[C.STATION, C.DATE, col]].copy()
        b = a.copy(); b[C.DATE] = b[C.DATE] + pd.Timedelta(days=k)
        m = a.merge(b, on=[C.STATION, C.DATE], suffixes=("", "_lag"))
        pooled = m[col].corr(m[f"{col}_lag"], method=method) if len(m) > 2 else np.nan
        per = m.groupby(C.STATION).apply(
            lambda g: g[col].corr(g[f"{col}_lag"], method=method) if len(g) >= 20 else np.nan,
            include_groups=False)
        rows.append({"lag_days": k, "n_pairs": len(m), "pooled_corr": pooled,
                     "median_station_corr": per.median(), "n_stations_ge20_pairs": int(per.notna().sum())})
    return pd.DataFrame(rows)


def contiguous_runs(df: pd.DataFrame, min_len: int = 30) -> dict:
    """Longest run of consecutive daily observations per station (returns {station: (start, values)})."""
    out = {}
    for sid, g in df.groupby(C.STATION):
        g = g.sort_values(C.DATE)
        d = g[C.DATE].to_numpy()
        brk = np.r_[0, np.flatnonzero(np.diff(d).astype("timedelta64[D]").astype(int) != 1) + 1, len(d)]
        lens = np.diff(brk)
        j = lens.argmax()
        if lens[j] >= min_len:
            seg = g.iloc[brk[j]:brk[j + 1]]
            out[sid] = (seg[C.DATE].iloc[0], seg[C.TARGET].to_numpy())
    return out


def acf(x, nlags=14):
    x = np.asarray(x, float); x = x - x.mean(); n = len(x)
    den = (x ** 2).sum()
    return np.array([1.0] + [(x[k:] * x[:-k]).sum() / den for k in range(1, nlags + 1)])


def pacf(x, nlags=14):
    """Durbin-Levinson recursion."""
    r = acf(x, nlags)
    p = np.zeros(nlags + 1); p[0] = 1.0
    phi = np.zeros((nlags + 1, nlags + 1))
    phi[1, 1] = p[1] = r[1]
    for k in range(2, nlags + 1):
        num = r[k] - (phi[k - 1, 1:k] * r[1:k][::-1]).sum()
        den = 1 - (phi[k - 1, 1:k] * r[1:k]).sum()
        phi[k, k] = num / den
        phi[k, 1:k] = phi[k - 1, 1:k] - phi[k, k] * phi[k - 1, 1:k][::-1]
        p[k] = phi[k, k]
    return p


def ljung_box(x, lags=10):
    x = np.asarray(x, float); n = len(x)
    r = acf(x, lags)[1:]
    q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1)))
    return q, float(stats.chi2.sf(q, lags))


def _mackinnon_p_c(tau):
    """MacKinnon (1994) approximate p-value, regression 'c', one variable (same polynomials as statsmodels)."""
    if tau > 2.74: return 1.0
    if tau < -18.83: return 0.0
    small, large = [2.1659, 1.4412, 0.038269], [1.7339, 0.93202, -0.12745, -0.010368]
    c = small if tau <= -1.61 else large
    return float(stats.norm.cdf(np.polyval(c[::-1], tau)))


def adf(x, maxlag=None):
    """ADF test with constant; lag order by AIC. Returns (tau, p_value, used_lag)."""
    x = np.asarray(x, float); n = len(x)
    if maxlag is None:
        maxlag = int(np.ceil(12 * (n / 100.0) ** 0.25))
        maxlag = min(maxlag, n // 2 - 2)
    dx = np.diff(x)
    best = None
    for p in range(0, maxlag + 1):
        y = dx[p:]
        cols = [x[p:-1], np.ones(len(y))] + [dx[p - j - 1: len(dx) - j - 1] for j in range(p)]
        Z = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        res = y - Z @ beta
        k = Z.shape[1]
        aic = len(y) * np.log((res ** 2).sum() / len(y)) + 2 * k
        if best is None or aic < best[0]:
            cov = (res ** 2).sum() / (len(y) - k) * np.linalg.inv(Z.T @ Z)
            best = (aic, beta[0] / np.sqrt(cov[0, 0]), p)
    tau, p = best[1], best[2]
    return float(tau), _mackinnon_p_c(tau), int(p)
