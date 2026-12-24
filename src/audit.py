"""Data-audit computations (protocol steps 1-4). Every function returns tidy DataFrames
so that the same code feeds scripts, notebooks and the standardized CSV files."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from . import config as C, preprocessing as P, ts_diagnostics as T

NUMERIC = [C.TARGET] + C.RAW_PREDICTORS
UNITS = {"target": "ug/m3 (PM2.5, daily surface)", "AOD": "dimensionless (aerosol optical depth)",
         "NO2": "mol/m2 (tropospheric column, Sentinel-5P)", "CO": "mol/m2 (total column, Sentinel-5P)",
         "O3": "mol/m2 (total column, Sentinel-5P)", "temperature_celsius": "degC",
         "pressure_mb": "mb (= hPa)", "wind_u": "m/s (east-west)", "wind_v": "m/s (north-south)"}


def tidy(section, item, metric, value, note=""):
    return {"section": section, "item": item, "metric": metric, "value": value, "note": note}


# ----------------------------------------------------------------------------- overview
def overview(df):
    dev, te = P.development(df), P.test_period(df)
    cal_days = (df[C.DATE].max() - df[C.DATE].min()).days + 1
    r = [tidy("overview", "dataset", "rows", len(df)), tidy("overview", "dataset", "columns", df.shape[1]),
         tidy("overview", "dataset", "stations_by_id", df[C.STATION].nunique()),
         tidy("overview", "dataset", "station_names", df["sensor_name"].nunique(),
              "4 names carry two ids ~100 m apart (re-installed/co-located sensors)"),
         tidy("overview", "dataset", "date_min", df[C.DATE].min().date()),
         tidy("overview", "dataset", "date_max", df[C.DATE].max().date()),
         tidy("overview", "dataset", "calendar_days", cal_days),
         tidy("overview", "dataset", "density_rows_per_station_day",
              len(df) / (df[C.STATION].nunique() * cal_days), "share of the full station x day grid that is observed"),
         tidy("overview", "development", "rows", len(dev)), tidy("overview", "development", "stations", dev[C.STATION].nunique()),
         tidy("overview", "development", "date_min", dev[C.DATE].min().date()),
         tidy("overview", "development", "date_max", dev[C.DATE].max().date()),
         tidy("overview", "test", "rows", len(te)), tidy("overview", "test", "stations", te[C.STATION].nunique()),
         tidy("overview", "test", "date_min", te[C.DATE].min().date()), tidy("overview", "test", "date_max", te[C.DATE].max().date()),
         tidy("overview", "test", "stations_not_in_development", len(set(te[C.STATION]) - set(dev[C.STATION])))]
    lat, lon = df["latitude"], df["longitude"]
    r += [tidy("spatial_coverage", "bounding_box", "lat_min", lat.min()), tidy("spatial_coverage", "bounding_box", "lat_max", lat.max()),
          tidy("spatial_coverage", "bounding_box", "lon_min", lon.min()), tidy("spatial_coverage", "bounding_box", "lon_max", lon.max()),
          tidy("spatial_coverage", "coordinates", "stations_with_more_than_one_coordinate",
               int((df.groupby(C.STATION)[C.COORDS].nunique() > 1).any(axis=1).sum()), "0 = every id has exactly one position"),
          tidy("spatial_coverage", "coordinates", "lat_lon_out_of_valid_range", int(((lat.abs() > 90) | (lon.abs() > 180)).sum()))]
    return pd.DataFrame(r)


def cleaning_counts(df):
    c = P.sentinel_and_duplicate_counts(df)
    notes = {"target_le_0": "protocol: remove PM2.5 <= 0", "target_ge_500": "protocol: remove PM2.5 >= 500 (invalid sentinel)"}
    return pd.DataFrame([tidy("cleaning_counts", k, "count", v, notes.get(k, "")) for k, v in c.items()]
                        + [tidy("cleaning_counts", "rows_removed_by_this_audit", "count", 0,
                                "shared dataset was already cleaned by the course team; every rule re-checked, nothing left to remove")])


# ----------------------------------------------------------------------------- descriptives
def descriptives(df):
    rows = []
    for c in NUMERIC:
        s = df[c]
        d = {"count": s.count(), "missing": s.isna().sum(), "missing_pct": 100 * s.isna().mean(), "mean": s.mean(), "std": s.std(),
             "min": s.min(), "q25": s.quantile(.25), "median": s.median(), "q75": s.quantile(.75), "max": s.max(),
             "skewness": s.skew(), "kurtosis_excess": s.kurt()}
        rows += [tidy("descriptives", c, k, v, UNITS.get(c, "")) for k, v in d.items()]
    return pd.DataFrame(rows)


def target_distribution(df):
    r = []
    for name, d in [("all", df), ("development", P.development(df)), ("test", P.test_period(df))]:
        t = d[C.TARGET]
        r += [tidy("target_distribution", name, "mean", t.mean()), tidy("target_distribution", name, "median", t.median()),
              tidy("target_distribution", name, "skewness", t.skew()), tidy("target_distribution", name, "kurtosis_excess", t.kurt()),
              tidy("target_distribution", name, "share_gt_25", 100 * (t > 25).mean(), "% of days above 25 ug/m3"),
              tidy("target_distribution", name, "share_gt_50", 100 * (t > 50).mean(), "% of days above 50 ug/m3"),
              tidy("target_distribution", name, "p95", t.quantile(.95)), tidy("target_distribution", name, "p99", t.quantile(.99))]
    return pd.DataFrame(r)


# ----------------------------------------------------------------------------- missingness
def missingness(df):
    r = [tidy("missingness", c, "missing_pct", 100 * df[c].isna().mean()) for c in NUMERIC]
    s5 = df[C.SENTINEL5P]
    r += [tidy("missingness", "NO2_CO_O3", "all_three_missing_pct", 100 * s5.isna().all(axis=1).mean()),
          tidy("missingness", "NO2_CO_O3", "any_missing_pct", 100 * s5.isna().any(axis=1).mean()),
          tidy("missingness", "NO2_vs_CO", "identical_missing_pattern_pct", 100 * (s5["NO2"].isna() == s5["CO"].isna()).mean())]
    by_m = s5.isna().groupby(df[C.DATE].dt.to_period("M").astype(str)).mean() * 100
    for m, row in by_m.iterrows():
        for c in C.SENTINEL5P: r.append(tidy("missingness_by_month", c, str(m), row[c]))
    by_y = s5.isna().groupby(df[C.DATE].dt.year).mean() * 100
    for y, row in by_y.iterrows():
        for c in C.SENTINEL5P: r.append(tidy("missingness_by_year", c, str(y), row[c]))
    by_s = s5.isna().groupby(df[C.STATION]).mean() * 100
    for sid, row in by_s.iterrows():
        for c in C.SENTINEL5P: r.append(tidy("missingness_by_station", c, str(sid), row[c]))
    return pd.DataFrame(r)


# ----------------------------------------------------------------------------- outliers
def outlier_flags(df, fit_on=None, contamination=0.01):
    """Flags learned on `fit_on` (default: development rows) and applied unchanged to every row."""
    fit_on = P.development(df) if fit_on is None else fit_on
    t, tf = df[C.TARGET], fit_on[C.TARGET]
    q1, q3 = tf.quantile([.25, .75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    z = (t - tf.mean()) / tf.std()
    lt, ltf = np.log1p(t), np.log1p(tf)
    zlog = (lt - ltf.mean()) / ltf.std()
    cols = [C.TARGET] + C.RAW_PREDICTORS
    med = fit_on[cols].median()
    Xf, X = fit_on[cols].fillna(med), df[cols].fillna(med)
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=C.SEED).fit(Xf)
    out = pd.DataFrame({"iqr_high": t > hi, "z_gt3": z.abs() > 3, "zlog_gt3": zlog.abs() > 3,
                        "iforest": iso.predict(X) == -1}, index=df.index)
    out.attrs["iqr_fence"] = (lo, hi)
    return out


def outlier_summary(df, flags):
    n = len(df); r = []
    lo, hi = flags.attrs["iqr_fence"]
    r += [tidy("outliers", "iqr_fence", "low", lo), tidy("outliers", "iqr_fence", "high", hi)]
    for c in flags:
        r += [tidy("outliers", c, "n_flagged", int(flags[c].sum())), tidy("outliers", c, "pct_flagged", 100 * flags[c].mean())]
    names = list(flags)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = flags[names[i]], flags[names[j]]
            r.append(tidy("outliers_overlap", f"{names[i]}&{names[j]}", "n_both", int((a & b).sum()),
                          f"jaccard={(a & b).sum() / max((a | b).sum(), 1):.3f}"))
    return pd.DataFrame(r)


def episode_context(df, flags, flag_col="z_gt3"):
    """For each flagged target: do OTHER stations see the same-day pollution (regional episode)?"""
    d = df[[C.STATION, C.DATE, C.TARGET, "AOD", "sensor_name"]].copy()
    day = d.groupby(C.DATE)[C.TARGET].agg(list)
    rows = []
    for ix in df.index[flags[flag_col]]:
        row = d.loc[ix]
        others = [v for v in day[row[C.DATE]]]
        # remove this row's own value once
        others.remove(row[C.TARGET])
        others = np.asarray(others, float)
        rows.append({"row_id": ix, "station": row["sensor_name"], "date": row[C.DATE].date(), "pm25": row[C.TARGET],
                     "AOD": row["AOD"], "n_other_stations_that_day": len(others),
                     "others_median": np.median(others) if len(others) else np.nan,
                     "n_others_gt25": int((others > 25).sum()),
                     "regional_episode": bool((others > 25).sum() >= 2) if len(others) else False,
                     "aod_supports_event": bool(row["AOD"] > C.HIGH_AOD_THRESHOLD)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stations
def station_summary(df):
    st = P.station_table(df).merge(P.nearest_station_km(P.station_table(df)), on=C.STATION)
    return st


# ----------------------------------------------------------------------------- temporal
def temporal_quality(df):
    st = P.station_table(df)
    r = [tidy("timestamp_quality", "dataset", "duplicate_station_date", int(df.duplicated([C.STATION, C.DATE]).sum())),
         tidy("timestamp_quality", "dataset", "unparsable_dates", int(df[C.DATE].isna().sum())),
         tidy("timestamp_quality", "dataset", "sampling_resolution", "daily (no time-of-day in the file)"),
         tidy("timestamp_quality", "dataset", "rows_sorted_by_date", bool(df[C.DATE].is_monotonic_increasing))]
    for c in ["n_obs", "span_days", "coverage", "max_gap_days", "median_gap_days"]:
        for q, nm in [(0, "min"), (.5, "median"), (1, "max")]:
            r.append(tidy("per_station_regularity", c, nm, st[c].quantile(q)))
    gaps = df.sort_values([C.STATION, C.DATE]).groupby(C.STATION)[C.DATE].diff().dt.days.dropna()
    r += [tidy("per_station_regularity", "gap_between_consecutive_obs", "share_exactly_1_day_pct", 100 * (gaps == 1).mean()),
          tidy("per_station_regularity", "gap_between_consecutive_obs", "share_gt_7_days_pct", 100 * (gaps > 7).mean()),
          tidy("per_station_regularity", "stations_with_irregular_sampling", "count", int((st["median_gap_days"] > 1).sum()),
                "median gap > 1 day = observations are not a complete daily series")]
    u = np.sort(df[C.DATE].unique()); g = np.diff(u).astype("timedelta64[D]").astype(int)
    for i in np.flatnonzero(g > 30):
        r.append(tidy("global_date_holes", f"{str(u[i])[:10]} -> {str(u[i+1])[:10]}", "days_without_any_station", int(g[i]) - 1,
                      "no station reports on these days"))
    for y, n in df.groupby(df[C.DATE].dt.year).size().items(): r.append(tidy("rows_per_year", str(y), "rows", int(n)))
    for m, n in df.groupby(df[C.DATE].dt.month).size().items(): r.append(tidy("rows_per_month", f"{m:02d}", "rows", int(n)))
    for w, n in df.groupby(df[C.DATE].dt.dayofweek).size().items(): r.append(tidy("rows_per_weekday", str(w), "rows", int(n)))
    return pd.DataFrame(r)


def target_drift(df):
    r = []
    for key, name in [(df[C.DATE].dt.year, "year"), (df[C.DATE].dt.month, "month")]:
        for k, g in df.groupby(key)[C.TARGET]:
            q1, q3 = g.quantile([.25, .75])
            r += [tidy(f"target_drift_{name}", str(k), "n", len(g)), tidy(f"target_drift_{name}", str(k), "median", g.median()),
                  tidy(f"target_drift_{name}", str(k), "iqr", q3 - q1), tidy(f"target_drift_{name}", str(k), "share_gt25_pct", 100 * (g > 25).mean()),
                  tidy(f"target_drift_{name}", str(k), "share_gt50_pct", 100 * (g > 50).mean())]
    return pd.DataFrame(r)


def autocorrelation_tables(df, lags=(1, 2, 3, 7)):
    r = []
    for col in [C.TARGET, "AOD", "NO2", "temperature_celsius"]:
        t = T.pairwise_autocorr(df, col, lags)
        for _, row in t.iterrows():
            r += [tidy("pairwise_autocorrelation", col, f"pooled_lag{int(row.lag_days)}", row.pooled_corr, f"n_pairs={int(row.n_pairs)}"),
                  tidy("pairwise_autocorrelation", col, f"median_station_lag{int(row.lag_days)}", row.median_station_corr,
                       f"stations_with_>=20_pairs={int(row.n_stations_ge20_pairs)}")]
    return pd.DataFrame(r)


def segment_tests(df, min_len=30, nlags=10):
    """ACF/PACF/Ljung-Box/ADF on the longest contiguous daily run of each eligible station."""
    runs = T.contiguous_runs(df, min_len)
    rows, acfs, pacfs = [], [], []
    names = df.drop_duplicates(C.STATION).set_index(C.STATION)["sensor_name"]
    for sid, (start, x) in runs.items():
        lags = nlags                      # n >= 30 days, so nlags = 10 stays <= n/3
        lb_q, lb_p = T.ljung_box(x, lags)
        tau, p_adf, used = T.adf(x)
        a, pa = T.acf(x, lags), T.pacf(x, lags)
        acfs.append(a); pacfs.append(pa)
        rows.append({"station_id": sid, "station": names[sid], "start": start.date(), "n_days": len(x), "acf_lag1": a[1],
                     "acf_lag2": a[2], "pacf_lag1": pa[1], "pacf_lag2": pa[2], "ljung_box_q": lb_q, "ljung_box_p": lb_p,
                     "adf_tau": tau, "adf_p": p_adf, "adf_lags": used})
    res = pd.DataFrame(rows)
    return res, acfs, pacfs


def leadlag_table(df, variables=("AOD", "NO2", "CO", "O3", "wind_speed", "temperature_celsius", "pressure_mb"), leads=range(-3, 4)):
    """Spearman corr between PM2.5(t) and X(t+j), j<0 means X lags (earlier). Exact calendar offsets, same station."""
    d = df.copy(); d["wind_speed"] = np.hypot(d.wind_u, d.wind_v)
    base = d[[C.STATION, C.DATE, C.TARGET]]
    rows = []
    for v in variables:
        x = d[[C.STATION, C.DATE, v]]
        for j in leads:
            xs = x.copy(); xs[C.DATE] = xs[C.DATE] - pd.Timedelta(days=j)     # X(t+j) aligned to day t
            m = base.merge(xs, on=[C.STATION, C.DATE]).dropna()
            rows.append({"variable": v, "shift_days": j, "n_pairs": len(m),
                         "spearman": stats.spearmanr(m[C.TARGET], m[v])[0] if len(m) > 10 else np.nan})
    return pd.DataFrame(rows)


def correlation_pairs(X, thr=0.9):
    c = X.corr(method="spearman")
    pairs = [(a, b, c.loc[a, b]) for i, a in enumerate(c.columns) for b in c.columns[i + 1:] if abs(c.loc[a, b]) > thr]
    return c, pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman"])


def vif(X):
    """Variance inflation factors by regressing each column on the others (complete cases)."""
    Z = X.dropna(); Z = (Z - Z.mean()) / Z.std()
    out = {}
    for c in Z.columns:
        others = Z.drop(columns=c).to_numpy()
        beta, *_ = np.linalg.lstsq(others, Z[c].to_numpy(), rcond=None)
        res = Z[c].to_numpy() - others @ beta
        r2 = 1 - (res ** 2).sum() / (Z[c] ** 2).sum()
        out[c] = 1 / (1 - r2)
    return pd.Series(out, name="VIF")
