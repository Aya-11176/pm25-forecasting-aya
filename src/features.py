"""Leakage-safe feature engineering.

Golden rule: every feature of row (station s, day t) may use only information
from days <= t for *same-day covariates* (satellite/reanalysis values observed on
day t) and from days <= t-1 for anything derived from PM2.5 (the target).

Lags are *calendar* lags: PM2.5(t-1) exists only if the station really has a row
for day t-1. We never bridge multi-day gaps and never forward/back-fill.
Rolling statistics look at the calendar window [t-7, t-1] and use the days that
were observed inside it.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import config as C

DAYS_CAP = 90  # fixed cap for 'days since ...' features


def _station_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values(C.DATE)
    idx = pd.date_range(g[C.DATE].min(), g[C.DATE].max(), freq="D")   # regular daily calendar
    cal = g.set_index(C.DATE)[[C.TARGET, "AOD", "NO2", "temperature_celsius", "pressure_mb"]].reindex(idx)
    pm, aod, no2 = cal[C.TARGET], cal["AOD"], cal["NO2"]
    f = pd.DataFrame(index=idx)
    # --- PM2.5 history: strictly past (shift >= 1) --------------------------------
    for k in (1, 2, 3, 7):
        f[f"pm25_lag{k}"] = pm.shift(k)
    past = pm.shift(1)
    f["pm25_roll3_mean"] = past.rolling(3, min_periods=1).mean()
    f["pm25_roll7_mean"] = past.rolling(7, min_periods=1).mean()
    f["pm25_roll7_std"] = past.rolling(7, min_periods=2).std()
    f["pm25_roll7_max"] = past.rolling(7, min_periods=1).max()
    f["pm25_n_obs_7d"] = past.rolling(7, min_periods=0).count()
    f["pm25_diff1"] = pm.shift(1) - pm.shift(2)
    # --- satellite / meteorology history (past-only) -------------------------------
    for k in (1, 2, 3):
        f[f"aod_lag{k}"] = aod.shift(k)
    f["aod_diff1"] = aod - aod.shift(1)                  # day-to-day change ending today
    f["aod_roll3_mean"] = aod.shift(1).rolling(3, min_periods=1).mean()
    f["aod_roll7_max"] = aod.shift(1).rolling(7, min_periods=1).max()
    f["no2_lag1"] = no2.shift(1)
    f["no2_diff1"] = no2 - no2.shift(1)
    f["temp_diff1"] = cal["temperature_celsius"] - cal["temperature_celsius"].shift(1)
    f["pressure_diff1"] = cal["pressure_mb"] - cal["pressure_mb"].shift(1)
    # --- time since events, computed on observed rows only (past-only) ---------------
    obs_dates = pd.Series(g[C.DATE].to_numpy())
    prev_obs = obs_dates.shift(1)
    dsl = (obs_dates - prev_obs).dt.days.clip(upper=DAYS_CAP)        # NaN for the first row
    high = g["AOD"].to_numpy() > C.HIGH_AOD_THRESHOLD
    last_high = pd.to_datetime(pd.Series(np.where(high, obs_dates, pd.NaT))).ffill().shift(1)  # strictly before today
    dsh = (obs_dates - last_high).dt.days.clip(upper=DAYS_CAP)
    extra = pd.DataFrame({C.DATE: g[C.DATE].to_numpy(), "days_since_last_obs": dsl.to_numpy(),
                          "days_since_high_aod": dsh.to_numpy()})
    out = f.reindex(g[C.DATE].to_numpy()).reset_index(names=C.DATE)
    out = out.merge(extra, on=C.DATE, how="left")
    out["row_id"] = g["row_id"].to_numpy()
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a frame indexed like `df` (row_id order) holding all 34 candidate features."""
    parts = [_station_features(g) for _, g in df.groupby(C.STATION, sort=False)]
    hist = pd.concat(parts).drop(columns=C.DATE).set_index("row_id").sort_index()
    X = df.set_index("row_id")[C.RAW_PREDICTORS].copy()
    X["wind_speed"] = np.hypot(X["wind_u"], X["wind_v"])
    doy = df.set_index("row_id")[C.DATE].dt.dayofyear
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    X["is_weekend"] = (df.set_index("row_id")[C.DATE].dt.dayofweek >= 5).astype(int)
    X = X.join(hist)
    X = X[FEATURE_ORDER]
    return X


FEATURE_ORDER = (
    ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "wind_speed", "AOD", "NO2", "CO", "O3",
     "doy_sin", "doy_cos", "is_weekend",
     "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag7", "pm25_roll3_mean", "pm25_roll7_mean",
     "pm25_roll7_std", "pm25_roll7_max", "pm25_n_obs_7d", "pm25_diff1", "days_since_last_obs",
     "aod_lag1", "aod_lag2", "aod_lag3", "aod_diff1", "aod_roll3_mean", "aod_roll7_max",
     "days_since_high_aod", "no2_lag1", "no2_diff1", "temp_diff1", "pressure_diff1"])

# one-line justification of every engineered feature (rendered in notebook 03 and docs)
FEATURE_JUSTIFICATION = {
    "wind_speed": "Magnitude of the wind vector: strong wind disperses particles; u/v alone hide this.",
    "doy_sin": "Seasonality encoded cyclically (Dec 31 is next to Jan 1).",
    "doy_cos": "Second phase of the cyclical day-of-year encoding.",
    "is_weekend": "Traffic/industry weekly cycle.",
    "pm25_lag1": "PM2.5 yesterday (autocorrelation ~0.6): persistence of air masses.",
    "pm25_lag2": "PM2.5 two days ago.", "pm25_lag3": "PM2.5 three days ago.",
    "pm25_lag7": "PM2.5 same weekday last week.",
    "pm25_roll3_mean": "Mean of the observed days in [t-3,t-1]: smoother than a single lag.",
    "pm25_roll7_mean": "Weekly background level from days [t-7,t-1].",
    "pm25_roll7_std": "Recent variability (needs >=2 observed days).",
    "pm25_roll7_max": "Recent peak, a rolling extreme.",
    "pm25_n_obs_7d": "How many of the last 7 days were observed (reliability of the rolling stats).",
    "pm25_diff1": "Trend: PM2.5(t-1) - PM2.5(t-2).",
    "days_since_last_obs": "Gap to the previous observation of this station (capped at 90).",
    "aod_lag1": "Aerosol optical depth yesterday.", "aod_lag2": "AOD two days ago.",
    "aod_lag3": "AOD three days ago.",
    "aod_diff1": "Change AOD(t)-AOD(t-1): arriving/leaving aerosol plume.",
    "aod_roll3_mean": "Recent aerosol background [t-3,t-1].",
    "aod_roll7_max": "Highest AOD in [t-7,t-1]: recent dust/smoke episode.",
    "days_since_high_aod": f"Days since AOD last exceeded {C.HIGH_AOD_THRESHOLD} (fixed constant, capped at 90).",
    "no2_lag1": "Tropospheric NO2 yesterday (traffic/combustion precursor).",
    "no2_diff1": "Day-to-day change of NO2.",
    "temp_diff1": "Warming/cooling since yesterday (synoptic change).",
    "pressure_diff1": "Pressure tendency (stagnation vs. ventilation).",
}
