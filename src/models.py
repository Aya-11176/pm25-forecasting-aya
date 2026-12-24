"""Model construction, per-fold fitting and metrics.

All learned preprocessing (imputation medians, missing-value indicators, KNN
imputer, outlier thresholds) lives INSIDE the object that is fitted on the
training rows of a fold; validation/test rows only ever go through transform().
"""
from __future__ import annotations
import io, time
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from . import config as C

MAPE_MIN = 1.0   # MAPE is only computed where observed PM2.5 >= 1 ug/m3 (see docs/decisions.md)


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y >= MAPE_MIN
    return {"rmse": rmse(y, p), "mae": float(mean_absolute_error(y, p)), "r2": float(r2_score(y, p)),
            "mape_pct": float(100 * np.mean(np.abs((y[m] - p[m]) / y[m]))), "mape_share_rows_used": float(m.mean())}


def gb_params(cfg: dict | None = None) -> dict:
    cfg = dict(C.STARTING_CONFIG if cfg is None else cfg)
    return dict(n_estimators=int(cfg["n_estimators"]), learning_rate=float(cfg["learning_rate"]),
                max_depth=int(cfg["max_depth"]), random_state=C.SEED)


def make_imputer(kind: str = "median", indicators: bool = True, columns=None):
    """kind: 'median' (default, protocol) or 'knn' (only for NO2/CO/O3, ablation)."""
    if kind == "median":
        return SimpleImputer(strategy="median", add_indicator=indicators)
    if kind == "knn":
        # KNN imputation for the Sentinel-5P columns using meteorology/AOD/season as neighbours; median for the rest.
        guide = [c for c in ["NO2", "CO", "O3", "AOD", "temperature_celsius", "pressure_mb", "wind_speed", "doy_sin", "doy_cos"] if c in columns]
        rest = [c for c in columns if c not in guide]
        ct = ColumnTransformer([("knn", KNNImputer(n_neighbors=5, add_indicator=indicators), guide),
                                ("med", SimpleImputer(strategy="median", add_indicator=indicators), rest)])
        return ct
    raise ValueError(kind)


def make_gb_pipeline(cfg=None, imputer="median", indicators=True, log_target=False, columns=None):
    pipe = Pipeline([("imputer", make_imputer(imputer, indicators, columns)),
                     ("gb", GradientBoostingRegressor(**gb_params(cfg)))])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def make_reference(name: str):
    """Untuned reference models used only to give the tuned GB some context."""
    if name == "ElasticNet":
        return Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler()),
                         ("m", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000, random_state=C.SEED))])
    if name == "ExtraTrees":
        return Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                         ("m", ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=2, random_state=C.SEED))])
    raise ValueError(name)


class PersistenceModel:
    """Baseline: tomorrow = today. y(t) := PM2.5(t-1); fallbacks: 7-day mean, then training median."""
    def fit(self, X, y):
        self.median_ = float(np.median(y)); return self
    def predict(self, X):
        p = X["pm25_lag1"].copy(); p = p.fillna(X["pm25_roll7_mean"]).fillna(self.median_)
        return p.to_numpy()


class StationClimatology:
    """Baseline: median PM2.5 of the station in the training fold (global median for unseen stations)."""
    def __init__(self, station): self.station = station
    def fit(self, X, y):
        s = pd.Series(np.asarray(y), index=X.index)
        self.med_ = s.groupby(self.station.loc[X.index].to_numpy()).median(); self.global_ = float(s.median()); return self
    def predict(self, X):
        return self.station.loc[X.index].map(self.med_).fillna(self.global_).to_numpy()


def model_size_bytes(model) -> int:
    buf = io.BytesIO(); joblib.dump(model, buf); return buf.getbuffer().nbytes


def tree_counts(model):
    pipe = model.regressor_ if hasattr(model, "regressor_") else model
    if not hasattr(pipe, "named_steps"): return None, None
    gb = pipe.named_steps.get("gb")
    if gb is None: return None, None
    trees = gb.estimators_.ravel()
    return len(trees), int(sum(t.get_n_leaves() for t in trees))


def fit_predict(model, X_tr, y_tr, X_va, y_va=None):
    t0 = time.perf_counter(); model.fit(X_tr, y_tr); fit_s = time.perf_counter() - t0
    t0 = time.perf_counter(); pred = model.predict(X_va); pred_s = time.perf_counter() - t0
    return pred, fit_s, pred_s


def zscore_trim_mask(y_train, thr=3.0):
    """Outlier treatment for the ablation: thresholds learned on the TRAINING fold only."""
    y = np.asarray(y_train, float); return np.abs((y - y.mean()) / y.std()) <= thr
