"""Section 8: controlled ablation on the tuned Gradient Boosting model (same folds, same seed, same hyper-parameters).

Axes: (A) feature families, (B) preprocessing choices, (C) validation scheme.  Writes parts/ablation_folds.csv.
"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy import stats
from src import config as C, preprocessing as P, features as F, models as M, evaluation as E, splits as S

PARTS = C.RESULTS / "parts"; PARTS.mkdir(parents=True, exist_ok=True)
best = json.load(open(C.RESULTS / "selected_config.json"))["best"]
df = P.load_raw(); X = F.build_features(df)
rows = []; t_all = time.perf_counter()


import re
CACHE = PARTS / "ablation_cache"; CACHE.mkdir(exist_ok=True)


def run(axis, scheme, variant, columns, factory=None, **kw):
    t0 = time.perf_counter()
    f = CACHE / (re.sub(r"[^A-Za-z0-9]+", "_", f"{axis}_{scheme}_{variant}") + ".csv")
    if f.exists():
        rows.append(pd.read_csv(f)); return
    res, _ = E.run_cv(df, X, scheme, factory or (lambda Xtr: M.make_gb_pipeline(best)), columns, label=variant, **kw)
    res["axis"] = axis; res["model"] = "GB_tuned_rank1"; rows.append(res); res.to_csv(f, index=False)
    print(f"[{axis}] {scheme:9s} {variant:28s} RMSE {res.rmse.mean():.3f}  ({time.perf_counter()-t0:.0f}s)", flush=True)

full = E.feature_columns("full34"); hist_free = E.feature_columns("no_history23")
# (A1) feature families, temporal CV (primary scheme) ----------------------------------------------------------------------
run("feature_family", "temporal", "full", full)
for fam in ["AOD", "NO2_CO_O3", "Meteorology", "Calendar", "Lag_and_rolling", "PM25_history"]:
    run("feature_family", "temporal", f"minus_{fam}", E.feature_columns("full34", drop=C.FAMILIES[fam]))
run("feature_family", "temporal", "minus_same_day_covariates (strict day-ahead)", E.feature_columns("full34", drop=C.SAME_DAY_COVARIATES))
# (A2) feature families, spatial CV (history-free base: no PM2.5 history exists at an unseen location) ------------------------
run("feature_family_spatial", "spatial", "full (no PM2.5 history)", hist_free)
for fam in ["AOD", "NO2_CO_O3", "Meteorology", "Calendar"]:
    run("feature_family_spatial", "spatial", f"minus_{fam}", E.feature_columns("no_history23", drop=C.FAMILIES[fam]))
nh_lag = [c for c in C.FAMILIES["Lag_and_rolling"] if c not in C.FAMILIES["PM25_history"]]
run("feature_family_spatial", "spatial", "minus_Lag_and_rolling (covariate lags only)", E.feature_columns("no_history23", drop=nh_lag))

# (B) preprocessing choices, temporal CV ----------------------------------------------------------------------------------------
run("preprocessing", "temporal", "median_imputation+indicators (default)", full)
run("preprocessing", "temporal", "median_imputation_without_indicators", full, factory=lambda Xtr: M.make_gb_pipeline(best, indicators=False))
run("preprocessing", "temporal", "log1p_target", full, factory=lambda Xtr: M.make_gb_pipeline(best, log_target=True))
run("preprocessing", "temporal", "train_fold_zscore_outlier_trim", full, trim_outliers=True)
# KNN imputation is allowed only if the NO2/CO/O3 correlation structure is stable across the training folds
cors = []
for tr, _ in S.load_folds("temporal"):
    cors.append(df.iloc[tr][C.SENTINEL5P].corr(method="spearman").to_numpy()[np.triu_indices(3, 1)])
cors = np.array(cors); max_dev = float(np.max(np.abs(cors[:, None, :] - cors[None, :, :])))
stable = max_dev <= 0.10
json.dump({"max_abs_diff_of_pairwise_spearman_between_training_folds": max_dev, "threshold": 0.10, "stable": bool(stable),
           "pairwise_spearman_per_fold(NO2-CO,NO2-O3,CO-O3)": cors.tolist()}, open(PARTS / "knn_stability.json", "w"), indent=1)
if stable:
    run("preprocessing", "temporal", "knn_imputation_NO2_CO_O3", full, factory=lambda Xtr: M.make_gb_pipeline(best, imputer="knn", columns=list(Xtr.columns)))
else:
    print("KNN imputation skipped: correlation structure not stable (max dev %.3f)" % max_dev)

pd.concat(rows, ignore_index=True).to_csv(PARTS / "ablation_folds.csv", index=False)
print("ablation done in %.0f s" % (time.perf_counter() - t_all))
