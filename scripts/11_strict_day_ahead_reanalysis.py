"""Primary one-day-ahead Gradient Boosting analysis using only information available by t-1.

The earlier 34-feature experiment is retained as a clearly labelled same-day-covariate
sensitivity/nowcasting analysis. This script creates a separate, auditable primary
analysis in results/G7/strict_day_ahead/ without overwriting those historical outputs.
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src import config as C, preprocessing as P, features as F, evaluation as E, models as M, splits as S, stats as ST, explain as EX

STRICT_SPACE = {"n_estimators": [100, 200, 500], "learning_rate": [0.01, 0.05, 0.1, 0.2], "max_depth": [3, 5, 7]}
OUT = C.RESULTS / "strict_day_ahead"
OUT.mkdir(parents=True, exist_ok=True)
PARTS = OUT / "parts"
PARTS.mkdir(parents=True, exist_ok=True)

# Exclude every day-t measurement and day-t difference. Remaining features are
# calendar features and historical values computed from t-1 or earlier.
df = P.load_raw()
X = F.build_features(df)
strict_cols = E.feature_columns("full34", drop=C.SAME_DAY_COVARIATES)
spatial_cols = [c for c in strict_cols if c not in set(C.FAMILIES["PM25_history"])]
assert len(strict_cols) == 21, f"Expected 21 strict day-ahead features, got {len(strict_cols)}"
assert not (set(strict_cols) & set(C.SAME_DAY_COVARIATES)), "Same-day covariate leakage in strict feature set"
assert not (set(spatial_cols) & set(C.FAMILIES["PM25_history"])), "PM2.5 history must be excluded for unseen stations"

pd.DataFrame({"feature": strict_cols, "role": ["past-only/calendar"] * len(strict_cols)}).to_csv(OUT / "feature_manifest.csv", index=False)
(OUT / "README.md").write_text("""# Strict one-day-ahead analysis\n\nThis folder contains the primary forecasting analysis for predicting PM2.5 on day t using only information available no later than t-1. Day-t raw meteorological/satellite/pollutant covariates and differences ending on day t are excluded. The 21-feature temporal/random model and the 10-feature spatial model (without station PM2.5 history) are defined in `feature_manifest.csv` and the run script. The previous 34-feature experiment remains in the parent results folder as a separate same-day-covariate sensitivity/nowcasting analysis; it is not the primary one-day-ahead result.\n\nRun from repository root: `python scripts/11_strict_day_ahead_reanalysis.py` then `python scripts/12_finalize_strict_day_ahead.py`. Uses the teacher-provided folds and seed 42. The independent test set is only used after temporal-CV tuning.\n""")

# Hyperparameter selection: protocol-aligned exhaustive 36-configuration grid on teacher temporal folds.
t0 = time.perf_counter()
grid, grid_s = E.grid_search_temporal(df, X, strict_cols, n_jobs=1, space=STRICT_SPACE, cache_dir=PARTS / "grid_cache_36config")
grid.to_csv(OUT / "grid_search_raw.csv", index=False)
keys = ["n_estimators", "learning_rate", "max_depth"]
summ = (grid.groupby(keys).agg(rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"), r2_mean=("r2", "mean"), fit_time_s=("fit_time_s_500_run", "mean"))
        .reset_index().sort_values("rmse_mean").reset_index(drop=True))
summ["rank"] = np.arange(1, len(summ) + 1)
summ.to_csv(OUT / "grid_search_summary.csv", index=False)
summ.to_csv(OUT / "hyperparameters.csv", index=False)
top3 = []
for r in summ.head(3).itertuples():
    top3.append({"n_estimators": int(r.n_estimators), "learning_rate": float(r.learning_rate), "max_depth": int(r.max_depth)})
best = top3[0]
json.dump({"best": best, "top3": top3, "selection": "exhaustive 36-configuration grid on teacher temporal folds", "features": strict_cols, "seed": C.SEED}, open(OUT / "selected_config.json", "w"), indent=2)
print("STRICT GRID best", best, "RMSE", round(float(summ.iloc[0].rmse_mean), 4), "seconds", round(grid_s, 1), flush=True)

# Cross-validation: strict features for temporal/random; no PM2.5 history for unseen stations.
cv_rows, oof_rows, imp_rows = [], [], []
for scheme, cols, fs_name in [("temporal", strict_cols, "strict21"), ("standard", strict_cols, "strict21"), ("spatial", spatial_cols, "spatial10")]:
    res, oof = E.run_cv(df, X, scheme, lambda Xtr: M.make_gb_pipeline(best), cols, label="GB_strict_day_ahead")
    res["feature_set"] = fs_name
    oof["feature_set"] = fs_name
    cv_rows.append(res); oof_rows.append(oof)
    print("STRICT CV", scheme, fs_name, "RMSE", round(float(res.rmse.mean()), 4), flush=True)
    if scheme == "temporal":
        for k, (tr, va) in enumerate(S.load_folds("temporal")):
            model = M.make_gb_pipeline(best).fit(X.iloc[tr][cols], df[C.TARGET].iloc[tr])
            imp = EX.permutation_importance(model, X.iloc[va][cols], df[C.TARGET].iloc[va], n_repeats=5)
            imp["fold"] = k
            imp_rows.append(imp)
cv = pd.concat(cv_rows, ignore_index=True)
cv.to_csv(OUT / "cv_results.csv", index=False)
pd.concat(oof_rows, ignore_index=True).to_csv(OUT / "oof_predictions.csv.gz", index=False, compression="gzip")
if imp_rows:
    imp = pd.concat(imp_rows, ignore_index=True)
    imp.to_csv(OUT / "feature_importance.csv", index=False)

# Persistence baseline on temporal/random folds (valid only where target history is available).
base_rows = []
for scheme in ["temporal", "standard"]:
    r, _ = E.run_cv(df, X, scheme, lambda Xtr: M.PersistenceModel(), strict_cols, label="Persistence")
    r["feature_set"] = "strict21"
    base_rows.append(r)
pd.concat(base_rows, ignore_index=True).to_csv(OUT / "persistence_cv_results.csv", index=False)

# One final fit on all development rows, then evaluate the untouched future test period.
dev = df["set"].isin(C.DEV_SETS).to_numpy()
test = (df["set"] == C.TEST_SET).to_numpy()
Xd, yd = X.loc[dev, strict_cols], df.loc[dev, C.TARGET]
Xt, yt = X.loc[test, strict_cols], df.loc[test, C.TARGET]
model = M.make_gb_pipeline(best)
pred, fit_s, pred_s = M.fit_predict(model, Xd, yd, Xt)
metrics = M.metrics(yt, pred)
ci = ST.cluster_boot_rmse(yt, pred, df.loc[test, C.STATION])
test_result = {"model": "GB_strict_day_ahead", "feature_set": "strict21", "scheme": "final_test", "n_features": len(strict_cols),
               "n_train": len(yd), "n_test": len(yt), "n_test_stations": int(df.loc[test, C.STATION].nunique()),
               **metrics, "fit_time_s": fit_s, "predict_time_s": pred_s,
               "rmse_ci95_low_station_bootstrap": float(ci[1]), "rmse_ci95_high_station_bootstrap": float(ci[2]),
               "seed": C.SEED}
# Persistence is evaluated on the same rows as a simple operational benchmark.
base = M.PersistenceModel().fit(Xd, yd)
base_pred = base.predict(Xt)
base_result = {"model": "Persistence", "feature_set": "strict21", "scheme": "final_test", "n_features": 1,
               "n_train": len(yd), "n_test": len(yt), "n_test_stations": int(df.loc[test, C.STATION].nunique()), **M.metrics(yt, base_pred)}
pd.DataFrame([test_result, base_result]).to_csv(OUT / "test_results.csv", index=False)
cv_for_results = cv.copy(); cv_for_results["stage"] = "cv"
test_for_results = pd.DataFrame([test_result, base_result]); test_for_results["stage"] = "final_test"
cv_for_results.to_csv(OUT / "results.csv", index=False)
pd.concat([cv_for_results, test_for_results], ignore_index=True, sort=False).to_csv(OUT / "results.csv", index=False)
pd.DataFrame({"row_id": df.index[test], "date": df.loc[test, C.DATE].to_numpy(), "station": df.loc[test, C.STATION].to_numpy(),
              "y": yt.to_numpy(), "pred": pred, "persistence_pred": base_pred}).to_csv(OUT / "test_predictions.csv.gz", index=False, compression="gzip")
grid_training_seconds = float(grid.groupby(["fold", "learning_rate", "max_depth"]).fit_time_s_500_run.first().sum())
json.dump({"wall_seconds_total": time.perf_counter() - t0, "grid_seconds_cache_lookup": grid_s, "grid_training_seconds": grid_training_seconds, "sum_fold_fit_seconds": float(cv.fit_time_s.sum()),
           "selected_config": best, "grid_configurations": int(grid.groupby(keys).ngroups), "search_space": STRICT_SPACE, "n_strict_features": len(strict_cols), "n_spatial_features": len(spatial_cols),
           "strict_features": strict_cols, "spatial_features": spatial_cols, "test_rmse_ci95_station_bootstrap": [float(ci[1]), float(ci[2])]},
          open(OUT / "run_metadata.json", "w"), indent=2)
exp_path = OUT / "experiments.csv"
exp = pd.DataFrame([{"step": "strict_36_config_grid_and_reanalysis", "run_date": pd.Timestamp.now().date().isoformat(),
                     "wall_seconds": time.perf_counter() - t0, "grid_training_seconds": grid_training_seconds,
                     "grid_configurations": int(grid.groupby(keys).ngroups), "temporal_folds": len(S.load_folds("temporal")),
                     "seed": C.SEED, "selected_config": json.dumps(best), "selected_config_hash": E.config_hash(best),
                     **E.environment_info()}])
exp.to_csv(exp_path, index=False)
print("STRICT TEST", test_result, flush=True)
print("PERSISTENCE TEST", base_result, flush=True)
print("STRICT REANALYSIS COMPLETE", OUT, flush=True)
