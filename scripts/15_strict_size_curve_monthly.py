"""Training-size sensitivity and monthly held-out-test errors for strict day-ahead GB."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src import config as C, preprocessing as P, features as F, evaluation as E, models as M, splits as S

OUT = C.RESULTS / "strict_day_ahead"
t0 = time.perf_counter()
df = P.load_raw(); X = F.build_features(df); y = df[C.TARGET]
cols = E.feature_columns("full34", drop=C.SAME_DAY_COVARIATES)
selected = json.load(open(OUT / "selected_config.json")); best = selected["best"]

# Same protocol as the supplementary learning curve: most recent fractions of
# the training segment in temporal fold 4, evaluated on that fold's fixed future block.
tr_all, va = S.load_folds("temporal")[4]
rows = []
for fraction in C.TRAIN_FRACTIONS:
    n = max(1, int(round(fraction * len(tr_all))))
    tr = tr_all[-n:]
    model = M.make_gb_pipeline(best)
    pred, fit_s, _ = M.fit_predict(model, X.iloc[tr][cols], y.iloc[tr], X.iloc[va][cols])
    rows.append({"model": "GB_strict_day_ahead", "feature_set": "strict21", "fraction": fraction,
                 "n_train": n, "train_start": str(df.iloc[tr][C.DATE].min().date()),
                 **M.metrics(y.iloc[va], pred), "fit_time_s": fit_s})
    print(f"strict size curve {fraction:.0%}: {n} rows", flush=True)
sc = pd.DataFrame(rows)
sc["rmse_improvement_vs_previous_pct"] = 100 * (sc.rmse.shift(1) - sc.rmse) / sc.rmse.shift(1)
sc.to_csv(OUT / "training_size_curve.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(sc.fraction * 100, sc.rmse, marker="o")
ax.set_xlabel("Training data used (%)"); ax.set_ylabel("Temporal validation RMSE (µg/m³)")
ax.set_title("Strict day-ahead training-size curve"); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(C.FIGURES / "23_strict_training_size_curve.png", dpi=180); plt.close(fig)

# Monthly error profile from the already-fitted strict model's one-time test predictions.
tp = pd.read_csv(OUT / "test_predictions.csv.gz")
tp["month"] = pd.to_datetime(tp.date).dt.to_period("M").astype(str)
monthly_rows = []
for month, g in tp.groupby("month", sort=True):
    monthly_rows.append({"month": month, "n": len(g), "rmse": M.rmse(g.y, g.pred),
                         "mae": float(np.mean(np.abs(g.pred-g.y))),
                         "bias": float(np.mean(g.pred-g.y)), "mean_observed": float(g.y.mean()),
                         "rmse_persistence": M.rmse(g.y, g.persistence_pred)})
monthly = pd.DataFrame(monthly_rows)
monthly.to_csv(OUT / "test_monthly.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(monthly.month, monthly.rmse, marker="o", label="Gradient Boosting")
ax.plot(monthly.month, monthly.rmse_persistence, marker="o", label="Persistence")
ax.set_xlabel("Test month"); ax.set_ylabel("Monthly RMSE (µg/m³)")
ax.set_title("Strict day-ahead monthly test error"); ax.tick_params(axis="x", rotation=60)
ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
fig.savefig(C.FIGURES / "24_strict_monthly_rmse.png", dpi=180); plt.close(fig)
# Keep the strict model's size-curve rows in its consolidated results table.
sc_results = sc.copy(); sc_results["stage"] = "size_curve"
results_path = OUT / "results.csv"
existing = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
if "stage" in existing.columns: existing = existing[existing.stage != "size_curve"]
pd.concat([existing, sc_results], ignore_index=True, sort=False).to_csv(results_path, index=False)
wall = time.perf_counter() - t0
meta = {"step": "strict_training_size_curve_and_monthly_test_errors", "wall_seconds": wall,
        "seed": C.SEED, "size_fractions": C.TRAIN_FRACTIONS, "n_months": len(monthly)}
json.dump(meta, open(OUT / "size_curve_monthly_metadata.json", "w"), indent=2)
exp_path = OUT / "experiments.csv"
exp = pd.read_csv(exp_path) if exp_path.exists() else pd.DataFrame()
if "step" in exp.columns: exp = exp[exp.step != "strict_training_size_curve_and_monthly_test_errors"]
exp = pd.concat([exp, pd.DataFrame([{**meta, "run_date": pd.Timestamp.now().date().isoformat(), **E.environment_info()}])], ignore_index=True, sort=False)
exp.to_csv(exp_path, index=False)
# Refresh the concise strict results summary without duplicating sections on reruns.
summary_path = OUT / "RESULTS_SUMMARY.md"
base_summary = summary_path.read_text().split("\n## Strict feature-family ablation")[0] if summary_path.exists() else "# Strict one-day-ahead results\n"
ab = pd.read_csv(OUT / "ablation_summary.csv")
full_rmse = float(ab.loc[ab.ablation == "Full_strict21", "rmse_mean"].iloc[0])
without_pm = float(ab.loc[ab.ablation == "PM25_history", "rmse_mean"].iloc[0])
base_summary += f"""

## Strict feature-family ablation

- Five variants were evaluated on the same five temporal folds. Full strict21 mean RMSE: {full_rmse:.3f} µg/m³.
- Removing PM2.5 history increased mean RMSE to {without_pm:.3f} µg/m³; the exact five-fold p-value is 0.0625 and Holm-adjusted p-value is 0.25, so this is descriptive rather than statistically significant after correction.
- AOD-history, NO2-history and calendar removals changed mean RMSE only slightly; see `ablation_summary.csv` and `ablation_comparisons.csv`.

## Training-size curve and monthly errors

- Training-size fractions: 10%, 25%, 50%, 75%, and 100%; validation RMSE ranges from {sc.rmse.iloc[0]:.3f} to {sc.rmse.iloc[-1]:.3f} µg/m³.
- Monthly held-out test errors are reported for {len(monthly)} months in `test_monthly.csv`; they are descriptive and were not used for tuning.
"""
summary_path.write_text(base_summary)
print("STRICT SIZE CURVE AND MONTHLY TEST ERRORS COMPLETE", flush=True)
print(monthly.round(3).to_string(index=False), flush=True)
