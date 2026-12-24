"""Temporal-CV ablation for the primary strict day-ahead 21-feature model.

Each ablation removes one predeclared feature family from the full strict set.
No independent test rows are used. Hyperparameters come from the strict temporal
CV grid search in script 11.
"""
from __future__ import annotations
import json, sys, time, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import matplotlib.pyplot as plt
from src import config as C, preprocessing as P, features as F, evaluation as E, models as M, splits as S, stats as ST

OUT = C.RESULTS / "strict_day_ahead"
t0 = time.perf_counter()
OUT.mkdir(parents=True, exist_ok=True)

# These groups are mutually exclusive intersections with the 21 strict features.
GROUPS = {
    "PM25_history": ["pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag7", "pm25_roll3_mean",
                     "pm25_roll7_mean", "pm25_roll7_std", "pm25_roll7_max", "pm25_n_obs_7d",
                     "pm25_diff1", "days_since_last_obs"],
    "AOD_history": ["aod_lag1", "aod_lag2", "aod_lag3", "aod_roll3_mean", "aod_roll7_max", "days_since_high_aod"],
    "NO2_history": ["no2_lag1"],
    "Calendar": ["doy_sin", "doy_cos", "is_weekend"],
}

df = P.load_raw()
X = F.build_features(df)
strict_cols = E.feature_columns("full34", drop=C.SAME_DAY_COVARIATES)
assert len(strict_cols) == 21
selected = json.load(open(OUT / "selected_config.json"))
best = selected["best"]
covered = [feature for group in GROUPS.values() for feature in group]
assert len(covered) == len(set(covered)), "Ablation groups must not overlap"
assert set(covered) == set(strict_cols), "Ablation groups must partition all 21 strict features"

rows = []
for name, removed in [("Full_strict21", []), *GROUPS.items()]:
    cols = [c for c in strict_cols if c not in set(removed)]
    if not cols:
        raise ValueError(f"Ablation {name} removed every feature")
    cv, _ = E.run_cv(df, X, "temporal", lambda Xtr: M.make_gb_pipeline(best), cols,
                     label=f"GB_strict_ablation_{name}")
    cv["ablation"] = name
    cv["removed_features"] = ",".join(removed)
    cv["n_removed"] = len(removed)
    rows.append(cv)
    print(f"Ablation {name}: {len(cols)} features; mean RMSE={cv.rmse.mean():.4f}", flush=True)

out = pd.concat(rows, ignore_index=True)
out.to_csv(OUT / "ablation.csv", index=False)
summary = (out.groupby("ablation", as_index=False)
           .agg(n_features=("n_features", "first"), rmse_mean=("rmse", "mean"),
                rmse_sd=("rmse", "std"), mae_mean=("mae", "mean"), r2_mean=("r2", "mean")))
full_rmse = float(summary.loc[summary.ablation == "Full_strict21", "rmse_mean"].iloc[0])
summary["delta_rmse_vs_full"] = summary.rmse_mean - full_rmse
summary.to_csv(OUT / "ablation_summary.csv", index=False)
# Paired fold-level comparisons of each ablation against the full strict model.
full = out[out.ablation == "Full_strict21"].sort_values("fold")
comparison_rows = []
for name in GROUPS:
    reduced = out[out.ablation == name].sort_values("fold")
    comparison_rows.extend(ST.paired_comparison("Full_strict21", name,
        full.rmse.to_numpy(), reduced.rmse.to_numpy()))
comparisons = pd.DataFrame(comparison_rows)
if not comparisons.empty:
    comparisons["p_holm"] = ST.holm(comparisons.p_wilcoxon.to_numpy())
comparisons.to_csv(OUT / "ablation_comparisons.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 5))
plot_data = summary.sort_values("rmse_mean", ascending=True)
ax.barh(plot_data.ablation, plot_data.rmse_mean, xerr=plot_data.rmse_sd, capsize=3)
ax.set_xlabel("Temporal CV RMSE (µg/m³)"); ax.set_title("Strict day-ahead feature-family ablation")
fig.tight_layout(); fig.savefig(C.FIGURES / "22_strict_feature_ablation.png", dpi=180); plt.close(fig)
# Append strict ablation rows to the strict consolidated results table.
ab_results = out.copy(); ab_results["stage"] = "ablation"
results_path = OUT / "results.csv"
existing = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
if "stage" in existing.columns: existing = existing[existing.stage != "ablation"]
pd.concat([existing, ab_results], ignore_index=True, sort=False).to_csv(results_path, index=False)
wall = time.perf_counter() - t0
meta = {"step": "strict_feature_family_ablation", "wall_seconds": wall, "seed": C.SEED,
        "n_ablation_variants": len(GROUPS) + 1, "temporal_folds": len(S.load_folds("temporal"))}
json.dump(meta, open(OUT / "ablation_metadata.json", "w"), indent=2)
exp_path = OUT / "experiments.csv"
exp = pd.read_csv(exp_path) if exp_path.exists() else pd.DataFrame()
if "step" in exp.columns: exp = exp[exp.step != "strict_feature_family_ablation"]
exp = pd.concat([exp, pd.DataFrame([{**meta, "run_date": pd.Timestamp.now().date().isoformat(), **E.environment_info()}])], ignore_index=True, sort=False)
exp.to_csv(exp_path, index=False)
print("STRICT ABLATION COMPLETE", OUT, flush=True)
print(summary.to_string(index=False), flush=True)
