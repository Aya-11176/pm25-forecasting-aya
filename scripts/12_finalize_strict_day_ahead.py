"""Create robustness, ranking-stability and paired-comparison tables for script 11."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src import config as C, stats as ST, explain as EX, preprocessing as P, features as F, evaluation as E, models as M

OUT = C.RESULTS / "strict_day_ahead"
PARTS = OUT / "parts"
SPACE = {"n_estimators": [100, 200, 500], "learning_rate": [0.01, 0.05, 0.1, 0.2], "max_depth": [3, 5, 7]}

# Hyperparameter-neighbour robustness (only neighbours inside the predeclared grid).
summ = pd.read_csv(OUT / "grid_search_summary.csv")
keys = ["n_estimators", "learning_rate", "max_depth"]
lookup = summ.set_index(keys)
selected = json.load(open(OUT / "selected_config.json"))
robust_rows = []
for rank, cfg in enumerate(selected["top3"], 1):
    base = float(lookup.loc[(cfg["n_estimators"], cfg["learning_rate"], cfg["max_depth"]), "rmse_mean"])
    deltas = []
    for key, vals in SPACE.items():
        pos = vals.index(cfg[key])
        for new_pos in (pos - 1, pos + 1):
            if 0 <= new_pos < len(vals):
                nb = dict(cfg); nb[key] = vals[new_pos]
                tup = tuple(nb[k] for k in keys)
                if tup in lookup.index:
                    score = float(lookup.loc[tup, "rmse_mean"])
                    delta = 100 * (score - base) / base
                    deltas.append(delta)
                    robust_rows.append({"rank": rank, "base_config": json.dumps(cfg, sort_keys=True),
                                        "changed_parameter": key, "neighbor_value": nb[key],
                                        "neighbor_rmse_mean": score, "base_rmse_mean": base,
                                        "delta_rmse_pct": delta})
    verdict = "stable (all tested neighbours <= +5% RMSE)" if deltas and max(deltas) <= 5 else "sensitive / incomplete neighbourhood"
    for r in robust_rows:
        if r["rank"] == rank:
            r["verdict"] = verdict
pd.DataFrame(robust_rows).to_csv(OUT / "hyperparameter_robustness.csv", index=False)

# Ranking stability across the five temporal folds.
imp = pd.read_csv(OUT / "feature_importance.csv")
stab = EX.ranking_stability(imp, ["fold"], "strict_day_ahead_temporal_folds")
stab.to_csv(OUT / "ranking_stability.csv", index=False)

# Paired GB-vs-persistence comparison on temporal folds and held-out stations.
cv = pd.read_csv(OUT / "cv_results.csv")
pers = pd.read_csv(OUT / "persistence_cv_results.csv")
gb_t = cv[cv.scheme == "temporal"].sort_values("fold")
p_t = pers[pers.scheme == "temporal"].sort_values("fold")
# Rebuild station-level test errors from the saved predictions.
tp = pd.read_csv(OUT / "test_predictions.csv.gz")
station = tp.groupby("station").apply(lambda g: pd.Series({
    "gb_rmse": M.rmse(g.y, g.pred),
    "persistence_rmse": M.rmse(g.y, g.persistence_pred),
}), include_groups=False).dropna()
comp = ST.paired_comparison("GB_strict_day_ahead", "Persistence", gb_t.rmse.to_numpy(), p_t.rmse.to_numpy(),
                            station_a=station.gb_rmse.to_numpy(), station_b=station.persistence_rmse.to_numpy())
pd.DataFrame(comp).to_csv(OUT / "comparisons.csv", index=False)

# Consolidated mean feature importance.
imp.groupby("feature", as_index=False).agg(importance_mean=("importance_mean", "mean"),
    importance_sd_across_folds=("importance_mean", "std")).sort_values("importance_mean", ascending=False).to_csv(
        OUT / "feature_importance_summary.csv", index=False)

# Concise results summary for the technical README.
te = pd.read_csv(OUT / "test_results.csv")
gb = te[te.model == "GB_strict_day_ahead"].iloc[0]
base = te[te.model == "Persistence"].iloc[0]
cv_mean = float(gb_t.rmse.mean()); cv_sd = float(gb_t.rmse.std())
summary = f"""# Strict one-day-ahead results (G7 / Gradient Boosting)

- Primary input set: {len(selected['features'])} features available no later than t-1; no same-day covariates.
- Hyperparameter search: {len(summ)} configurations, selected {selected['best']}.
- Temporal CV RMSE: {cv_mean:.3f} ± {cv_sd:.3f} µg/m³ (5 teacher-provided folds).
- Held-out test RMSE: {gb.rmse:.3f} µg/m³; MAE {gb.mae:.3f}; R² {gb.r2:.3f}.
- Station-cluster bootstrap 95% RMSE CI: {gb.rmse_ci95_low_station_bootstrap:.3f}–{gb.rmse_ci95_high_station_bootstrap:.3f} µg/m³.
- Persistence baseline test RMSE: {base.rmse:.3f} µg/m³; MAE {base.mae:.3f}; R² {base.r2:.3f}.
- The full 34-feature experiment in the parent results folder is retained as a separate same-day-covariate sensitivity analysis, not the operational day-ahead result.

Interpret the test set once only. The independent test period is 2025-01-01 through 2026-04-06, with {int(gb.n_test):,} rows across {int(gb.n_test_stations)} stations.
"""
(OUT / "RESULTS_SUMMARY.md").write_text(summary)
print(summary)
