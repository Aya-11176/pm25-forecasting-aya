"""Step 9b: rank the 36 configurations, keep the top 3, test their robustness (one step above/below
each key parameter), and write hyperparameters.csv + selected_config.json."""
import sys, json, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src import config as C, stats as ST

raw = pd.read_csv(C.RESULTS / "grid_search_raw.csv")
keys = ["n_estimators", "learning_rate", "max_depth"]
g = raw.groupby(keys)
summ = g.agg(rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"), mae_mean=("mae", "mean"), r2_mean=("r2", "mean"),
             fit_time_s_500_run=("fit_time_s_500_run", "mean")).reset_index()
fold_rmse = raw.pivot_table(index=keys, columns="fold", values="rmse")
summ["rmse_cv_pct"] = 100 * summ.rmse_sd / summ.rmse_mean
summ["rmse_min_fold"], summ["rmse_max_fold"] = fold_rmse.min(1).to_numpy(), fold_rmse.max(1).to_numpy()
summ = summ.sort_values("rmse_mean").reset_index(drop=True); summ["rank"] = np.arange(1, len(summ) + 1)
summ.to_csv(C.RESULTS / "grid_search_summary.csv", index=False)

# robustness: one grid step above and below for every key parameter of the top-3 configurations
space = C.SEARCH_SPACE
def neighbours(cfg):
    out = []
    for k in keys:
        vals = space[k]; i = vals.index(cfg[k])
        for j in (i - 1, i + 1):
            if 0 <= j < len(vals): out.append({**cfg, k: vals[j], "_changed": k, "_dir": "below" if j < i else "above"})
    return out
look = summ.set_index(keys)
rows = []
for r in summ.head(3).itertuples():
    cfg = {k: getattr(r, k) for k in keys}
    base = r.rmse_mean
    rows.append({**cfg, "role": f"top{r.rank}", "changed_param": "", "direction": "", "rmse_mean": base, "rmse_sd": r.rmse_sd,
                 "rel_change_vs_parent_pct": 0.0, "parent_rank": r.rank})
    deltas = []
    for nb in neighbours(cfg):
        row = look.loc[(nb["n_estimators"], nb["learning_rate"], nb["max_depth"])]
        d = 100 * (row.rmse_mean - base) / base; deltas.append(d)
        rows.append({"n_estimators": nb["n_estimators"], "learning_rate": nb["learning_rate"], "max_depth": nb["max_depth"],
                     "role": "neighbour", "changed_param": nb["_changed"], "direction": nb["_dir"], "rmse_mean": row.rmse_mean,
                     "rmse_sd": row.rmse_sd, "rel_change_vs_parent_pct": d, "parent_rank": r.rank})
hp = pd.DataFrame(rows)
verd = {}
for rk in (1, 2, 3):
    d = hp[(hp.parent_rank == rk) & (hp.role == "neighbour")].rel_change_vs_parent_pct
    worst = d.max()
    verd[rk] = ("stable (worst neighbour <= +5% RMSE)" if worst <= 5 else "sensitive (a neighbouring setting is >5% worse)")
hp["robustness_verdict"] = hp.parent_rank.map(verd)
hp.insert(0, "group", C.GROUP_ID); hp.insert(1, "model", C.MODEL_NAME); hp["selection_scheme"] = "temporal CV, 5 folds, training folds only"
hp["search"] = "exhaustive grid (36 of max 50 evaluations)"; hp["seed"] = C.SEED
hp["selected_final"] = (hp.role == "top1")
hp.to_csv(C.RESULTS / "hyperparameters.csv", index=False)
best = summ.iloc[0]
cfgs = [{k: (int(getattr(r, k)) if k != "learning_rate" else float(getattr(r, k))) for k in keys} for r in summ.head(3).itertuples()]
json.dump({"best": cfgs[0], "top3": cfgs, "robustness": {str(k): v for k, v in verd.items()}}, open(C.RESULTS / "selected_config.json", "w"), indent=1)
print(summ.head(8).round(4).to_string()); print(hp.round(4).to_string())
