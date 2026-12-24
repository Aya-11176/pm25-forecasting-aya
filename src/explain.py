"""Explainability: permutation importance on validation folds, ranking stability, local sensitivity."""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import config as C, models as M, stats as ST


def permutation_importance(model, Xva, yva, n_repeats=5, seed=C.SEED):
    """Increase of RMSE when one RAW feature column is shuffled in the validation rows (model + imputer stay fixed)."""
    rng = np.random.default_rng(seed)
    base = M.rmse(yva, model.predict(Xva)); rows = []
    for c in Xva.columns:
        inc = []
        for _ in range(n_repeats):
            Xp = Xva.copy(); Xp[c] = rng.permutation(Xp[c].to_numpy())
            inc.append(M.rmse(yva, model.predict(Xp)) - base)
        rows.append({"feature": c, "importance_mean": float(np.mean(inc)), "importance_std": float(np.std(inc, ddof=1)), "baseline_rmse": base})
    out = pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def impurity_importance(model, columns):
    gb = model.named_steps["gb"]; imp = model.named_steps["imputer"]
    names = imp.get_feature_names_out(columns)
    s = pd.Series(gb.feature_importances_, index=names)
    raw = {c: s[c] + sum(v for k, v in s.items() if k == f"missingindicator_{c}") for c in columns}
    return pd.Series(raw)


def ranking_stability(imp_long: pd.DataFrame, group_cols, label_col):
    """Pairwise Spearman rho + Jaccard top-3/top-5 between all groups (rows of imp_long: feature, importance_mean, group cols)."""
    keys = imp_long[group_cols].drop_duplicates().itertuples(index=False, name=None)
    keys = list(keys); mats = {}
    for k in keys:
        m = np.ones(len(imp_long), bool)
        for c, v in zip(group_cols, k): m &= imp_long[c].to_numpy() == v
        mats[k] = imp_long[m].set_index("feature")["importance_mean"]
    rows = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            rows.append({"comparison": label_col, "left": "|".join(map(str, a)), "right": "|".join(map(str, b)),
                         "n_common_features": len(mats[a].index.intersection(mats[b].index)),
                         "spearman_rho": ST.spearman_rank(mats[a], mats[b]),
                         "jaccard_top3": ST.jaccard_topk(mats[a], mats[b], 3), "jaccard_top5": ST.jaccard_topk(mats[a], mats[b], 5),
                         "top5_overlap_share": ST.overlap_topk(mats[a], mats[b], 5)})
    out = pd.DataFrame(rows)
    out["rho_gt_0.8"] = out["spearman_rho"] > .8; out["top5_overlap_gt_60pct"] = out["top5_overlap_share"] > .6
    return out


def median_substitution_sensitivity(model, x_row: pd.Series, medians: pd.Series, columns):
    """Local sensitivity (NOT SHAP, NOT causal): change of the prediction when one feature is replaced by its training median."""
    x = pd.DataFrame([x_row[columns]], columns=columns); base = float(model.predict(x)[0]); out = {}
    for c in columns:
        x2 = x.copy(); x2[c] = medians[c]; out[c] = base - float(model.predict(x2)[0])
    return base, pd.Series(out)
