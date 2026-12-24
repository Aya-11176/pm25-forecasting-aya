"""Section 7 + 6.4.1 + 6.7: summaries with CIs, optimism gaps, paired tests with Holm-Bonferroni,
ablation tables and explanation-stability results. Reads the parts/ written by scripts 04-06."""
import sys, json, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src import config as C, preprocessing as P, models as M, stats as ST, explain as EX

PARTS = C.RESULTS / "parts"
df = P.load_raw()
cv = pd.read_csv(PARTS / "cv_results.csv"); ab = pd.read_csv(PARTS / "ablation_folds.csv"); imp = pd.read_csv(PARTS / "importance_folds.csv")
oof = pd.read_csv(C.RESULTS / "oof_predictions.csv.gz")
oof["station"] = df.loc[oof.row_id, C.STATION].to_numpy()
PRIMARY = {"temporal": "full34", "standard": "full34", "spatial": "no_history23"}

# ---------------------------------------------------------------------------------------------- 1) summary with CIs
rows = []
for (model, scheme, fs), g in cv.groupby(["model", "scheme", "feature_set"]):
    o = oof[(oof.model == model) & (oof.scheme == scheme) & (oof.feature_set == fs)]
    est, lo, hi = ST.cluster_boot_rmse(o.y, o.pred, o.station)
    for met in ["rmse", "mae", "r2", "mape_pct"]:
        m, s = ST.mean_sd(g[met]); l, h = ST.boot_ci_mean(g[met])
        rows.append({"model": model, "scheme": scheme, "feature_set": fs, "metric": met, "mean": m, "sd": s, "cv_pct": 100 * s / abs(m) if m else np.nan,
                     "fold_boot_ci95_low": l, "fold_boot_ci95_high": h,
                     "pooled_cluster_boot_ci95_low": lo if met == "rmse" else np.nan, "pooled_cluster_boot_ci95_high": hi if met == "rmse" else np.nan,
                     "fit_time_s_mean": g.fit_time_s.mean(), "predict_time_s_mean": g.predict_time_s.mean(), "n_folds": len(g)})
summary = pd.DataFrame(rows); summary.to_csv(PARTS / "summary_cv.csv", index=False)

# ---------------------------------------------------------------------------------------------- 2) optimism gaps
gaps = []
def rm(model, scheme, fs): return cv[(cv.model == model) & (cv.scheme == scheme) & (cv.feature_set == fs)].sort_values("fold").rmse.to_numpy()
rng = np.random.default_rng(C.SEED)
def gap_row(name, a, b, note):
    d = a.mean() - b.mean()
    boots = rng.choice(a, (C.N_BOOT, len(a))).mean(1) - rng.choice(b, (C.N_BOOT, len(b))).mean(1)
    gaps.append({"gap": name, "rmse_a_mean": a.mean(), "rmse_b_mean": b.mean(), "gap_value": d, "gap_pct_of_b": 100 * d / b.mean(),
                 "ci95_low": np.quantile(boots, .025), "ci95_high": np.quantile(boots, .975), "note": note})
for fs, tag in [("full34", "same features: all 34"), ("no_history23", "same features: 23 history-free")]:
    gap_row(f"random - temporal [{tag}]", rm("GB_tuned_rank1", "standard", fs), rm("GB_tuned_rank1", "temporal", fs), "protocol gap 1")
    gap_row(f"random - spatial [{tag}]", rm("GB_tuned_rank1", "standard", fs), rm("GB_tuned_rank1", "spatial", fs), "protocol gap 2")
gap_row("random[34] - spatial[23 history-free] (mixed feature sets)", rm("GB_tuned_rank1", "standard", "full34"), rm("GB_tuned_rank1", "spatial", "no_history23"), "as the protocol literally reads; feature sets differ")
bl = cv[(cv.scheme == "spatial_blocked")].sort_values("fold").rmse.to_numpy()
gap_row("spatial-cluster - spatial(GroupKFold) [23 history-free]", bl, rm("GB_tuned_rank1", "spatial", "no_history23"), "extension: blocked folds are harder than id-GroupKFold -> id-GroupKFold is optimistic")
pd.DataFrame(gaps).to_csv(PARTS / "optimism_gaps.csv", index=False)

# ---------------------------------------------------------------------------------------------- 3) paired comparisons
def st_rmse(model, scheme, fs):
    o = oof[(oof.model == model) & (oof.scheme == scheme) & (oof.feature_set == fs)]
    return ST.station_rmse(o, df)
comp = []
for scheme, fs in PRIMARY.items():
    A = "GB_tuned_rank1"; fa = rm(A, scheme, fs); sa = st_rmse(A, scheme, fs)
    for B in ["GB_starting_config", "GB_tuned_rank2", "GB_tuned_rank3", "Persistence", "StationClimatology", "ElasticNet", "ExtraTrees"]:
        sub = cv[(cv.model == B) & (cv.scheme == scheme) & (cv.feature_set == fs)]
        if sub.empty: continue
        fb = sub.sort_values("fold").rmse.to_numpy(); sb = st_rmse(B, scheme, fs); j = sa.index.intersection(sb.index)
        for r in ST.paired_comparison(A, B, fa, fb, sa[j].to_numpy(), sb[j].to_numpy()):
            r.update({"family": f"model_comparison|{scheme}", "scheme": scheme, "feature_set": fs}); comp.append(r)
# ablation variants vs full (fold-level, temporal and spatial)
for axis, ref in [("feature_family", "full"), ("feature_family_spatial", "full (no PM2.5 history)"), ("preprocessing", "median_imputation+indicators (default)")]:
    sub = ab[ab.axis == axis]; base = sub[sub.variant == ref].sort_values("fold").rmse.to_numpy()
    for v in [v for v in sub.variant.unique() if v != ref]:
        fv = sub[sub.variant == v].sort_values("fold").rmse.to_numpy()
        r = ST.paired_comparison(v, ref, fv, base)[0]; r.update({"family": f"ablation|{axis}", "scheme": sub.scheme.iloc[0], "feature_set": ""}); comp.append(r)
comp = pd.DataFrame(comp)
comp["p_wilcoxon_holm"] = np.nan
for (fam, lvl), idx in comp.groupby(["family", "level"]).groups.items():
    comp.loc[idx, "p_wilcoxon_holm"] = ST.holm(comp.loc[idx, "p_wilcoxon"])
comp["significant_after_holm_p<0.05"] = comp.p_wilcoxon_holm < .05
comp["practical_note"] = np.where(comp.level.str.startswith("fold"), "n=5 folds: exact Wilcoxon cannot go below p=0.0625; read effect size and CI, not the p-value", "n=stations: much higher power; stations are not independent (spatial correlation)")
comp.to_csv(PARTS / "comparisons_raw.csv", index=False)

# ---------------------------------------------------------------------------------------------- 4) ablation tables
out = []
for axis, ref in [("feature_family", "full"), ("feature_family_spatial", "full (no PM2.5 history)"), ("preprocessing", "median_imputation+indicators (default)")]:
    sub = ab[ab.axis == axis]; base = sub[sub.variant == ref].set_index("fold").rmse
    for v, g in sub.groupby("variant", sort=False):
        g = g.set_index("fold"); d = (g.rmse - base).to_numpy(); lo, hi = ST.boot_ci_mean(d); m, s = ST.mean_sd(g.rmse)
        for k, rr in g.iterrows():
            out.append({"row_type": "fold", "axis": axis, "model": "GB_tuned_rank1", "variant": v, "scheme": rr.scheme, "fold": k, "rmse": rr.rmse, "mae": rr.mae, "r2": rr.r2, "delta_rmse_vs_reference": rr.rmse - base[k]})
        verdict = ("reference" if v == ref else "useful (removal hurts)" if lo > 0 else "harmful component / helpful to remove" if hi < 0 else "inconclusive / redundant (CI covers 0)")
        out.append({"row_type": "summary", "axis": axis, "model": "GB_tuned_rank1", "variant": v, "scheme": g.scheme.iloc[0], "fold": "mean", "rmse": m, "rmse_sd": s, "mae": g.mae.mean(), "r2": g.r2.mean(),
                    "delta_rmse_vs_reference": d.mean(), "delta_ci95_low": lo, "delta_ci95_high": hi, "delta_pct": 100 * d.mean() / base.mean(), "verdict": verdict})
sch = cv[(cv.model == "GB_tuned_rank1") & cv.scheme.isin(["temporal", "spatial", "standard", "spatial_blocked"])]
for (scheme, fs), g in sch.groupby(["scheme", "feature_set"]):
    for rr in g.itertuples(): out.append({"row_type": "fold", "axis": "validation_scheme", "model": "GB_tuned_rank1", "variant": f"{scheme}|{fs}", "scheme": scheme, "fold": rr.fold, "rmse": rr.rmse, "mae": rr.mae, "r2": rr.r2})
    out.append({"row_type": "summary", "axis": "validation_scheme", "model": "GB_tuned_rank1", "variant": f"{scheme}|{fs}", "scheme": scheme, "fold": "mean", "rmse": g.rmse.mean(), "rmse_sd": g.rmse.std(), "mae": g.mae.mean(), "r2": g.r2.mean()})
pd.DataFrame(out).to_csv(PARTS / "ablation_all.csv", index=False)

# ---------------------------------------------------------------------------------------------- 5) explanation stability
imp["group_key"] = imp.scheme + "|" + imp.feature_set + "|" + imp.model
stab = []
def block(sel, groupcols, label):
    s = EX.ranking_stability(sel, groupcols, label); return s
# (a) across folds, within each run
for (model, scheme, fs), g in imp.groupby(["model", "scheme", "feature_set"]):
    s = EX.ranking_stability(g, ["fold"], "across_folds"); s["context"] = f"{model}|{scheme}|{fs}"; stab.append(s)
# (b) across validation schemes (mean importance over folds per scheme)
m = imp[imp.model == "GB_tuned_rank1"].groupby(["scheme", "feature_set", "feature"], as_index=False).importance_mean.mean()
s = EX.ranking_stability(m, ["scheme", "feature_set"], "across_schemes"); s["context"] = "GB_tuned_rank1 (mean over folds)"; stab.append(s)
# (c) across models of the same group = top-3 hyper-parameter configurations, temporal CV
m = imp[(imp.scheme == "temporal") & (imp.feature_set == "full34")].groupby(["model", "feature"], as_index=False).importance_mean.mean()
s = EX.ranking_stability(m, ["model"], "across_models_same_group"); s["context"] = "temporal, full34 (mean over folds)"; stab.append(s)
stab = pd.concat(stab, ignore_index=True); stab.to_csv(PARTS / "ranking_stability_raw.csv", index=False)
print(summary[summary.metric == "rmse"][["model", "scheme", "feature_set", "mean", "sd", "pooled_cluster_boot_ci95_low", "pooled_cluster_boot_ci95_high"]].round(3).to_string())
print(pd.DataFrame(gaps).round(3).to_string())
print(comp[["family", "model_a", "model_b", "level", "mean_diff_a_minus_b", "p_wilcoxon", "p_wilcoxon_holm", "effect_size_rank_biserial"]].round(4).to_string())
print(stab.groupby(["comparison"])[["spearman_rho", "jaccard_top3", "jaccard_top5", "top5_overlap_share"]].mean().round(3))
