"""Result figures for README/report (figures/15..21)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import config as C, plots as PL
P_ = C.RESULTS / "parts"
summ = pd.read_csv(C.RESULTS / "grid_search_summary.csv")
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True); vmin, vmax = summ.rmse_mean.min(), summ.rmse_mean.max()
for ax, n in zip(axes, [100, 200, 500]):
    p = summ[summ.n_estimators == n].pivot(index="max_depth", columns="learning_rate", values="rmse_mean")
    im = ax.imshow(p.to_numpy(), cmap="viridis_r", vmin=vmin, vmax=vmax); ax.grid(False)
    ax.set(xticks=range(4), xticklabels=p.columns, yticks=range(3), yticklabels=p.index, xlabel="learning_rate", title=f"{n} trees")
    for i in range(3):
        for j in range(4): ax.text(j, i, f"{p.iloc[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
axes[0].set_ylabel("max_depth"); fig.colorbar(im, ax=axes, label="mean temporal-CV RMSE"); PL.save(fig, "15_grid_search_heatmap.png")
cv = pd.read_csv(P_ / "cv_results.csv"); g = cv[(cv.model == "GB_tuned_rank1")]
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for (sc, fs), d in g[g.scheme.isin(["temporal", "spatial", "standard"])].groupby(["scheme", "feature_set"]):
    ax[0 if fs == "full34" else 1].plot(d.fold, d.rmse, "o-", label=sc, color=PL.SCHEME_COLOR[sc])
for a, t in zip(ax, ["34 features", "23 history-free features"]): a.set(title=f"Fold RMSE - {t}", xlabel="fold", ylabel="RMSE (ug/m3)"); a.legend()
PL.save(fig, "16_cv_fold_rmse.png")
sz = pd.read_csv(P_ / "size_curve.csv"); fig, ax = plt.subplots(figsize=(6.5, 3.8))
for m, d in sz.groupby("model"): ax.plot(d.n_train, d.rmse, "o-", label=m)
ax.set(xlabel="training rows", ylabel="RMSE", title="Training-size sensitivity"); ax.legend(); PL.save(fig, "17_size_curve.png")
mo = pd.read_csv(P_ / "test_monthly.csv"); fig, ax = plt.subplots(figsize=(10, 3.6)); x = np.arange(len(mo))
ax.bar(x - .2, mo.rmse, .4, label="GB", color=PL.PAL["blue"]); ax.bar(x + .2, mo.rmse_persistence, .4, label="Persistence", color="#c9d3df")
ax.set(xticks=x, xticklabels=mo.month, ylabel="RMSE", title="Monthly RMSE on the sealed test period"); ax.tick_params(axis="x", rotation=60); ax.legend(); PL.save(fig, "18_test_monthly_rmse.png")
fi = pd.read_csv(P_ / "importance_folds.csv"); t = fi[(fi.model == "GB_tuned_rank1") & (fi.scheme == "temporal")].groupby("feature").importance_mean.agg(["mean", "std"]).sort_values("mean").tail(15)
fig, ax = plt.subplots(figsize=(7, 5)); ax.barh(t.index, t["mean"], xerr=t["std"], color=PL.PAL["blue"]); ax.set(title="Permutation importance (temporal CV)", xlabel="RMSE increase"); PL.save(fig, "19_permutation_importance.png")
ab = pd.read_csv(P_ / "ablation_all.csv"); s = ab[(ab.row_type == "summary") & (ab.axis == "feature_family")].set_index("variant").drop(index="full")
fig, ax = plt.subplots(figsize=(8, 4)); y = np.arange(len(s))
ax.barh(y, s.delta_rmse_vs_reference, xerr=[s.delta_rmse_vs_reference - s.delta_ci95_low, s.delta_ci95_high - s.delta_rmse_vs_reference], color=PL.PAL["orange"])
ax.axvline(0, color="k", lw=.8); ax.set(yticks=y, yticklabels=s.index, xlabel="delta RMSE vs full (ug/m3), positive = removal hurts", title="Feature-family ablation (temporal CV)"); PL.save(fig, "20_ablation_feature_families.png")
tp = pd.read_csv(C.RESULTS / "test_predictions.csv.gz"); b = tp[(tp.model == "GB_tuned_rank1") & (tp.feature_set == "full34")]
fig, ax = plt.subplots(figsize=(5, 5)); ax.scatter(b.y, b.pred, s=4, alpha=.3, color=PL.PAL["blue"]); ax.plot([0, 80], [0, 80], "k--"); ax.set(xlim=(0, 80), ylim=(0, 80), xlabel="observed", ylabel="predicted", title="Test: observed vs predicted"); PL.save(fig, "21_test_obs_vs_pred.png")
print("figures:", len(list(C.FIGURES.glob("*.png"))))
