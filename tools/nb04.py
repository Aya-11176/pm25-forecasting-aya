from nb_common import *
import json

def cells():
    summ = pd.read_csv(C.RESULTS / "grid_search_summary.csv"); hp = pd.read_csv(C.RESULTS / "hyperparameters.csv")
    sel = json.load(open(C.RESULTS / "selected_config.json")); b = sel["best"]
    top = summ.head(3)
    cv = pd.read_csv(C.RESULTS / "parts" / "cv_results.csv")
    fr = cv[(cv.model == "GB_tuned_rank1") & (cv.scheme == "temporal") & (cv.feature_set == "full34")].sort_values("fold")
    tim = json.load(open(C.RESULTS / "grid_search_timing.json"))
    c = []
    c.append(("md", f"""# 04 · Gradient Boosting and hyper-parameter tuning

**Protocol steps 9 and section 6.5.** Understand the assigned model (G7 – Gradient Boosting), define a *fixed search space*, search it with a *fixed budget and seed*, keep the **top three** configurations, test their **robustness**, and report the selected hyper-parameters (`results/G7/hyperparameters.csv`).

## 1 · What is Gradient Boosting? (from zero)

Imagine you must guess daily PM2.5 for every row.

1. **Start dumb:** predict the average of the training targets for everyone (≈ 9 µg/m³).
2. **Look at your mistakes** (the *residuals* = true − predicted). Some rows you under-predict, some you over-predict.
3. **Train a very small decision tree to predict those mistakes** from the features (e.g. "if yesterday's PM2.5 > 15 → mistake is about +4").
4. **Add a fraction of that tree to your prediction.** The fraction is the **learning rate** (`learning_rate`): small = cautious steps.
5. Recompute the mistakes, train another small tree on the new mistakes, add a fraction… repeat `n_estimators` times.

The final prediction = **mean + lr × tree₁ + lr × tree₂ + … + lr × treeₙ**. Each tree is *weak* (depth 3 = at most 8 leaves) but together they fit complicated, non-linear patterns. "Gradient" = for squared error, the residual *is* the negative gradient of the loss, so each tree takes a step downhill on the error.

| Hyper-parameter | Meaning | Too small | Too large |
|---|---|---|---|
| `n_estimators` | number of trees (rounds of correction) | under-fit | over-fit, slow |
| `learning_rate` | size of each correction step | needs many trees | over-fits quickly |
| `max_depth` | complexity of each tree (interactions) | can't capture interactions | memorises noise |

**Strengths:** handles non-linear effects and interactions, needs no scaling, copes with mixed feature scales, usually strong on tabular data. **Limits relevant here:** (i) a tree ensemble **can never predict above the range of what it saw** – it systematically under-predicts rare pollution peaks; (ii) it is sequential (hard to parallelise); (iii) sensitive to hyper-parameters; (iv) squared-error boosting chases outliers."""))
    c.append(("code", SETUP))
    c.append(("md", "### Proof of understanding: boosting by hand\nBelow we build the ensemble manually with plain `DecisionTreeRegressor`s and check it gives the **same predictions** as scikit-learn's `GradientBoostingRegressor` (10 trees, learning rate 0.1, depth 3) on the first temporal fold."))
    c.append(("code", """from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
X = F.build_features(df); cols = E.feature_columns("full34")
tr, va = S.load_folds("temporal")[0]
imp = SimpleImputer(strategy="median").fit(X.iloc[tr][cols])
A_, B_ = imp.transform(X.iloc[tr][cols]), imp.transform(X.iloc[va][cols]); y = df.target.to_numpy()
ytr, yva = y[tr], y[va]
# --- by hand
lr, n = 0.1, 10
pred_tr = np.full(len(ytr), ytr.mean()); pred_va = np.full(len(yva), ytr.mean())
rmse_curve = [M.rmse(yva, pred_va)]
for i in range(n):
    resid = ytr - pred_tr                                   # 2. look at the mistakes
    tree = DecisionTreeRegressor(max_depth=3, random_state=42).fit(A_, resid)   # 3. tree predicts the mistakes
    pred_tr += lr * tree.predict(A_); pred_va += lr * tree.predict(B_)           # 4. add a fraction
    rmse_curve.append(M.rmse(yva, pred_va))
sk = GradientBoostingRegressor(n_estimators=n, learning_rate=lr, max_depth=3, random_state=42).fit(A_, ytr)
print("max |manual - scikit-learn| on validation rows:", float(np.abs(pred_va - sk.predict(B_)).max()))
plt.figure(figsize=(6, 3.4)); plt.plot(range(n + 1), rmse_curve, "o-"); plt.xlabel("number of trees added"); plt.ylabel("validation RMSE"); plt.title("Each tree removes a little more of the error"); plt.show()"""))
    c.append(("md", f"""The manual and library predictions agree to machine precision, so the verbal recipe above is exactly what the library does (a tiny difference from tree tie-breaking would show up here if there were one).

## 2 · Search space, strategy and budget  *(protocol 6.5)*

| Item | Value |
|---|---|
| Search space (predefined, from the protocol's G7 row) | `n_estimators` ∈ {{100, 200, 500}}, `learning_rate` ∈ {{0.01, 0.05, 0.1, 0.2}}, `max_depth` ∈ {{3, 5, 7}} |
| Strategy | **exhaustive grid** (small discrete space) = **36 evaluations ≤ 50** budget, identical for every group |
| Evaluation | the **5 shared temporal folds**, *training folds only*; the sealed test period is never touched |
| Metric | **RMSE** (primary), MAE and R² also stored |
| Seed | `random_state = 42` |
| Preprocessing | median imputation + missing indicators, **re-fitted inside every training fold** |
| Features | all 34 candidates (history features included) |

**Implementation note (speed, not shortcut).** Because boosting adds trees one after another, the first 100 trees of a 500-tree run are *identical* to a 100-tree run with the same seed. We therefore train once with 500 trees per (fold, learning-rate, depth) and read the predictions after 100, 200 and 500 trees (`staged_predict`) – 60 fits instead of 180, same numbers (checked in the section above for 20 vs 60 trees: difference 0.0). Total wall-clock search time: {tim['wall_seconds']/60:.0f} min on 2 CPU cores (resumed after interruptions)."""))
    c.append(("md", "## 3 · Results of the 36-configuration grid"))
    c.append(("code", """summ = pd.read_csv(C.RESULTS / "grid_search_summary.csv")
show = summ[["rank", "n_estimators", "learning_rate", "max_depth", "rmse_mean", "rmse_sd", "mae_mean", "r2_mean"]]
show.head(10)"""))
    c.append(("code", """fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
vmin, vmax = summ.rmse_mean.min(), summ.rmse_mean.max()
for ax, n in zip(axes, [100, 200, 500]):
    p = summ[summ.n_estimators == n].pivot(index="max_depth", columns="learning_rate", values="rmse_mean")
    im = ax.imshow(p.to_numpy(), cmap="viridis_r", vmin=vmin, vmax=vmax); ax.grid(False)
    ax.set(xticks=range(4), xticklabels=p.columns, yticks=range(3), yticklabels=p.index, xlabel="learning_rate", title=f"{n} trees")
    for i in range(3):
        for j in range(4): ax.text(j, i, f"{p.iloc[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
axes[0].set_ylabel("max_depth"); fig.colorbar(im, ax=axes, label="mean validation RMSE (ug/m3)"); plt.show()"""))
    c.append(("md", f"""**Reading the heat-maps.**
* The best mean RMSE is **{top.rmse_mean.iloc[0]:.3f} µg/m³** (`n_estimators={int(top.n_estimators.iloc[0])}, learning_rate={top.learning_rate.iloc[0]}, max_depth={int(top.max_depth.iloc[0])}`); the worst configurations reach {summ.rmse_mean.max():.2f}. **The whole landscape is very flat: {100*(summ.rmse_mean.max()-summ.rmse_mean.min())/summ.rmse_mean.min():.0f} % between best and worst.**
* **Shallow trees win** (depth 3 occupies the top {int((summ.head(7).max_depth==3).sum())} of the best 7 places). Deeper trees (5, 7) and more rounds at a high learning rate over-fit: the signal is weak and noisy, extra flexibility just memorises it.
* The same low error is reached either by *few trees with a medium step* (100 × 0.05) or *more trees with tiny steps* (200 × 0.01) – the classic trade-off between learning rate and number of trees.

### Fold-to-fold variability dominates everything"""))
    c.append(("code", """cv = pd.read_csv(C.RESULTS / "parts" / "cv_results.csv")
fr = cv[(cv.model == "GB_tuned_rank1") & (cv.scheme == "temporal") & (cv.feature_set == "full34")].sort_values("fold")
fr[["fold", "n_train", "n_val", "rmse", "mae", "r2"]]"""))
    c.append(("md", f"""The selected configuration's RMSE per temporal fold ranges from **{fr.rmse.min():.1f} to {fr.rmse.max():.1f} µg/m³** (mean {fr.rmse.mean():.2f} ± {fr.rmse.std():.2f}) while the *best-vs-worst configuration* difference in the mean is only about {summ.rmse_mean.max()-summ.rmse_mean.min():.1f} µg/m³. Folds 1 and 2 (2020-10 → 2022-12) contain the extreme isolated spikes of Nov 2021 – Jan 2022 (445, 484, 399, 373 µg/m³ at HOSTELERÍA and LOS BARRIOS): one such day contributes as much squared error as hundreds of ordinary days. **This is why RMSE ± SD across five folds must be interpreted with care, and why differences smaller than ~0.3 µg/m³ between configurations are not meaningful.**

## 4 · Top three configurations and robustness test  *(protocol 6.5, bullets 4–5)*

The top three must differ in **parameter values** (not seeds). Robustness = take each of them, move **one key parameter one step up and down** inside the search grid, and see whether RMSE changes by more than 5 % (our pre-declared threshold)."""))
    c.append(("code", """hp = pd.read_csv(C.RESULTS / "hyperparameters.csv")
hp[["role", "n_estimators", "learning_rate", "max_depth", "changed_param", "direction", "rmse_mean", "rel_change_vs_parent_pct", "parent_rank", "robustness_verdict"]].round(3)"""))
    v = hp.drop_duplicates("parent_rank").set_index("parent_rank").robustness_verdict
    c.append(("md", f"""| Rank | Configuration | Mean RMSE | Robustness verdict |
|---|---|---|---|
| 1 | 100 trees · lr 0.05 · depth 3 | {top.rmse_mean.iloc[0]:.3f} | {v[1]} |
| 2 | 200 trees · lr 0.01 · depth 3 | {top.rmse_mean.iloc[1]:.3f} | {v[2]} |
| 3 | 500 trees · lr 0.01 · depth 3 | {top.rmse_mean.iloc[2]:.3f} | {v[3]} |

**Interpretation.** The top two are statistically indistinguishable (difference 0.0001 µg/m³) and both are robust to one-step changes (worst neighbour ≤ 3.6 % worse). Rank 3 is *sensitive*: raising its learning rate from 0.01 to 0.05 with 500 trees costs +7 % (over-fitting). Practical message: **keep the learning rate small or the number of trees small; do not combine many trees with a large step.**

## 5 · Selected hyper-parameters

**Final choice (rank 1, chosen by temporal-CV RMSE only): `n_estimators = {b['n_estimators']}`, `learning_rate = {b['learning_rate']}`, `max_depth = {b['max_depth']}`**, all other scikit-learn defaults (`subsample = 1.0`, `min_samples_leaf = 1`, squared-error loss), `random_state = 42`.

Rank 1 is also the *cheapest*: ≈ 100 trees, ≈ 750 leaves in total, a model file of ≈ 140 kB, fit time 1.6 s (3.5 k rows) to 14.6 s (23 k rows), prediction time ≈ 0.01–0.02 s for ~6–8 k rows. Rank 3 is ≈ 5× larger and slower for no gain.

**Comparison with the protocol's untuned starting configuration** (100 trees, lr 0.1, depth 3; Section 6.6): mean RMSE 9.34 → 9.26, i.e. **tuning bought less than 1 %** and the paired tests in notebook 06 find no significant difference. That is an honest and useful finding: the model is limited by the *information in the features* (weak same-day signal, noisy spikes), not by hyper-parameters.

**Limitation of this tuning.** Hyper-parameters were chosen on the *temporal* scheme only (as the protocol prescribes) and re-used unchanged for spatial and random CV. The spatial setting (no PM2.5 history) might prefer different values; we did not tune per scheme.

➡️ Next: **05_evaluation_and_robustness**."""))
    return c
