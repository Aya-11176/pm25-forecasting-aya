from nb_common import *
import json

def cells():
    P_ = C.RESULTS / "parts"
    s = pd.read_csv(P_ / "summary_cv.csv"); gp = pd.read_csv(P_ / "optimism_gaps.csv")
    te = pd.read_csv(P_ / "test_results.csv"); ci = json.load(open(P_ / "test_ci.json"))
    sz = pd.read_csv(P_ / "size_curve.csv"); lvl = pd.read_csv(P_ / "test_by_level.csv"); su = pd.read_csv(P_ / "test_seen_unseen.csv")
    g = lambda m, sc, fs, met="rmse", col="mean": s[(s.model == m) & (s.scheme == sc) & (s.feature_set == fs) & (s.metric == met)][col].iloc[0]
    t1 = te[(te.model == "GB_tuned_rank1") & (te.feature_set == "full34")].iloc[0]
    t0 = te[(te.model == "GB_tuned_rank1") & (te.feature_set == "no_history23")].iloc[0]
    tm = lambda m: te[te.model == m].iloc[0]
    c = []
    c.append(("md", f"""# 05 · Evaluation and robustness

**Protocol steps 10 and sections 6.4, 6.3.** Fold-level results under the three validation schemes, optimism gaps, comparison with simple baselines, sensitivity to training-set size, and the **single final evaluation on the sealed test period**.

All models here use **the same shared folds, the same 34 (or 23 history-free) features, the same seed (42)** and fit their preprocessing inside each training fold. Metrics: **RMSE** (primary), MAE, R², and MAPE *only on days with observed PM2.5 ≥ 1 µg/m³* (MAPE explodes when the true value is near zero: the minimum observed value is 0.007 µg/m³, so unrestricted MAPE would be meaningless).

### Why *three* different feature/scheme combinations?
* **Temporal and random CV use all 34 features** (PM2.5 history allowed: at forecast time you know yesterday's values).
* **Spatial CV uses the 23 history-free features**: at a station that has *no sensor*, there is no PM2.5 history, so using it would be cheating the question "does it generalise to unseen locations?". For transparency every scheme was also run with the *other* feature set."""))
    c.append(("code", SETUP))
    c.append(("md", "## 1 · Cross-validation results of the tuned model (rank 1)"))
    c.append(("code", """s = pd.read_csv(C.RESULTS / "parts" / "summary_cv.csv")
gb = s[s.model == "GB_tuned_rank1"]
tab = gb.pivot_table(index=["scheme", "feature_set"], columns="metric", values="mean")[["rmse", "mae", "r2", "mape_pct"]]
sd = gb.pivot_table(index=["scheme", "feature_set"], columns="metric", values="sd")["rmse"].rename("rmse_sd")
ci = gb[gb.metric == "rmse"].set_index(["scheme", "feature_set"])[["fold_boot_ci95_low", "fold_boot_ci95_high", "pooled_cluster_boot_ci95_low", "pooled_cluster_boot_ci95_high", "cv_pct"]]
out = tab.join(sd).join(ci); out.round(3)"""))
    c.append(("md", f"""**How to read the confidence intervals (important).**
* *fold_boot_ci95* = bootstrap CI of the **mean of the 5 fold scores**. With only 5 numbers that differ a lot, it is **narrow and over-confident** (we report it because the protocol asks for it).
* *pooled_cluster_boot_ci95* = 95 % CI of the RMSE of all out-of-fold predictions pooled, obtained by **resampling whole stations** (2,000 resamples), so it respects the fact that rows of one station are not independent. **This is the interval to quote.**

**Headline numbers (selected model, RMSE in µg/m³):**

| Scheme | Features | RMSE (mean ± SD over folds) | R² | pooled 95 % CI |
|---|---|---|---|---|
| Temporal (primary) | 34 | **{g('GB_tuned_rank1','temporal','full34'):.2f} ± {g('GB_tuned_rank1','temporal','full34','rmse','sd'):.2f}** | {g('GB_tuned_rank1','temporal','full34','r2'):.2f} | {g('GB_tuned_rank1','temporal','full34','rmse','pooled_cluster_boot_ci95_low'):.2f} – {g('GB_tuned_rank1','temporal','full34','rmse','pooled_cluster_boot_ci95_high'):.2f} |
| Spatial (unseen stations) | 23 | **{g('GB_tuned_rank1','spatial','no_history23'):.2f} ± {g('GB_tuned_rank1','spatial','no_history23','rmse','sd'):.2f}** | {g('GB_tuned_rank1','spatial','no_history23','r2'):.2f} | {g('GB_tuned_rank1','spatial','no_history23','rmse','pooled_cluster_boot_ci95_low'):.2f} – {g('GB_tuned_rank1','spatial','no_history23','rmse','pooled_cluster_boot_ci95_high'):.2f} |
| Random (diagnostic) | 34 | {g('GB_tuned_rank1','standard','full34'):.2f} ± {g('GB_tuned_rank1','standard','full34','rmse','sd'):.2f} | {g('GB_tuned_rank1','standard','full34','r2'):.2f} | {g('GB_tuned_rank1','standard','full34','rmse','pooled_cluster_boot_ci95_low'):.2f} – {g('GB_tuned_rank1','standard','full34','rmse','pooled_cluster_boot_ci95_high'):.2f} |

**Interpretation.** With history the model explains about **{100*g('GB_tuned_rank1','temporal','full34','r2'):.0f} % of the variance** (R² ≈ {g('GB_tuned_rank1','temporal','full34','r2'):.2f}); *without* history (spatial) R² collapses to **≈ {g('GB_tuned_rank1','spatial','no_history23','r2'):.2f}**: the same-day satellite and weather variables carry almost no skill on their own. Mean absolute error tells a gentler story (MAE {g('GB_tuned_rank1','temporal','full34','mae'):.1f} µg/m³ on a typical level of ~8): the RMSE is mostly the cost of the rare spikes."""))
    c.append(("code", """gbf = cv_folds = pd.read_csv(C.RESULTS / "parts" / "cv_results.csv")
gbf = gbf[gbf.model == "GB_tuned_rank1"]
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for (sc, fs), g in gbf[gbf.scheme.isin(["temporal", "spatial", "standard"])].groupby(["scheme", "feature_set"]):
    ax[0 if fs == "full34" else 1].plot(g.fold, g.rmse, "o-", label=sc, color=PL.SCHEME_COLOR[sc])
for a, t in zip(ax, ["34 features (with PM2.5 history)", "23 features (history-free)"]):
    a.set(title=f"Fold-level RMSE - {t}", xlabel="fold", ylabel="RMSE (ug/m3)", xticks=range(5)); a.legend()
plt.show()"""))
    c.append(("md", "## 2 · Optimism gaps  *(protocol 6.4.1 and 8.4)*\n\n*Optimism gap* = RMSE(random K-fold) − RMSE(temporal) and RMSE(random) − RMSE(spatial). A **large positive** gap would mean random splitting flatters the model (rows from the same time/place sit on both sides of the split)."))
    c.append(("code", """gp = pd.read_csv(C.RESULTS / "parts" / "optimism_gaps.csv")
gp[["gap", "rmse_a_mean", "rmse_b_mean", "gap_value", "gap_pct_of_b", "ci95_low", "ci95_high"]].round(3)"""))
    g0, g2, g5 = gp.iloc[0], gp.iloc[2], gp.iloc[5]
    c.append(("md", f"""**Result — and an honest surprise.** All gaps are **tiny and statistically indistinguishable from 0**: random − temporal = **{g0.gap_value:+.2f} µg/m³** (95 % CI {g0.ci95_low:.1f} to {g0.ci95_high:.1f}) with all 34 features, {g2.gap_value:+.2f} with the 23 history-free ones. The textbook expectation (random CV ≫ temporal CV) is **not visible here**. Why?

1. **The error is dominated by unpredictable spikes**, which random splits cannot "leak" away – a spike at a station on one day does not tell the model about a different day.
2. **The model barely uses station- or time-specific information** (no ids, no coordinates, shallow trees), so there is little to memorise.
3. **Five folds with very different difficulty** (RMSE 5.7 → 13.7 across temporal folds) produce wide confidence intervals (± 3 µg/m³) that would hide a modest gap anyway.

⚠️ *Absence of evidence is not evidence of absence.* The correct statement is: **"in this dataset, with this model, random CV did not look measurably optimistic, but the study has little power to detect a gap smaller than about 3 µg/m³."** We still recommend temporal/spatial CV for model selection because it answers the deployment questions directly.

**Spatial-block extension.** Using 5 geographic clusters of stations (folds/folds_spatial_blocked_extension.json) instead of the shared `GroupKFold` raises RMSE from {g('GB_tuned_rank1','spatial','no_history23'):.2f} to **{g('GB_tuned_rank1','spatial_blocked','no_history23'):.2f}** (+{g5.gap_value:.2f}, CI {g5.ci95_low:.1f} to {g5.ci95_high:.1f}, with a much larger fold SD of {g('GB_tuned_rank1','spatial_blocked','no_history23','rmse','sd'):.1f}), which points in the direction expected if neighbouring stations make the shared spatial folds slightly optimistic, **but the difference is well inside the noise** (the CI includes 0). Treat it as indicative only."""))
    c.append(("md", "## 3 · Is the model better than simple baselines?\n\nA model that cannot beat trivial rules is not worth deploying. Baselines (all fitted on the training fold only, **untuned**): **Persistence** (tomorrow = yesterday, fallback 7-day mean then training median), **StationClimatology** (training-fold median of each station), **ElasticNet** and **ExtraTrees** (reference ML models with fixed settings, *not* tuned, only for context)."))
    c.append(("code", """b = s[s.metric == "rmse"].copy()
b["RMSE mean +- SD"] = b["mean"].round(2).astype(str) + " +- " + b["sd"].round(2).astype(str)
tab = b[b.scheme.isin(["temporal", "spatial", "standard"])].pivot_table(index="model", columns=["scheme", "feature_set"], values="mean").round(3)
tab.loc[["Persistence", "StationClimatology", "ElasticNet", "ExtraTrees", "GB_starting_config", "GB_tuned_rank1", "GB_tuned_rank2", "GB_tuned_rank3"]]"""))
    c.append(("md", f"""**Interpretation.**
* **GB beats Persistence and Station-climatology** on every scheme (paired station-level tests in notebook 06: p < 0.001 after Holm correction).
* But **a plain untuned ElasticNet and an untuned ExtraTrees are as good or slightly better** than our tuned Gradient Boosting (temporal station-level mean RMSE: ExtraTrees better by 0.23, ElasticNet by 0.19; both significant after correction). Gradient Boosting is therefore **not the best model on this dataset**; with such a weak, noisy signal, the strongly regularised linear model and the heavily averaged forest are at least as good. This is the honest conclusion the project must report.
* Persistence is a reasonable rule on typical days (test MAE {te[te.model=='Persistence'].mae.iloc[0]:.2f} vs {t1.mae:.2f} for GB) but is worse on both MAE and RMSE and has no answer when yesterday was not observed."""))
    c.append(("md", "## 4 · Sensitivity to training-set size  *(protocol 6.4.2)*\n\nTrain on the **most recent 10 / 25 / 50 / 75 / 100 %** of the pre-validation history (in chronological order) and always validate on the **same next temporal block** (the last fold: 2024-02-21 → 2024-12-31). *Plateau* = the point beyond which more data improves RMSE by **less than 5 %**."))
    c.append(("code", """sz = pd.read_csv(C.RESULTS / "parts" / "size_curve.csv")
fig, ax = plt.subplots(figsize=(7, 4))
for m, g in sz.groupby("model"): ax.plot(g.n_train, g.rmse, "o-", label=m)
ax.set(xlabel="training rows (most recent p % of history)", ylabel="validation RMSE (ug/m3)", title="RMSE vs training-set size (fixed validation block)"); ax.legend(); plt.show()
sz.pivot(index="fraction", columns="model", values="rmse").round(3)"""))
    gb_sz = sz[sz.model == "GB_tuned_rank1"].sort_values("fraction")
    c.append(("md", f"""**Result.** GB's RMSE goes from {gb_sz.rmse.iloc[0]:.2f} (10 % = {int(gb_sz.n_train.iloc[0]):,} rows) to {gb_sz.rmse.iloc[-1]:.2f} (100 % = {int(gb_sz.n_train.iloc[-1]):,} rows) — **only {100*(gb_sz.rmse.iloc[0]-gb_sz.rmse.iloc[-1])/gb_sz.rmse.iloc[0]:.0f} % better with ten times more data**; no step improves RMSE by 5 % or more, so by the protocol's definition the **plateau is already reached at the smallest size (10 %)**. Practical meaning: collecting more of *the same kind* of history will not help much; better information (new predictors, better handling of spikes) is what is needed. Caveat: one validation block only; Persistence is flat by construction (it never trains)."""))
    c.append(("md", f"""## 5 · Final evaluation on the sealed test period (2025-01-01 → 2026-04-06)

Everything above used only the development period. Now — **once** — the selected configuration is trained on **all {int(t1.n_train):,} development rows** and predicts the **{int(t1.n_val):,} test rows** ({int(t1.n_val_stations)} stations; 9 of them never appear in development). No decision was changed after seeing these numbers."""))
    c.append(("code", """te = pd.read_csv(C.RESULTS / "parts" / "test_results.csv")
te[["model", "feature_set", "rmse", "mae", "r2", "mape_pct", "fit_time_s", "predict_time_s", "n_trees", "n_leaves", "model_size_bytes"]].round(3)"""))
    c.append(("md", f"""**Result.** Selected model: **test RMSE = {t1.rmse:.2f} µg/m³** (95 % station-cluster bootstrap CI **{ci['ci95_low']:.2f} – {ci['ci95_high']:.2f}**), MAE {t1.mae:.2f}, R² {t1.r2:.2f}. This is **better than the average development fold (9.26)** because the test period contains no giant isolated spikes (its largest value is 168 µg/m³ versus 485 in development; see notebook 01) — *not* because the model improved. Without PM2.5 history (new-location scenario) RMSE is {t0.rmse:.2f} and R² only {t0.r2:.2f}.

| Model | Test RMSE | MAE | R² |
|---|---|---|---|
| GB tuned (rank 1) | **{t1.rmse:.2f}** | {t1.mae:.2f} | {t1.r2:.2f} |
| GB tuned rank 2 / rank 3 | {tm('GB_tuned_rank2').rmse:.2f} / {te[te.model=='GB_tuned_rank3'].rmse.iloc[0]:.2f} | {tm('GB_tuned_rank2').mae:.2f} / {te[te.model=='GB_tuned_rank3'].mae.iloc[0]:.2f} | {tm('GB_tuned_rank2').r2:.2f} / {te[te.model=='GB_tuned_rank3'].r2.iloc[0]:.2f} |
| GB starting config | {tm('GB_starting_config').rmse:.2f} | {tm('GB_starting_config').mae:.2f} | {tm('GB_starting_config').r2:.2f} |
| Persistence | {tm('Persistence').rmse:.2f} | {tm('Persistence').mae:.2f} | {tm('Persistence').r2:.2f} |
| Station climatology | {tm('StationClimatology').rmse:.2f} | {tm('StationClimatology').mae:.2f} | {tm('StationClimatology').r2:.2f} |
| ElasticNet (untuned) | {tm('ElasticNet').rmse:.2f} | {tm('ElasticNet').mae:.2f} | {tm('ElasticNet').r2:.2f} |
| ExtraTrees (untuned) | {tm('ExtraTrees').rmse:.2f} | {tm('ExtraTrees').mae:.2f} | {tm('ExtraTrees').r2:.2f} |

The ordering matches the CV result: **GB beats persistence by {tm('Persistence').rmse - t1.rmse:.1f} µg/m³ but ElasticNet and ExtraTrees are ≈ 0.1–0.15 µg/m³ better**, a difference well inside the CI. ExtraTrees' serialized model is ≈ 390 MB versus 0.14 MB for GB and 4.6 kB for ElasticNet — a real cost–benefit point for the recommendation."""))
    c.append(("md", "### Monthly RMSE — seasonal weaknesses  *(protocol 6.4.3)*"))
    c.append(("code", """mo = pd.read_csv(C.RESULTS / "parts" / "test_monthly.csv")
fig, ax = plt.subplots(figsize=(11, 3.8)); x = np.arange(len(mo))
ax.bar(x - .2, mo.rmse, .4, label="GB (selected)", color=PL.PAL["blue"]); ax.bar(x + .2, mo.rmse_persistence, .4, label="Persistence", color="#c9d3df")
ax.set(xticks=x, xticklabels=mo.month, ylabel="RMSE (ug/m3)", title="Monthly test RMSE"); ax.tick_params(axis="x", rotation=60); ax.legend(); plt.show()
mo.round(2)"""))
    mo = pd.read_csv(P_ / "test_monthly.csv"); worst = mo.sort_values("rmse", ascending=False).head(3)
    c.append(("md", f"""**Reading the chart.** RMSE is *lowest in spring–summer* (July {mo[mo.month=='2025-07'].rmse.iloc[0]:.1f}, May {mo[mo.month=='2025-05'].rmse.iloc[0]:.1f}) and *highest in winter* ({', '.join(f"{r.month} = {r.rmse:.1f}" for r in worst.itertuples())}). Winter months also have fewer observations (≈ 310–620 rows vs ≈ 750–1,000 in May–Aug) and the more variable stagnation episodes. The model beats persistence in **{int((mo.rmse < mo.rmse_persistence).sum())} of {len(mo)} months**. (April 2026 has only 79 rows: ignore it.)"""))
    c.append(("code", """tp = pd.read_csv(C.RESULTS / "test_predictions.csv.gz")
b = tp[(tp.model == "GB_tuned_rank1") & (tp.feature_set == "full34")].copy(); b["err"] = b.pred - b.y
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].scatter(b.y, b.pred, s=4, alpha=.3, color=PL.PAL["blue"]); lim = [0, 80]; ax[0].plot(lim, lim, "k--", lw=1)
ax[0].set(xlim=lim, ylim=lim, xlabel="observed PM2.5", ylabel="predicted", title="Observed vs predicted (test, zoom 0-80)")
bins = pd.cut(b.y, [0, 5, 10, 15, 20, 25, 35, 50, 600]); m = b.groupby(bins, observed=True).err.mean()
ax[1].bar(range(len(m)), m.values, color=[PL.PAL["red"] if v < 0 else PL.PAL["blue"] for v in m.values]); ax[1].set(xticks=range(len(m)), xticklabels=[str(i) for i in m.index], title="Mean error (pred - obs) by observed level", ylabel="ug/m3"); ax[1].tick_params(axis="x", rotation=45, labelsize=7)
ax[2].hist(b.err.clip(-40, 40), bins=80, color=PL.PAL["teal"]); ax[2].set(title="Residual distribution (clipped +-40)", xlabel="pred - obs")
plt.show()
pd.read_csv(C.RESULTS / "parts" / "test_by_level.csv").round(2)"""))
    l = lvl.set_index("pm25_level")
    c.append(("md", f"""**Error structure — the central weakness.**
* The model **over-predicts low days** (observed < 10: mean error +{l.loc['<10','bias_pred_minus_obs']:.1f} µg/m³) and **under-predicts high days** ({l.loc['10-25','bias_pred_minus_obs']:.1f} for 10–25, **{l.loc['25-50','bias_pred_minus_obs']:.1f} for 25–50, {l.loc['>50','bias_pred_minus_obs']:.0f} for > 50**). This is regression to the mean, typical for squared-error models on a heavily skewed target, aggravated by the fact that trees cannot extrapolate beyond the training range.
* RMSE in the 25–50 band is {l.loc['25-50','rmse']:.1f} (306 rows) and {l.loc['>50','rmse']:.0f} for the 9 days above 50, i.e. **the extreme-event errors the protocol warns about**: these few days dominate squared error. In operational terms the model would **not reliably warn of exceedance days**.
* Test performance on the 9 stations unseen in development is similar ({su[~su.seen_in_development].rmse.iloc[0]:.2f} vs {su[su.seen_in_development].rmse.iloc[0]:.2f} on seen stations), but note those unseen stations still bring their own *recent PM2.5 history* from the test period itself, which the new-location scenario would not have."""))
    c.append(("code", """se = pd.read_csv(C.RESULTS / "parts" / "test_station_errors.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
sc = ax[0].scatter(se.longitude, se.latitude, c=se.rmse, s=30 + se.n / 8, cmap="magma_r"); fig.colorbar(sc, ax=ax[0], label="test RMSE")
ax[0].set(title="Station-level test RMSE (size = number of rows)", xlabel="longitude", ylabel="latitude")
ax[1].hist(se.rmse, bins=20, color=PL.PAL["purple"]); ax[1].set(title="Distribution of station RMSE", xlabel="RMSE (ug/m3)", ylabel="stations"); plt.show()
se.sort_values("rmse", ascending=False).head(8)[["sensor_name", "n", "rmse", "bias", "mean_obs"]].round(2)"""))
    c.append(("md", f"""## 6 · Summary of this notebook

| Question | Answer |
|---|---|
| Typical error (temporal CV, 34 features) | **RMSE {g('GB_tuned_rank1','temporal','full34'):.2f} ± {g('GB_tuned_rank1','temporal','full34','rmse','sd'):.2f}, MAE {g('GB_tuned_rank1','temporal','full34','mae'):.2f}, R² {g('GB_tuned_rank1','temporal','full34','r2'):.2f}** |
| Unseen stations (spatial CV, 23 features) | RMSE {g('GB_tuned_rank1','spatial','no_history23'):.2f}, R² {g('GB_tuned_rank1','spatial','no_history23','r2'):.2f}: **almost no skill without history** |
| Is random CV optimistic here? | **Not detectably** (gap ≈ 0, CI ± 3) — low statistical power, reported as such |
| Better than trivial baselines? | Yes vs persistence/climatology; **no better than untuned ElasticNet/ExtraTrees** |
| Does more data help? | Plateau already at 10 % of the history (< 5 % improvement per step) |
| Sealed-test performance | **RMSE {t1.rmse:.2f} (CI {ci['ci95_low']:.2f}–{ci['ci95_high']:.2f}), R² {t1.r2:.2f}** |
| Main weakness | under-prediction of the rare high-pollution days; winter months |

➡️ Next: **06_ablation_statistics_explainability**."""))
    return c
