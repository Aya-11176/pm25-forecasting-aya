from nb_common import *
import json

def cells():
    P_ = C.RESULTS / "parts"
    ab = pd.read_csv(P_ / "ablation_all.csv"); sm = ab[ab.row_type == "summary"]
    comp = pd.read_csv(P_ / "comparisons_raw.csv"); kn = json.load(open(P_ / "knn_stability.json"))
    fi = pd.read_csv(P_ / "importance_folds.csv"); stab = pd.read_csv(P_ / "ranking_stability_raw.csv")
    A_ = lambda axis, v, col: sm[(sm.axis == axis) & (sm.variant == v)][col].iloc[0]
    imp_t = fi[(fi.model == "GB_tuned_rank1") & (fi.scheme == "temporal")].groupby("feature").importance_mean.mean().sort_values(ascending=False)
    imp_s = fi[(fi.model == "GB_tuned_rank1") & (fi.scheme == "spatial")].groupby("feature").importance_mean.mean().sort_values(ascending=False)
    sg = stab.groupby("comparison")[["spearman_rho", "jaccard_top3", "jaccard_top5", "top5_overlap_share"]].mean()
    fr = stab[stab.comparison == "across_folds"]; fr_t = fr[fr.context.str.contains("temporal")]
    c = []
    c.append(("md", f"""# 06 · Ablation, statistical analysis and explainability

**Protocol sections 6.7, 7, 8.** What does each part of the pipeline contribute (ablation), are the differences between models more than noise (paired tests), and *which features does the model rely on* and how stable is that answer (explainability)?

> **Scope note.** The protocol's ablation list names ElasticNet, SVR-RBF, XGBoost, SARIMAX, LSTM, CNN-LSTM and Stacking as reference models — Gradient Boosting (our G7 model) is not in it. We run the identical ablation on **our tuned Gradient Boosting** (rank 1, fixed hyper-parameters) so that the study is complete for this group; results are directly comparable with the other groups' tables because folds, seeds and ΔRMSE definition are shared.

**Definition.** ΔRMSE = RMSE(ablated) − RMSE(full), computed fold by fold on the **same folds**. **Positive ⇒ removing the component hurt (it was useful); ≈ 0 ⇒ redundant; negative ⇒ removal helped.**"""))
    c.append(("code", SETUP))
    c.append(("md", "## 1 · Ablation A — feature families (temporal CV, 34-feature full set)"))
    c.append(("code", """ab = pd.read_csv(C.RESULTS / "parts" / "ablation_all.csv"); sm = ab[ab.row_type == "summary"]
t = sm[sm.axis == "feature_family"][["variant", "rmse", "rmse_sd", "delta_rmse_vs_reference", "delta_ci95_low", "delta_ci95_high", "delta_pct", "verdict"]].set_index("variant")
t.round(3)"""))
    c.append(("code", """f = ab[(ab.row_type == "fold") & (ab.axis == "feature_family")].pivot(index="variant", columns="fold", values="delta_rmse_vs_reference").astype(float)
f = f.drop(index="full"); f.columns = [f"fold {int(c)}" for c in f.columns]
print("Fold-by-fold delta RMSE (positive = removal hurts):"); f.round(2)"""))
    c.append(("md", f"""| Family removed | ΔRMSE (µg/m³) | % | Verdict |
|---|---|---|---|
| **Lag & rolling features (all)** | **{A_('feature_family','minus_Lag_and_rolling','delta_rmse_vs_reference'):+.2f}** | {A_('feature_family','minus_Lag_and_rolling','delta_pct'):+.1f} % | **most important family** – hurts in all 5 folds |
| PM2.5 history only | {A_('feature_family','minus_PM25_history','delta_rmse_vs_reference'):+.2f} | {A_('feature_family','minus_PM25_history','delta_pct'):+.1f} % | almost the entire effect of the previous row comes from the target's own history |
| AOD (incl. its lags) | {A_('feature_family','minus_AOD','delta_rmse_vs_reference'):+.2f} | {A_('feature_family','minus_AOD','delta_pct'):+.1f} % | positive on average but CI covers 0 (driven by a single fold): inconclusive |
| NO₂/CO/O₃ | {A_('feature_family','minus_NO2_CO_O3','delta_rmse_vs_reference'):+.2f} | {A_('feature_family','minus_NO2_CO_O3','delta_pct'):+.1f} % | small positive; borderline |
| Calendar | {A_('feature_family','minus_Calendar','delta_rmse_vs_reference'):+.2f} | {A_('feature_family','minus_Calendar','delta_pct'):+.1f} % | small but consistent |
| Meteorology | {A_('feature_family','minus_Meteorology','delta_rmse_vs_reference'):+.2f} | {A_('feature_family','minus_Meteorology','delta_pct'):+.1f} % | ≈ 0: redundant given the others |
| **All same-day covariates** (strict day-ahead variant) | {A_('feature_family','minus_same_day_covariates (strict day-ahead)','delta_rmse_vs_reference'):+.2f} | {A_('feature_family','minus_same_day_covariates (strict day-ahead)','delta_pct'):+.1f} % | **no loss** → the model works as well as a *true* day-ahead forecaster that only knows the past |

**Interpretation.**
1. **The model is a persistence-plus-seasonality model.** Almost all useful signal comes from the target's own recent history (lags and rolling statistics). Same-day satellite and meteorology add little or nothing once history and calendar are present.
2. This is good news operationally: the *strict day-ahead variant* (no same-day covariates at all) is as accurate (ΔRMSE ≈ −0.04, CI covers 0), so the "same-day covariates available" assumption of section 3 does **not** inflate the results.
3. ⚠️ **Statistical caution.** Each ΔRMSE comes from **5 paired folds**. The bootstrap CI of 5 numbers is fragile: the small "harmful" verdict for meteorology (Δ = −0.04, ≈ −0.5 %) is far below any practical relevance and must not be read as "remove meteorology". Only the two history families (+0.9 to +1.1 µg/m³, ≈ 10–12 %, consistent in sign across folds) are a robust conclusion."""))
    c.append(("md", "## 2 · Ablation A' — feature families under *spatial* CV (no PM2.5 history, unseen stations)"))
    c.append(("code", """sm[sm.axis == "feature_family_spatial"][["variant", "rmse", "rmse_sd", "delta_rmse_vs_reference", "delta_ci95_low", "delta_ci95_high", "verdict"]].set_index("variant").round(3)"""))
    c.append(("md", """**Interpretation.** At unseen stations **no family matters measurably** (all |ΔRMSE| < 0.1 µg/m³, all CIs cover 0): once history is unavailable, the remaining same-day variables simply do not predict PM2.5 well enough for any one family to make a difference. This reinforces the finding of notebook 05 (R² ≈ 0.04) and is the core scientific limitation of the project: **without local PM2.5 measurements, these predictors give almost no skill.**"""))
    c.append(("md", f"""## 3 · Ablation B — preprocessing choices (temporal CV)"""))
    c.append(("code", """sm[sm.axis == "preprocessing"][["variant", "rmse", "rmse_sd", "delta_rmse_vs_reference", "delta_ci95_low", "delta_ci95_high", "delta_pct", "verdict"]].set_index("variant").round(3)"""))
    c.append(("code", """import json
kn = json.load(open(C.RESULTS / "parts" / "knn_stability.json"))
pd.DataFrame(kn["pairwise_spearman_per_fold(NO2-CO,NO2-O3,CO-O3)"], columns=["NO2-CO", "NO2-O3", "CO-O3"], index=[f"train fold {i}" for i in range(5)]).round(3)"""))
    c.append(("md", f"""**Results.**
* **KNN imputation was *not* run**, by the protocol's own rule: it is allowed only if the NO₂/CO/O₃ correlation structure is stable across training folds. The largest difference between any two folds' pairwise Spearman correlations is **{kn['max_abs_diff_of_pairwise_spearman_between_training_folds']:.2f} > 0.10** (threshold fixed in advance), mainly because the early folds contain few stations. Median imputation stays the default.
* **Missingness indicators:** ΔRMSE = {A_('preprocessing','median_imputation_without_indicators','delta_rmse_vs_reference'):+.3f} → no measurable benefit (≈ 6 % missing, low information). Kept anyway because they are free and protocol-mandated for Sentinel-5P columns.
* **`log1p` target:** ΔRMSE = {A_('preprocessing','log1p_target','delta_rmse_vs_reference'):+.3f} (CI covers 0): no gain on the original µg/m³ scale — the model is evaluated on the raw scale, where spikes dominate and a log-trained model *under*-weights them.
* **Outlier trimming** (4 of 5 folds improve; drop training-fold rows with |z| > 3, thresholds learned on the training fold): ΔRMSE = **{A_('preprocessing','train_fold_zscore_outlier_trim','delta_rmse_vs_reference'):+.2f}** ({A_('preprocessing','train_fold_zscore_outlier_trim','delta_pct'):+.1f} %), CI [{A_('preprocessing','train_fold_zscore_outlier_trim','delta_ci95_low'):.2f}, {A_('preprocessing','train_fold_zscore_outlier_trim','delta_ci95_high'):.2f}]. A small improvement because extreme days in the *training* data pull a squared-error model upward and cannot be predicted anyway. **But** it costs the capacity to learn real pollution episodes; the model evaluated here is still tested on all validation rows including their spikes. We therefore *keep* the default of not deleting data (protocol: do not remove plausible extremes automatically) and report trimming as a sensitivity result: the effect is small (< 2 %) and fold-sensitive."""))
    c.append(("md", f"""## 4 · Ablation C — validation scheme

Already shown in notebook 05 (optimism gaps ≈ 0, spatial-block extension harder by ≈ 0.45 µg/m³). **Interpretation for the report:** the *validation scheme changes the answer much less than the feature set does* (removing history: +0.9 to +1.1 µg/m³; switching between schemes: ≤ 0.7 µg/m³ with overlapping CIs)."""))
    c.append(("md", f"""## 5 · Statistical analysis  *(protocol section 7)*

**Principles applied.** Paired comparisons on the *same folds*; **paired Wilcoxon signed-rank** as the primary test; **Holm–Bonferroni** correction across the comparisons of each family; bootstrap CI for the mean difference; sign-flip **permutation test**; effect size = rank-biserial correlation r (−1…+1); and the **practical size** of the difference in µg/m³.

**Two levels, because five folds are not enough.** With n = 5 paired folds the *smallest possible* two-sided exact Wilcoxon p-value is **2/2⁵ = 0.0625 — it can never reach 0.05**, however large the effect. We therefore report (a) the **fold-level** test the protocol asks for, and (b) a supplementary **station-level** test (n = 71 stations; per-station RMSE of the pooled out-of-fold predictions), which has real power but whose units are spatially correlated (so p-values are somewhat optimistic)."""))
    c.append(("code", """comp = pd.read_csv(C.RESULTS / "parts" / "comparisons_raw.csv")
mc = comp[comp.family.str.startswith("model_comparison")]
cols = ["scheme", "model_a", "model_b", "level", "mean_a", "mean_b", "mean_diff_a_minus_b", "diff_ci95_low", "diff_ci95_high", "p_wilcoxon", "p_wilcoxon_holm", "p_permutation", "effect_size_rank_biserial"]
mc[cols].round(4).reset_index(drop=True)"""))
    def r(scheme, b, lvl):
        x = comp[(comp.family == f"model_comparison|{scheme}") & (comp.model_b == b) & comp.level.str.startswith(lvl)].iloc[0]; return x
    pe, et, en = r("temporal", "Persistence", "station"), r("temporal", "ExtraTrees", "station"), r("temporal", "ElasticNet", "station")
    c.append(("md", f"""**Reading the table (mean_diff = A − B, negative = our GB is better):**

| Comparison (temporal CV) | Fold level (n = 5) | Station level (n = 71) | Verdict |
|---|---|---|---|
| GB vs Persistence | Δ = {r('temporal','Persistence','fold').mean_diff_a_minus_b:+.2f}, p = {r('temporal','Persistence','fold').p_wilcoxon:.3f} | Δ = {pe.mean_diff_a_minus_b:+.2f}, p_Holm < 0.001, r = {pe.effect_size_rank_biserial:.2f} | **GB significantly better**; practically meaningful (≈ 0.7 µg/m³) |
| GB vs Station climatology | Δ = {r('temporal','StationClimatology','fold').mean_diff_a_minus_b:+.2f}, p = 0.0625 (the minimum possible) | Δ = {r('temporal','StationClimatology','station').mean_diff_a_minus_b:+.2f}, p_Holm < 0.001 | **GB clearly better** |
| GB vs starting config (untuned) | Δ = {r('temporal','GB_starting_config','fold').mean_diff_a_minus_b:+.2f}, p = {r('temporal','GB_starting_config','fold').p_wilcoxon:.2f} | Δ = {r('temporal','GB_starting_config','station').mean_diff_a_minus_b:+.2f}, p_Holm = {r('temporal','GB_starting_config','station').p_wilcoxon_holm:.2f} | **tuning gave no significant gain** |
| GB vs rank 2 / rank 3 | Δ ≈ 0, p ≥ 0.4 | Δ ≈ −0.04, p_Holm ≥ 0.17 | equivalent |
| GB vs **ElasticNet** (untuned) | Δ = {r('temporal','ElasticNet','fold').mean_diff_a_minus_b:+.2f}, p = {r('temporal','ElasticNet','fold').p_wilcoxon:.2f} | Δ = **{en.mean_diff_a_minus_b:+.2f}**, p_Holm = {en.p_wilcoxon_holm:.3f}, r = {en.effect_size_rank_biserial:.2f} | **ElasticNet slightly but significantly better per station**; ≈ 2 % |
| GB vs **ExtraTrees** (untuned) | Δ = {r('temporal','ExtraTrees','fold').mean_diff_a_minus_b:+.2f}, p = 0.0625 (min. possible; ExtraTrees better in all 5 folds) | Δ = **{et.mean_diff_a_minus_b:+.2f}**, p_Holm < 0.001, r = {et.effect_size_rank_biserial:.2f} | **ExtraTrees better**, ≈ 2.5 % |

*(The fold-level mean difference and the station-level one can differ in sign — e.g. ElasticNet — because fold means weight the five folds equally whereas station means weight stations equally; this is exactly why a single p-value must not be treated as conclusive.)*

**Conclusions.** (1) Gradient Boosting is a **significantly better forecaster than naive rules**; (2) hyper-parameter tuning is **not** a significant improvement over the protocol's starting values; (3) **simpler/more averaged references (ElasticNet, ExtraTrees) are modestly better** — differences of 0.2 µg/m³ (≈ 2 %), of questionable practical importance compared with a fold-to-fold SD of 3 µg/m³."""))
    c.append(("md", "## 6 · Explainability — which features does the model use?  *(protocol 6.7)*\n\n**Method (mandatory):** *permutation importance on the validation folds*. For each fold, fit on the training rows, then shuffle one raw feature at a time in the validation rows (5 repeats, seed 42) and record how much **RMSE rises**. A large rise = the model relies on that feature. Computed per fold, per scheme (temporal / spatial / random). SHAP is an optional extension and is **not** included because the `shap` package is not installed in the build environment; `src/explain.py` leaves a clear place to add it."))
    c.append(("code", """fi = pd.read_csv(C.RESULTS / "parts" / "importance_folds.csv")
tem = fi[(fi.model == "GB_tuned_rank1") & (fi.scheme == "temporal")]
g = tem.groupby("feature").importance_mean.agg(["mean", "std"]).sort_values("mean", ascending=True).tail(15)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].barh(g.index, g["mean"], xerr=g["std"], color=PL.PAL["blue"], error_kw=dict(lw=.8)); ax[0].set(title="Temporal CV, 34 features: permutation importance (mean +- SD over 5 folds)", xlabel="RMSE increase when shuffled (ug/m3)")
sp = fi[(fi.model == "GB_tuned_rank1") & (fi.scheme == "spatial")].groupby("feature").importance_mean.agg(["mean", "std"]).sort_values("mean", ascending=True).tail(15)
ax[1].barh(sp.index, sp["mean"], xerr=sp["std"], color=PL.PAL["green"], error_kw=dict(lw=.8)); ax[1].set(title="Spatial CV, 23 history-free features", xlabel="RMSE increase when shuffled (ug/m3)")
plt.tight_layout(); plt.show()"""))
    c.append(("md", f"""**Result.**
* **Temporal CV:** by far the most important features are the recent history of PM2.5: **{imp_t.index[0]}** ({imp_t.iloc[0]:.2f}), then {imp_t.index[1]}, {imp_t.index[2]} and {imp_t.index[3]} (≈ 0.45–0.6); next come the seasonal term `doy_cos` and `AOD` (≈ 0.2). All meteorological variables are near zero. This agrees with the ablation.
* **Spatial CV (no history):** the ranking is led by **`{imp_s.index[0]}`** and **`{imp_s.index[1]}`** (≈ 1.5 and 1.4), followed far behind by NO₂. Meaning: at an unseen station, the model mainly knows *the season* and *the aerosol load*.
* Importance values are small in absolute terms (≈ 1 µg/m³ at most) — consistent with a model that has little skill beyond persistence.

⚠️ **Interpretation limits.** Permutation importance measures *reliance of this fitted model*, not causal effect; correlated features (a 3-day mean and the lags it averages) *share* importance, so single ranks (e.g. lag-1 vs roll-3) are not individually meaningful — the history *family* is what is robustly important."""))
    c.append(("md", "## 7 · Ranking stability  *(protocol 6.7.2)*\n\nWe compare feature rankings with **Spearman rank correlation ρ** (whole ranking) and **Jaccard overlap** of the top-3 / top-5, across (a) folds, (b) validation schemes, and (c) the three hyper-parameter configurations (the 'models within the same group'). Reference thresholds from the protocol: **ρ > 0.8** and **top-5 overlap > 60 %**."))
    c.append(("code", """st = pd.read_csv(C.RESULTS / "parts" / "ranking_stability_raw.csv")
summ = st.groupby("comparison").agg(pairs=("spearman_rho", "size"), rho_mean=("spearman_rho", "mean"), rho_min=("spearman_rho", "min"), share_pairs_rho_gt_0_8=("rho_gt_0.8", "mean"),
                                    jaccard_top3_mean=("jaccard_top3", "mean"), jaccard_top5_mean=("jaccard_top5", "mean"), top5_overlap_mean=("top5_overlap_share", "mean"), share_pairs_top5_gt_60pct=("top5_overlap_gt_60pct", "mean"))
summ.round(2)"""))
    c.append(("code", """st[st.comparison == "across_schemes"][["left", "right", "n_common_features", "spearman_rho", "jaccard_top3", "jaccard_top5", "top5_overlap_share"]].round(2)"""))
    c.append(("md", f"""**Result.**

| Comparison | Mean ρ | Mean top-5 overlap | Meets ρ > 0.8? | Meets top-5 > 60 %? |
|---|---|---|---|---|
| Across folds (within a run) | {sg.loc['across_folds','spearman_rho']:.2f} | {100*sg.loc['across_folds','top5_overlap_share']:.0f} % | **mostly no** | mostly yes |
| Across validation schemes | {sg.loc['across_schemes','spearman_rho']:.2f} | {100*sg.loc['across_schemes','top5_overlap_share']:.0f} % | **no** | on average yes |
| Across the 3 tuned configurations | {sg.loc['across_models_same_group','spearman_rho']:.2f} | {100*sg.loc['across_models_same_group','top5_overlap_share']:.0f} % | **yes** | **yes** |

**Explanation of the cases below threshold (the protocol asks for it).** The *top* of the ranking is stable (top-5 overlap ≥ 70 % on average; the same history features and `doy_cos`/`AOD` keep appearing), but the *whole ranking* is not (ρ ≈ 0.46–0.49 < 0.8): below the top few features, importances are all ≈ 0 ± noise, so their order is essentially random and ρ is dominated by that tail. Across schemes the sets of features are different by construction (history features exist in only one), so only the common 23 features are compared. Rankings are very stable between *configurations* (ρ = 0.90) because they are the same kind of model trained on the same data. **Conclusion: report the *family* level (history ≫ AOD/season ≫ weather), not exact ranks.**"""))
    c.append(("md", "## 8 · Local explanations: representative days  *(protocol 6.7.3)*\n\nFor the last temporal fold (2024-02-21 → 2024-12-31) we pick, for each concentration class, the day **closest to the class median** (a deterministic, non-cherry-picked rule) plus the day with the **largest error**, and compare the three tuned configurations on exactly these days. *Local sensitivity* = how much the prediction changes if one feature is replaced by its training median — **a simple what-if, not SHAP and not a causal explanation**. ⚠️ It has a known flaw: replacing one feature of a correlated group creates *impossible* rows (e.g. a 3-day mean above the 7-day maximum) on which trees behave erratically, so the **sign of these numbers must not be interpreted**; we print them for transparency and base the discussion on the observed feature values and errors, as the protocol allows when SHAP is unavailable."))
    c.append(("code", """lc = pd.read_csv(C.RESULTS / "parts" / "local_cases.csv")
lc[["case", "date", "station", "observed", "pred_GB_tuned_rank1", "pred_GB_tuned_rank2", "pred_GB_tuned_rank3"]].round(1)"""))
    c.append(("code", """for r in lc.itertuples():
    print(f"[{r.case}] {r.station}, {r.date}: observed {r.observed:.1f}, predicted {r.pred_GB_tuned_rank1:.1f}")
    print("    most influential features for the prediction (value vs training median: change in prediction if replaced by median):")
    print("    ", getattr(r, "_10") if hasattr(r, "_10") else r[-1])"""))
    c.append(("md", """**What the five cases show.**
* **Low day (observed 5.9 → predicted 8.2):** a typical, well-predicted day; recent history (≈ 7–8 µg/m³) drives the forecast. The three configurations agree to within 0.2 µg/m³.
* **Medium day (13.2 → 4.4):** the model **misses a sudden rise**: the previous 3–7 days were calm (≈ 4 µg/m³), so every history feature says "stay low". A forecaster based on persistence *cannot* anticipate onset of an episode — the main type of failure.
* **High day (29.9 → 12.2):** the history (7-day max 23, 3-day mean 17.6) pushes the prediction up but the model **under-shoots** by ~18 µg/m³ (shrinkage to the mean).
* **Extreme day (112 → 11.6):** an isolated spike at CENCA1 with *no* sign in the history or in AOD (0.19): predicted ≈ 12, error ≈ 100 µg/m³. **Nothing in the available inputs could have signalled it** — consistent with a local source or a sensor artefact.
* **Largest-error day (485 → 16.8):** the 4.85 × 10² µg/m³ value discussed in notebook 01; error ≈ 468 µg/m³ — alone it accounts for about 35 % of fold 4's total squared error. All three configurations fail identically (error 468.2–468.9), which shows the error is **not a tuning problem**.

These are single-day descriptions of what the model *did*, with no claim about *why* the atmosphere behaved that way."""))
    c.append(("md", f"""## 9 · Cost–rigor trade-off and recommendation  *(protocol 6.7.4)*

| Model | Test RMSE | Fit time | Model size | Explanation | Comment |
|---|---|---|---|---|---|
| **GB rank 1 (100×0.05, depth 3)** | **5.42** | 18 s | 0.14 MB | permutation, family-level stable | selected; cheap, robust to tuning |
| GB rank 3 (500×0.01) | 5.42 | 94 s | 0.64 MB | same | 5× cost, no gain |
| ElasticNet (untuned) | 5.31 | 0.1 s | 4.6 kB | standardised coefficients available | cheapest, as accurate or better |
| ExtraTrees (untuned) | 5.27 | 24 s | **388 MB** | permutation | accurate but heavy |
| Persistence | 6.40 | 0 | ~0 | trivial | needs yesterday's value |

**Recommendation for a data-sparse region.** The evidence supports a **simple, history-based model**: where a station's own recent PM2.5 is available, almost any reasonable model (ElasticNet, ExtraTrees, Gradient Boosting) reaches ≈ 5.3–5.5 µg/m³ on the sealed test year (R² ≈ 0.4), beating persistence by ≈ 1 µg/m³. **Gradient Boosting is a defensible choice but not the best one** here: ElasticNet matches it at a thousandth of the size and with directly readable coefficients. Where *no* local measurements exist, none of these predictors has useful skill (R² ≈ 0.04 on unseen stations), and the honest recommendation is to collect local PM2.5 measurements first.

## 10 · Limitations (to state in the report)

1. **Weak signal & dominant spikes:** R² ≈ 0.2 (CV) – 0.4 (test); a handful of isolated extreme days dominate RMSE; high-concentration days are systematically under-predicted (bias −14 µg/m³ for 25–50, −60 for > 50).
2. **Five folds** of very unequal difficulty (RMSE 5.7 – 13.7) and unequal training sizes (3.5 k – 23 k rows): wide uncertainty, low statistical power, minimum fold-level Wilcoxon p = 0.0625.
3. **Irregular data:** only ≈ 50 % calendar coverage per station and eight network-wide holes; lags missing for 33–40 % of rows (imputed by median + indicator).
4. **Spatial independence:** shared `GroupKFold` keeps co-located stations in different folds (22 of 27 close pairs) → optimistic; the geographic-block extension is harder but based on only 5 uneven clusters.
5. **Same-day covariates** assumed available; shown by ablation not to matter.
6. **Not tuned per scheme**, baselines untuned, SHAP not run, **no repeated runs** (the model is deterministic given seed 42; seed sensitivity was not measured).
7. **Data provenance/licence** of the shared dataset not documented in the file; Sentinel-5P units assumed.
8. **Test period** is 15 months (not exactly one year) and milder than development.

## 11 · Reproducibility
Everything in this repository is regenerated by `bash run_all.sh` (≈ 40–60 min on 2 CPU cores, dominated by the 36-configuration grid). Seeds: 42 everywhere. Fold files are the teacher's, never regenerated; library versions are in `requirements.txt` and `results/G7/experiments.csv`."""))
    return c
