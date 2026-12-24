# Protocol compliance matrix

Teacher's 12-step preprocessing/modelling protocol and the project PDF (sections 3-9) mapped to the repository.
Status: **done** / **partial** / **not done**.

| Protocol step | Requirement | Where | Status |
|---|---|---|---|
| 1 | dimensions, variables/types, IDs, dates, duplicates, date continuity, coordinates | NB01 s1-2, s7; `Exploratory_Data.csv`, `Exploratory_temporal.csv` | done |
| 2 | missing values: count, by station/period, decisions, never impute target | NB01 s5 | done |
| 3 | outliers: IQR, z-score, Isolation Forest; compare; examine; no automatic deletion | NB01 s6; NB06 s3; `outlier_flagged_rows.csv` | done |
| 4 | temporal/spatial consistency, unusual stations/periods | NB01 s7; NB02 | done |
| 5 | target / predictors, exclusion of identifiers, kept for splitting | NB03 s1 | done |
| 6 | chronological split, gap, spatial evaluation, traceability, two schemes not confused | NB03 s5; `fold_verification.csv`; `tests/` | done (shared folds) |
| 7 | imputation parameters from training only; scaling after split; pipeline | NB03 s4 | done |
| 8 | temporal/cyclic features, lags, no future info, justify each | NB02, NB03 s2-3 | done |
| 9 | training and hyper-parameter tuning | NB04; `hyperparameters.csv` | done |
| 10 | final evaluation | NB05 | done |
| 11 | ablation, comparison, statistical tests | NB06 s1-5; `ablation.csv`, `comparisons.csv` | done |
| 12 | explainability (optional) | NB06 s6-8; `feature_importance.csv`, `ranking_stability.csv` | partial: permutation importance yes, **SHAP not run** |

| Project PDF item | Where | Status |
|---|---|---|
| 3.1 mandatory dataset audit (source, units, rows/cols, range, coverage, missing, duplicates, grouping, target leakage, timestamps/coords) | NB01 | done; licence **not** stated in the file |
| 5.1 EDA + `Exploratory_Data.csv` / `Exploratory_temporal.csv` | NB01, NB02, `results/G7/` | done |
| 5.2 ACF/PACF, Ljung-Box, ADF, drift, seasonality, lead-lag | NB02 | done (tests only possible on 17 stations with 30+ consecutive days) |
| 5.3 leakage-free preprocessing | NB03; `tests/test_leakage.py` | done |
| 5.4 temporal / spatial / random CV | NB03, NB05 | done; spatial-cluster extension added |
| 6.1 reproducibility (seed 42, requirements, saved folds) | `requirements.txt`, `run_all.sh`, `experiments.csv` | done |
| 6.3 RMSE primary, MAE, R2, MAPE, mean+-SD, 95% bootstrap CI, timings, model size | `results.csv`, `results/G7/parts/summary_cv.csv`, NB05 | done |
| 6.4.1 / 6.4.2 / 6.4.3 partition robustness, training-size curve, independent future period + monthly RMSE | NB05 | done |
| 6.5 hyper-parameter optimisation (space, strategy, budget, top-3, robustness) | NB04 | done |
| 6.7 explainability + stability (rho > 0.8, top-5 overlap > 60 %) + local cases | NB06 | done (no SHAP) |
| 7 statistics: paired Wilcoxon, Holm, bootstrap CI, permutation, effect size | NB06 s5; `comparisons.csv` | partial: analyses cover the models/variants actually run; five-fold tests have low power and the full prescribed reference-model set is not present |
| 8 ablation (features, preprocessing, validation scheme) | NB06 s1-4; `ablation.csv` | done on our GB model; KNN-imputation variant skipped by the stability rule |
| 9.2 `src/`, README, requirements, Git repo | this repo | done (Git remote/push itself not verified here) |
| 9.3 nine standardized CSV files in `results/BXX-YY/` and `results/consolidated/` | `results/G7/`, `results/consolidated/` | done - **rename `G7` to your official BXX-YY id** |
| 9.1 technical report (10-15 pages, English PDF) | - | **not done** (next step; all tables/figures exist) |
| 9.4 oral presentation | - | **not done** |
| 7.5 another group re-runs the pipeline | - | **not done** (fresh-environment independent reproduction not performed) |

## Primary operational one-day-ahead analysis (updated 2026-12-21)

The original 34-feature experiment above is retained as a supplementary same-day-covariate sensitivity analysis. The primary operational result is the separate strict analysis in `results/G7/strict_day_ahead/`, which excludes all day-t covariates and uses 21 features available no later than t−1.

| Requirement | Evidence | Status |
|---|---|---|
| Strict one-day-ahead feature availability | `scripts/11_strict_day_ahead_reanalysis.py`; `feature_manifest.csv`; test in `tests/test_leakage.py` | done |
| Hyperparameter selection on temporal CV only | 36-setting exhaustive grid; `grid_search_summary.csv`; `hyperparameters.csv`; `selected_config.json` | done |
| Temporal, spatial, diagnostic random CV | `cv_results.csv` (spatial removes PM2.5-history features) | done |
| Independent final test | `test_results.csv`, `test_predictions.csv.gz`, station-cluster bootstrap CI | done |
| Permutation importance and fold-ranking stability | `feature_importance_summary.csv`, `ranking_stability.csv` | done |
| Paired comparison against persistence | `comparisons.csv` (five-fold and station level) | done |
| Strict feature-family ablation | `scripts/14_strict_feature_ablation.py`; `ablation.csv`, `ablation_summary.csv`, `ablation_comparisons.csv` | done |
| Strict training-size curve and monthly test error | `scripts/15_strict_size_curve_monthly.py`; `training_size_curve.csv`, `test_monthly.csv` | done |
| Fresh independent reproduction by another group | Requires another group / fresh environment | not done |
| Dataset licence and some variable units | Must be confirmed from source/uploader or instructor | not done |
