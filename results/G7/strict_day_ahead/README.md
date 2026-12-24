# Strict one-day-ahead analysis

This folder contains the primary forecasting analysis for predicting PM2.5 on day *t* using only information available no later than *t-1*. Day-*t* raw meteorological/satellite/pollutant covariates and differences ending on day *t* are excluded. The 21-feature temporal/random model and the 10-feature spatial model (without station PM2.5 history) are defined in `feature_manifest.csv` and the run script.

The earlier 34-feature experiment remains in the parent results folder as a separate same-day-covariate sensitivity/nowcasting analysis; it is not the primary one-day-ahead result.

## Reproduction order

From the repository root:

1. `python scripts/11_strict_day_ahead_reanalysis.py` — protocol-aligned 36-configuration exhaustive temporal-CV search, strict CV, final held-out test, and predictions. The grid is resumable through task-level CSV checkpoints under `parts/grid_cache_36config/`.
2. `python scripts/12_finalize_strict_day_ahead.py` — parameter-neighbour robustness, ranking stability, and paired comparison with persistence.
3. `python scripts/14_strict_feature_ablation.py` — temporal-CV feature-family ablation for the strict 21-feature model, with paired fold comparisons and Holm adjustment.
4. `python scripts/15_strict_size_curve_monthly.py` — strict-model training-size curve and monthly errors on the held-out test predictions.

The independent test period is used only after temporal-CV hyperparameter selection. The strict model's ablation and learning-curve analyses use development/validation folds only. Teacher-provided folds and seed 42 are retained.
