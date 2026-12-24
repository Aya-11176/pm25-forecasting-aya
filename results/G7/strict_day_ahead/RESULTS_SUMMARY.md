# Strict one-day-ahead results (G7 / Gradient Boosting)

- Primary input set: 21 features available no later than t-1; no same-day covariates.
- Hyperparameter search: 36 configurations, selected {'n_estimators': 100, 'learning_rate': 0.05, 'max_depth': 3}.
- Temporal CV RMSE: 9.222 ± 3.201 µg/m³ (5 teacher-provided folds).
- Held-out test RMSE: 5.515 µg/m³; MAE 3.473; R² 0.362.
- Station-cluster bootstrap 95% RMSE CI: 4.960–6.144 µg/m³.
- Persistence baseline test RMSE: 6.403 µg/m³; MAE 3.754; R² 0.140.
- The full 34-feature experiment in the parent results folder is retained as a separate same-day-covariate sensitivity analysis, not the operational day-ahead result.

Interpret the test set once only. The independent test period is 2025-01-01 through 2026-04-06, with 9,221 rows across 53 stations.




## Strict feature-family ablation

- Five variants were evaluated on the same five temporal folds. Full strict21 mean RMSE: 9.222 µg/m³.
- Removing PM2.5 history increased mean RMSE to 10.253 µg/m³; the exact five-fold p-value is 0.0625 and Holm-adjusted p-value is 0.25, so this is descriptive rather than statistically significant after correction.
- AOD-history, NO2-history and calendar removals changed mean RMSE only slightly; see `ablation_summary.csv` and `ablation_comparisons.csv`.

## Training-size curve and monthly errors

- Training-size fractions: 10%, 25%, 50%, 75%, and 100%; validation RMSE ranges from 9.463 to 8.958 µg/m³.
- Monthly held-out test errors are reported for 16 months in `test_monthly.csv`; they are descriptive and were not used for tuning.
