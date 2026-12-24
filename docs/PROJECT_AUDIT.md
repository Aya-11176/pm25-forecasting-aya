# Technical project audit — 2026-12-21

## Dataset and fold integrity

- Supplied CSV: 40,393 rows × 17 columns; 80 station IDs; dates 2016-11-25 through 2026-04-06.
- Target PM2.5: no missing values; no duplicate station-date records were found.
- Dataset split labels: 3,532 training rows, 27,640 validation rows, and 9,221 sealed test rows.
- Test period: 2025-01-01 through 2026-04-06; 53 stations have observations in the test period.
- All 15 teacher-provided fold definitions (5 each: temporal, spatial, random diagnostic) were checked: no train/validation row overlap and no sealed-test rows in development folds. Spatial GroupKFold has no station-ID overlap. The temporal folds are chronological with the configured one-day gap.

## Software checks

- `python -m compileall -q src scripts tools tests`: passed.
- `python -m pytest -q tests`: **6 passed** after the strict analysis scripts were added.
- `bash -n run_all.sh`: passed.
- Notebooks 01–06 retain valid JSON and saved outputs from the existing supplementary pipeline. Notebook 07 was regenerated and executed after the strict results were produced; all 8 code cells have outputs and no saved error outputs. This is not a substitute for an independent reproduction in a fresh environment.
- `scripts/01_audit.py` was executed successfully and regenerated the exploratory audit table.

## Primary operational one-day-ahead model

- Features: 21 inputs available no later than t−1; no day-t meteorological/satellite/pollutant measurements.
- Hyperparameter search: **36 configurations** on the five teacher temporal folds (180 fold/configuration rows); selected 100 estimators, learning rate 0.05, depth 3.
- Temporal CV RMSE: 9.222 ± 3.202 µg/m³.
- Spatial CV RMSE: 10.092 ± 1.919 µg/m³ (10 features; PM2.5 history removed for unseen stations).
- Random diagnostic CV RMSE: 9.239 ± 2.438 µg/m³.
- Test RMSE: 5.515 µg/m³; MAE 3.473; R² 0.362; station-cluster bootstrap 95% RMSE CI 4.960–6.144.
- Persistence test RMSE: 6.403 µg/m³; MAE 3.754; R² 0.140. Station-level paired comparison is supplementary because spatial correlation may make stations non-independent.
- The 36-configuration search selected the same best parameters as the earlier 12-configuration run. This is now confirmed by the full grid, not inferred from the smaller search.

## Strict-model ablation and learning curve

- Five strict feature-set variants were evaluated on the same temporal folds: full 21 features; minus PM2.5 history; minus AOD history; minus NO2 history; minus calendar.
- Mean temporal CV RMSE: 9.222 full; 10.253 without PM2.5 history; 9.195 without AOD history; 9.211 without NO2 history; 9.254 without calendar.
- Removing PM2.5 history worsened RMSE on all five folds. The exact five-fold p-value is 0.0625 and Holm-adjusted p-value is 0.25, so this is a consistent descriptive pattern, not statistically significant after correction.
- Strict training-size curve uses 2,330, 5,824, 11,648, 17,471, and 23,295 training rows (10%, 25%, 50%, 75%, 100%); validation RMSE decreases from 9.463 to 8.958 µg/m³.
- Monthly test errors are reported for 16 months from January 2025 to April 2026 and compared with persistence. These are descriptive summaries of the held-out predictions, not tuning results.

## Supplementary analysis and caveats

- The earlier 34-feature experiment uses same-day covariates and is retained as a different prediction setting, not the primary operational next-day forecast.
- The supplied Part 1 slide deck reports different dataset dimensions and test start date from the current teacher-provided CSV; the report/presentation owner must reconcile this.
- Dataset licence and exact units/provenance for some predictors remain unconfirmed. The CSV is excluded from Git by `.gitignore`; keep the repository private until redistribution permission is established.
- A fresh independent reproduction by another group has not been performed; an independent verification run is still recommended.
- SHAP is not included; permutation importance and ranking stability are included.

## Scope

This audit covers the technical repository only. The PDF report and PowerPoint are intentionally not generated or edited.
