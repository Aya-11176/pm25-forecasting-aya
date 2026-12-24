# PM2.5 Forecasting with Gradient Boosting — G7

Reproducible daily PM2.5 forecasting for the course-provided Mediterranean-basin dataset (2016–2026), using the group's assigned model: **Gradient Boosting**. The operational task is **one-day-ahead forecasting**: predict PM2.5 on day *t* using information available no later than day *t−1*.

The repository retains two clearly separated analyses:

1. **Primary: strict one-day-ahead** — 21 past-only/calendar features, with no measurements from the day being predicted. Results are in `results/G7/strict_day_ahead/` and explained in notebook `07_strict_day_ahead_reanalysis.ipynb`.
2. **Supplementary: same-day-covariate sensitivity** — the original 34-feature experiment in `results/G7/` and notebooks 01–06. It assumes same-day meteorological/satellite/pollutant covariates are available, so it is not the operational next-day result. It is retained for comparison and transparency.

## Primary strict one-day-ahead results

| Item | Result |
|---|---:|
| Selected Gradient Boosting parameters | `n_estimators=100`, `learning_rate=0.05`, `max_depth=3` |
| Hyperparameter search | **36 configurations**, exhaustive temporal CV; within the 50-configuration budget |
| Temporal CV RMSE | **9.22 ± 3.20** µg/m³ |
| Spatial CV RMSE | **10.09 ± 1.92** µg/m³ (10 features; no station PM2.5 history) |
| Random CV RMSE | **9.24 ± 2.44** µg/m³ (diagnostic only) |
| Held-out test RMSE | **5.51** µg/m³ (station-cluster bootstrap 95% CI: 4.96–6.14) |
| Held-out test MAE / R² | **3.47 µg/m³ / 0.36** |
| Persistence baseline test RMSE / MAE | 6.40 / 3.75 µg/m³ |
| Test period | 2025-01-01 → 2026-04-06; 9,221 rows from 53 stations |

The strict model beats the persistence baseline on the held-out test set. The temporal fold comparison is directionally consistent; with only five folds, the exact Wilcoxon p-value has limited resolution (minimum 0.0625). Station-level paired comparisons are also reported in `comparisons.csv`, but station-level dependence means they should be treated as supplementary evidence rather than fully independent samples.

**Most important strict features (permutation importance):** PM2.5 lag-1, 7-day PM2.5 maximum, 7-day and 3-day PM2.5 means, then PM2.5 lag-2. This confirms that recent PM2.5 history is the strongest signal when it is legitimately available at forecast time.


### Strict-model ablation and learning curve

The strict 21-feature model was also evaluated with four feature families removed one at a time on the same five temporal folds. Mean RMSE was 9.222 for the full model, 10.253 without PM2.5 history, 9.195 without AOD history, 9.211 without NO2 history, and 9.254 without calendar features. Removing PM2.5 history worsened RMSE in all five folds, but its exact five-fold p-value (0.0625) does not pass Holm correction across the four ablation comparisons; interpret this as a consistent descriptive signal, not a statistically significant result after correction. The other removals changed mean RMSE only slightly.

The strict training-size curve uses 2,330, 5,824, 11,648, 17,471 and 23,295 training rows (10%, 25%, 50%, 75%, 100%). Validation RMSE ranges from 9.463 at 10% to 8.958 at 100%. Monthly held-out test errors are saved in `results/G7/strict_day_ahead/test_monthly.csv` and compared with persistence.

## Supplementary same-day-covariate experiment

The original 34-feature analysis selected the same Gradient Boosting configuration and reported temporal CV RMSE 9.26 ± 3.26 and test RMSE 5.42 (MAE 3.33, R² 0.39). It uses measurements from day *t*, so its slightly lower test error must **not** be presented as a better one-day-ahead forecast. It represents a different setting (same-day estimate / forecast conditional on day-*t* covariates). Full fold-level tables, ablations, baselines, statistics, figures, and notebooks remain available in `results/G7/` and notebooks 01–06.

## Repository layout

```text
src/                 data validation, features, folds, models, evaluation, statistics, plots
scripts/             01–10 supplementary pipeline; 11 strict search/CV/test; 12 strict finalization; 14 ablation; 15 strict learning curve/monthly errors
notebooks/           01–06 supplementary analysis; 07 strict one-day-ahead results
data/raw/            course-provided cleaned CSV (local archive only; excluded from Git)
folds/          teacher-provided temporal, spatial and diagnostic random folds
results/G7/          standardized supplementary outputs and supporting files
results/G7/strict_day_ahead/  primary strict outputs, feature manifest, comparisons and stability
results/consolidated/ standardized supplementary CSV copies
figures/              24 figures, including three strict-model figures
docs/                 decisions, protocol compliance, publishing and hand-off checklists
tests/                 leakage and fold-integrity tests
```

## Quick verification (seconds, not a full experiment)

```bash
python -m compileall -q src scripts tools tests
python -m pytest -q tests
python scripts/01_audit.py
```

## Full reproduction

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
bash run_all.sh
```

The full pipeline includes the supplementary experiments, notebook regeneration, and the strict day-ahead reanalysis; runtime depends strongly on the CPU. The pipeline runs two exhaustive 36-configuration searches and can take a substantial amount of time. To run only the strict primary analysis after installing dependencies and placing the CSV at `data/raw/shared_cleaned_dataset.csv`:

```bash
python scripts/11_strict_day_ahead_reanalysis.py
python scripts/12_finalize_strict_day_ahead.py
python scripts/14_strict_feature_ablation.py
python scripts/15_strict_size_curve_monthly.py
```

Seed 42 is used where supported. Teacher fold files index the CSV by row position, so **do not sort, filter, or reorder the supplied CSV** before running the project.

## Dataset and licensing

Source listed by the course: Kaggle, *Air Quality – Mediterranean Basin (2016–2026)*, by `sarahameziane`. The exact dataset licence and some source-variable units are not documented in the supplied CSV. The raw CSV is included in this local course archive for reproducibility but is excluded from Git by `.gitignore`. Keep the GitHub repository private until redistribution permission is confirmed.

## Limitations

- The dataset has irregular station coverage and a strongly skewed PM2.5 target; rare high-pollution episodes remain difficult to predict.
- Teacher spatial folds separate station IDs, not necessarily nearby geographic locations; the supplementary audit found many close/co-located stations split across folds.
- The strict spatial analysis removes PM2.5 history, as an unseen station has no local target history. Its score is therefore a distinct generalization setting.
- Permutation importance and ranking stability are included; SHAP was not run (optional extension).
- A fresh independent reproduction by another group has not been performed in this environment.
- The dataset licence and exact units/provenance for some satellite/pollutant variables still require confirmation.

## Code licence

The repository's code is MIT-licensed (`LICENSE`). This does not grant redistribution rights for the course dataset.
