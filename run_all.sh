#!/usr/bin/env bash
# Regenerate all supplementary and strict day-ahead analyses, including two exhaustive 36-configuration searches. Runtime depends strongly on CPU and dataset environment.
# Requires data/raw/shared_cleaned_dataset.csv. Every step is deterministic (seed 42).
set -euo pipefail
cd "$(dirname "$0")"
python scripts/01_audit.py                  # protocol steps 1-4  -> Exploratory_*.csv, audit figures
python scripts/02_grid_search.py            # step 9: 36-config grid (resumable: finished tasks are cached)
python scripts/03_select_hyperparameters.py # top-3 + robustness -> hyperparameters.csv
python scripts/04_cross_validation.py       # step 10: all schemes, baselines, permutation importance
python scripts/05_size_curve_and_test.py    # size curve + sealed test period
python scripts/06_ablation.py               # section 8
python scripts/07_statistics.py             # section 7 + stability
python scripts/08_local_explanations.py     # section 6.7.3
python scripts/09_consolidate.py            # standardized CSVs -> results/G7 and results/consolidated
python scripts/10_make_figures.py
python tools/build_notebooks.py             # executes and re-writes notebooks 01-06 with outputs
python scripts/11_strict_day_ahead_reanalysis.py # primary one-day-ahead model (past-only inputs)
python scripts/12_finalize_strict_day_ahead.py  # robustness, statistics, importance stability
python scripts/14_strict_feature_ablation.py   # primary strict-model feature-family ablation
python scripts/15_strict_size_curve_monthly.py # strict-model learning curve and monthly test errors
python tools/build_notebooks.py nb07            # refresh strict notebook after strict outputs are regenerated
python -m pytest -q tests
