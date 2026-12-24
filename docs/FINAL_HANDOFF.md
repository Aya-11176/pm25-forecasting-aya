# Final technical hand-off checklist

## Verified in the current review environment

- [x] Source, scripts, tests, and notebook JSON parse/compile. Notebook JSON/output inspection is not equivalent to executing every notebook from a clean kernel.
- [x] Leakage/fold tests pass (see `python -m pytest -q tests`).
- [x] Dataset audit script runs on the supplied course CSV.
- [x] Teacher fold files have no train/validation row overlap and do not include the sealed test rows. Temporal folds are chronological; the calendar separation is 1, 1, 1, 114, and 1 fully intervening days (the larger gap is inherited from the teacher-provided fold indices).
- [x] Raw course CSV is excluded from Git by `.gitignore`; keep the repository private until its redistribution terms are confirmed.
- [x] Strict 36-configuration hyperparameter search completed: 36 configurations × 5 temporal folds, with 180 saved fold/configuration rows.
- [x] Strict temporal, spatial and diagnostic random CV; held-out test evaluation and persistence comparison completed.
- [x] Strict feature-family ablation completed with paired fold comparisons and Holm correction.
- [x] Strict training-size curve (10–100%) and 16-month held-out test error profile completed.
- [x] Strict outputs, figures, experiment metadata and updated notebook 07 saved under `results/G7/strict_day_ahead/` and `figures/`.

## Steps for the student on their Mac

1. Unzip the project and open Terminal in the `pm25-gradient-boosting` folder.
2. Confirm `data/raw/shared_cleaned_dataset.csv` exists. Do not reorder this CSV: the teacher fold JSON files index its original row order.
3. Create and activate an environment, then install the pinned dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

4. Run the quick verification (this is not the long experiment pipeline):

   ```bash
   python -m compileall -q src scripts tools tests
   python -m pytest -q tests
   python scripts/01_audit.py
   ```

5. Only if a complete independent reproduction is required, run `bash run_all.sh`. This regenerates the supplementary 34-feature analysis and the strict day-ahead analysis, including the strict 36-configuration search, strict feature-family ablation, strict training-size curve, and monthly test errors. The strict analysis can be run separately in this order: `python scripts/11_strict_day_ahead_reanalysis.py`, `python scripts/12_finalize_strict_day_ahead.py`, `python scripts/14_strict_feature_ablation.py`, then `python scripts/15_strict_size_curve_monthly.py`.

## Items requiring someone outside this coding environment

- Ask the instructor to confirm the intended shared cleaned CSV/fold version, since earlier course guidance and the later shared-file delivery were not perfectly consistent.
- Confirm that `G7` is the group identifier to submit; if the instructor assigned a different official ID, update `src/config.py` and output folder names consistently before publishing.
- Confirm the dataset licence and the units/provenance of the satellite and pollutant columns. Do not publish the raw CSV until redistribution is permitted.
- Ask one group member to independently run the quick checks in a fresh environment and verify the strict result files. If the protocol requires a full independent reproduction, have them run `bash run_all.sh` and record the environment and result; this is the remaining external verification, not unfinished implementation work.
- Push the updated project to the existing course GitHub repository (or create one if none exists). The archive contains no Git remote credentials and does not push itself.
- The Part 1 slide deck previously supplied reports different dataset counts/test dates (40,983 rows, 95 stations, test from 2025-04-07) from the current teacher CSV used here (40,393 rows, 80 stations, test from 2025-01-01). The person responsible for the report/presentation must reconcile these numbers with the actual final dataset and results.

## Scope note

This repository is the technical/code deliverable. It does not create or edit the PDF report or PowerPoint presentation.
