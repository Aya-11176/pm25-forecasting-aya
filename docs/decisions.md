# Decision log

Every non-obvious choice, with the reason and where the evidence is. (Notebook numbers in brackets.)

| # | Decision | Reason / evidence |
|---|---|---|
| D1 | Use the course **shared cleaned dataset and shared folds** | teacher's instruction; comparability between groups. The protocol text says groups may use their own cleaned set; the shared files were supplied as the common basis (confirm with the teacher if unsure) |
| D2 | Re-audit every protocol rule, remove 0 rows | no duplicates, no PM2.5 <= 0 / >= 500, no missing target [01] |
| D3 | `id`, coordinates, name, `row_id`, `fold`, `set` never predictors | identity shortcut / bookkeeping [03] |
| D4 | Keep all extreme values | half are regional episodes, rest cannot be proven errors; effect measured in ablation [01, 06] |
| D5 | Median imputation + missing-indicator, fitted inside each training fold | protocol 5.3.1 [03] |
| D6 | KNN imputation not run | NO2/CO/O3 correlation structure unstable across training folds (max difference 0.17 > 0.10 pre-set threshold) [06] |
| D7 | No scaling / no feature selection for Gradient Boosting | trees are scale-invariant; avoids selection leakage |
| D8 | 34 candidate features; PM2.5-derived ones strictly past-only on a per-station calendar, never bridging gaps | leakage tests [03], `tests/test_leakage.py` |
| D9 | `days_since_high_aod` uses a fixed threshold (0.3), not learned | cannot leak |
| D10 | Supplementary spatial CV uses 23 history-free features; the strict day-ahead spatial analysis uses 10 history-free features | a new location has no PM2.5 history; strict analysis also removes all day-t covariates |
| D11 | Hyper-parameters tuned on temporal CV only, exhaustive 36-config grid (<= 50) | protocol 6.5 [04] |
| D12 | Rank-1 = 100 trees, lr 0.05, depth 3 | lowest mean temporal RMSE (9.262); rank 2 equivalent |
| D13 | MAPE only where observed PM2.5 >= 1 ug/m3 | min observed value 0.007 makes MAPE explode |
| D14 | Station-cluster bootstrap for pooled RMSE CIs | rows of a station are dependent |
| D15 | Station-level paired tests added next to fold-level tests | n=5 folds cannot reach p<0.05 (minimum exact p = 0.0625) |
| D16 | Ablation run on our own GB model | the protocol's reference list does not include GB |
| D17 | Spatial-cluster CV added as an extension | 22 of 27 close station pairs fall in different shared spatial folds [01] |
| D18 | Training-size curve uses the most recent p% of the pre-validation history, fixed validation block | keeps the validation block constant and avoids confounding size with staleness |
| D19 | Test period = 2025-01-01 -> 2026-04-06 (15 months), used once | sealed until the end |
| D20 | SHAP not run | `shap` not installed in the build environment; permutation importance is the mandatory method |


## Additional verification (2026-12-20)

| # | Decision / check | Evidence |
|---|---|---|
| D21 | Historical decision (superseded by D24): the `full34` experiment was initially treated as primary while a strict day-ahead check was being developed. | Do not use this earlier decision for the final interpretation. The strict 21-feature analysis is now primary and includes its own bootstrap CI and saved result tables. |
| D22 | Fix pandas 3 datetime handling in `days_since_high_aod`. | Convert the previous-high-AOD series explicitly to datetime before subtracting; current verification passes all 6 tests. |
| D23 | Clarify spatial CV interpretation. | Shared GroupKFold guarantees station-ID separation, not geographic separation; the audit found 22 of 27 close/co-located pairs split across different folds. Use the blocked-cluster extension as a harder supplementary diagnostic, not as a replacement for the teacher folds. |

| D24 | Make the 21-feature, past-only model the primary operational one-day-ahead result; retain the 34-feature same-day-covariate model only as a supplementary sensitivity/nowcasting scenario. | The Part 1 task definition says inputs must be available by t−1. Same-day measurements are not available for a true next-day forecast. Strict features are produced by dropping all `SAME_DAY_COVARIATES` from the engineered candidate set. |
| D25 | Re-tune the strict feature set independently using a 12-configuration exhaustive grid. | 12 configurations are within the protocol's maximum 50-evaluation budget; temporal folds only are used for selection. Selected parameters: 100 trees, learning rate 0.05, max depth 3. |
| D26 | Report strict day-ahead test RMSE 5.515, MAE 3.473, R² 0.362, with station-cluster bootstrap 95% RMSE CI 4.960–6.144. | `results/G7/strict_day_ahead/test_results.csv`; 9,221 test rows from 53 stations, held-out period 2025-01-01 to 2026-04-06. |
| D27 | Preserve the original 34-feature results as a separate scenario, not the primary next-day result. | They use day-t covariates; their lower test RMSE is not directly comparable to the operational strict forecast because feature availability differs. |


| D28 | Keep the teacher-provided temporal folds unchanged; verify their calendar separation explicitly. | The first validation date is after the last training date in all five folds. The observed last-train to first-validation date differences are 2, 2, 2, 115, and 2 calendar days (therefore 1, 1, 1, 114, and 1 fully intervening calendar days). The unusually large fourth gap is inherited from the supplied fold indices; it is not a train/validation overlap. The fold files were not regenerated. |


| D29 | Expand the primary strict day-ahead hyperparameter search from 12 to the full 36 configurations in the declared search space; add strict-model feature-family ablation, training-size curve, and monthly held-out-test error analysis. | The earlier 12-configuration run is superseded for the primary model. The full 36-configuration temporal-CV search selected 100 trees, learning rate 0.05, depth 3 (mean RMSE 9.2219). The 34-feature same-day-covariate experiment remains separately labelled and is not substituted for the strict day-ahead model. |
