from nb_common import *

def cells():
    d = data_table(); v = lambda s, i, m, f=None: val(d, s, i, m, f)
    c = []
    c.append(("md", """# 03 · Features, leakage control, preprocessing pipeline and validation folds

**Protocol steps 5, 6, 7, 8.** Define target and predictors, exclude what must not be a predictor, split the data correctly, fit all learned preprocessing *inside* each training fold, and build justified lag/rolling/calendar features that use only past information.

### The one idea behind this whole notebook: *data leakage*
Leakage = the model sees, during training or tuning, information it would **not** have when it really makes a prediction. It produces beautiful validation scores and a useless model. Four doors through which it enters, and the lock we put on each:

| Door | Example | Our lock |
|---|---|---|
| Future in the features | a "rolling mean" that includes today's PM2.5 | every PM2.5-derived feature is shifted ≥ 1 day; **proven by a test** (section 3) |
| Future in the split | random shuffling puts 2024 rows in training to predict 2023 | shared **chronological** folds, validation strictly after training |
| Statistics from the validation rows | imputing with the *global* median | imputer **fitted on the training fold only**, inside a `Pipeline` |
| Identity shortcut | `station_id` / lat-lon let the model memorise stations | excluded from predictors |"""))
    c.append(("code", SETUP))
    c.append(("md", "## 1 · Target and predictors  *(protocol 5.1 – 5.4)*"))
    c.append(("code", """role = pd.DataFrame([
    ("target", "daily PM2.5, ug/m3", "TARGET"),
    ("temperature_celsius, pressure_mb, wind_u, wind_v, wind_speed", "meteorology (same day)", "predictors"),
    ("AOD", "aerosol optical depth (same day)", "predictor"),
    ("NO2, CO, O3", "Sentinel-5P (same day, ~6% missing)", "predictors"),
    ("doy_sin, doy_cos, is_weekend", "calendar", "predictors (engineered)"),
    ("pm25_* (11 columns)", "history of the target, strictly <= t-1", "predictors (engineered)"),
    ("aod_*, no2_*, temp_diff1, pressure_diff1, days_since_high_aod", "history/changes of covariates", "predictors (engineered)"),
    ("id", "station", "EXCLUDED as predictor - used for grouping/analysis"),
    ("latitude, longitude", "position", "EXCLUDED as predictors - used for maps/spatial CV"),
    ("sensor_name, row_id, fold, set", "names, bookkeeping from the course team", "EXCLUDED"),
], columns=["column(s)", "meaning", "role"])
role"""))
    c.append(("md", """**Why `latitude`/`longitude` are out.** The protocol allows them "if their relevance is justified", but it also requires that *IDs and coordinates are excluded in the spatial-generalisation experiment*. Since there are exactly 80 distinct coordinate pairs for 80 ids, the coordinates are an *id in disguise*. To keep every validation scheme comparable we exclude them everywhere. The model learns *atmospheric relationships*, not "station 27 is polluted".

**Forecast scenario stated explicitly.** We predict PM2.5 on day *t* from (a) **past PM2.5 up to *t−1*** and (b) satellite/meteorological values of day *t* as supplied in the dataset. (a) is the leakage-critical part and is strictly enforced. (b) means this is a *day-ahead estimate that assumes day-t covariates are available* — in operations only weather forecasts would be. We therefore also report a **strict day-ahead variant with all same-day covariates removed** in the ablation (notebook 06)."""))
    c.append(("md", "## 2 · The 34 candidate features and why each exists  *(protocol 8)*"))
    c.append(("code", """X = F.build_features(df)
just = F.FEATURE_JUSTIFICATION
rows = []
for col in X.columns:
    fam = [k for k in ["AOD", "NO2_CO_O3", "Meteorology", "Calendar", "PM25_history"] if col in C.FAMILIES[k]]
    rows.append({"feature": col, "family": fam[0] if fam else "-", "missing %": 100 * X[col].isna().mean(),
                 "why": just.get(col, "raw column from the dataset")})
feat = pd.DataFrame(rows); print(len(X.columns), "candidate features")
feat.round(1)"""))
    c.append(("md", f"""**Reading the table.**
* *Missing %* for the lag features (≈ 33–40 %) is **not a bug**: a lag exists only if that station was observed on that calendar day (section 7 of notebook 01).
* `pm25_roll3_mean` etc. look at the **calendar window [t−3, t−1]** and average whatever days were observed inside it (so it is available far more often than a single lag: only ≈ 10 % missing).
* `days_since_high_aod` uses a **fixed, a-priori threshold (AOD > 0.3)** — not a number learned from data — so no information can leak through it. It is capped at 90 days.
* Every feature is **past-only**; the next section proves it."""))
    c.append(("md", """## 3 · Proof that the features cannot see the future  *(leakage test)*

**Test 1 – future invariance.** Take a cut-off date *D*. Delete **every row after *D*** and rebuild the features. If the features of the rows on or before *D* are **identical** to those built from the full data, then no feature depended on anything later than *D* ✅.

**Test 2 – today's target is invisible.** Overwrite the *target* of a chosen row with garbage and rebuild: the features of **that row** must not change (only later rows may)."""))
    c.append(("code", """rng = np.random.default_rng(0)
ok = True
for D in ["2018-06-30", "2021-03-15", "2023-08-01"]:
    cut = df[df.date <= D]
    Xc = F.build_features(cut.reset_index(drop=True).assign(row_id=cut.row_id.to_numpy())).sort_index()
    Xf = X.loc[Xc.index]
    same = np.allclose(Xc.to_numpy(float), Xf.to_numpy(float), equal_nan=True)
    ok &= same
    print(f"cut-off {D}: {len(cut):6,} rows kept -> features of those rows identical to the full-data build: {same}")
# test 2
ix = int(rng.choice(df.index[df.date > "2020-01-01"]))
corrupt = df.copy(); corrupt.loc[ix, "target"] = 9999.0
Xk = F.build_features(corrupt)
print(f"\\nrow {ix} (station {df.loc[ix, 'sensor_name']}, {df.loc[ix, 'date'].date()}): features unchanged when ITS OWN target is overwritten:",
      np.allclose(Xk.loc[ix].to_numpy(float), X.loc[ix].to_numpy(float), equal_nan=True))
later = df[(df.id == df.loc[ix, "id"]) & (df.date > df.loc[ix, "date"]) & (df.date <= df.loc[ix, "date"] + pd.Timedelta(days=7))].index
print("rows of the same station in the next 7 days whose features DO change (expected - they legitimately use it as history):",
      int((~np.isclose(Xk.loc[later].to_numpy(float), X.loc[later].to_numpy(float), equal_nan=True).all(axis=1)).sum()), "of", len(later))
assert ok, "leakage test failed" """))
    c.append(("md", """**Interpretation.** Both tests pass: the features of any row depend only on its station's past (and on same-day covariates), and the target value of a row influences *later* rows only, as it should in a real forecast. The same checks live in `tests/test_leakage.py` and can be run with `pytest`."""))
    c.append(("md", "## 4 · Learned preprocessing lives inside the training fold  *(protocol 7)*\n\n**What is learned from data?** (1) the **median** used to impute each column, (2) which columns get a **missing-indicator**. Both are fitted by `SimpleImputer(strategy='median', add_indicator=True)` as the first step of a scikit-learn `Pipeline`, so scikit-learn re-fits them on each training fold and only *applies* them to validation/test rows. Below, the NO₂ median learned in each temporal fold — different, because each fold's training period is different."))
    c.append(("code", """folds = S.load_folds("temporal")
cols = E.feature_columns("full34")
med = pd.DataFrame({f"fold {k}": X.iloc[tr][cols].median() for k, (tr, va) in enumerate(folds)}).loc[["NO2", "CO", "O3", "pm25_lag1", "AOD"]]
med.assign(global_median_DO_NOT_USE=X[cols].median().loc[med.index])"""))
    c.append(("code", """m = M.make_gb_pipeline(C.STARTING_CONFIG)
tr, va = folds[0]
m.fit(X.iloc[tr][cols], df.target.iloc[tr])
names = m.named_steps["imputer"].get_feature_names_out(cols)
print(f"{len(cols)} input features -> {len(names)} model inputs after imputation (+{len(names) - len(cols)} missing-indicator columns)")
print("indicator columns:", [n for n in names if n.startswith("missingindicator")][:6], "...")
print("\\nPipeline:"); print(m)"""))
    c.append(("md", """**Scaling.** Gradient Boosting uses *threshold splits* (`x < 3.2?`), which are unchanged by stretching a variable, so **no scaler is used** for it (protocol 5.3.2). The ElasticNet reference baseline *does* include a `StandardScaler`, fitted on the training fold only, inside its own pipeline.

**Feature selection.** None is performed (no filter/wrapper/embedded selection), so nothing can be selected using the full dataset or test labels. Importance is *measured afterwards* (notebook 06) and feature families are tested by ablation instead."""))
    c.append(("md", "## 5 · Data splits  *(protocol step 6 and 5.4)*"))
    c.append(("code", """fv = S.verify_folds(df)
fv[["scheme", "fold", "n_train", "n_val", "train_start", "train_end", "val_start", "val_end", "gap_days", "n_train_stations", "n_val_stations", "stations_shared", "overlap_rows", "uses_test_rows"]]"""))
    c.append(("code", """PL.folds_timeline(df, {s: S.load_folds(s) for s in S.SCHEMES})"""))
    c.append(("md", """### The three validation schemes in plain language

| Scheme | File | Answers the question | Status |
|---|---|---|---|
| **Temporal CV** – `TimeSeriesSplit`, 5 expanding folds, 1-day gap | `folds_temporal.json` | *Can the model predict **future** days from past ones?* | **mandatory**, used to choose hyper-parameters |
| **Spatial CV** – `GroupKFold` by station, 5 folds, 14–15 stations held out | `folds_spatial.json` | *Can the model work at a station it **never saw**?* | mandatory; PM2.5-history features are removed (a new location has no PM2.5 history) |
| **Random CV** – shuffled K-fold, seed 42 | `folds_standard.json` | *How optimistic would a careless random split be?* | **diagnostic only**; never used to choose a model |

All three are used **separately** (never combined), as the protocol requires. The shared files are loaded as-is and verified, never regenerated.

**Verified properties (table above):**
* no row appears in both the training and validation part of any fold (`overlap_rows = 0`);
* **no fold touches the test period** (`uses_test_rows = False`), the 2025-01-01 → 2026-04-06 data stay sealed until the very last evaluation;
* temporal validation always starts **after** the training period (gap 2 days; 115 days in fold 3 because the dataset itself has a 113-day network-wide hole);
* spatial folds share **0 stations** between training and validation; random folds share almost all stations (they are *interpolation* tests).

**Two things worth knowing.**
1. The temporal folds are *expanding windows*: fold 0 trains on only 3,531 rows (19 stations), fold 4 on 23,295 rows (63 stations). Early folds are therefore **much harder and noisier** than later ones; averages over folds mix different difficulty levels.
2. Co-located stations can sit in different spatial folds (notebook 01, section 7) → the shared spatial CV is a bit optimistic; we add a geographic-block extension in notebook 05."""))
    c.append(("md", """## 6 · Decisions taken in this notebook

| # | Decision | Reason |
|---|---|---|
| 1 | 34 candidate features, all past-only for PM2.5-derived columns | leakage tests pass |
| 2 | `id`, coordinates, names, `row_id`, `fold`, `set` are not predictors | identity shortcut / bookkeeping |
| 3 | Median imputation + indicators fitted per training fold inside a `Pipeline` | protocol 5.3.1 / 7 |
| 4 | No scaling and no feature selection for Gradient Boosting | trees are scale-invariant; avoids selection leakage |
| 5 | Shared folds used as-is, verified | comparability between groups |
| 6 | Spatial CV uses a **23-feature history-free set** | a new station has no PM2.5 history |
| 7 | Random CV is diagnostic only | protocol 5.4 |
| 8 | Test period sealed | protocol 5.3 |

➡️ Next: **04_model_and_hyperparameter_tuning**."""))
    return c
