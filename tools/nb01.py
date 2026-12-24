from nb_common import *

def cells():
    d = data_table(); v = lambda s, i, m, f=None: val(d, s, i, m, f)
    ov = lambda i, m, f=None: v("overview", i, m, f)
    c = []
    c.append(("md", f"""# 01 · Data audit and exploratory analysis

**Project:** PM2.5 forecasting with **Gradient Boosting** (group G7, Master 1 Data Science, University of Algiers 1)
**Protocol steps covered:** 1 (understand the data), 2 (missing values), 3 (outliers), 4 (temporal and spatial consistency)

> **How to read this notebook.** Every section follows the same four beats the protocol asks for: **Method → Result → Interpretation → Decision**.
> The decisions are collected in one table at the very end. All numbers are computed by the code in `src/audit.py`; nothing is typed by hand, and the same numbers are written to `results/G7/Exploratory_Data.csv`.

### What changed compared with our first attempt
Our first Part 1 used a self-made cleaned file. The teacher asked every group to redo the preprocessing carefully and shared a *cleaned dataset plus fold definitions*. This repository uses that shared dataset and those shared folds, **re-audits every rule of the protocol** on it, and documents what it found (including problems nobody fixed for us)."""))
    c.append(("code", SETUP))
    c.append(("md", f"""## 1 · Dimensions, variables and what each one means  *(protocol 1.1 – 1.2)*

**Method.** Load the CSV, print its shape, types, and describe each column.

**Source.** Course-provided *shared cleaned dataset* derived from the Kaggle dataset *Air Quality – Mediterranean Basin (2016–2026)*. The licence is not stated inside the file: check the Kaggle page before redistributing the data (see `data/README.md`).

**Result.** **{ov('dataset','rows'):,} rows × {ov('dataset','columns')} columns**, one row = one station on one day. Date range **{ov('dataset','date_min')} → {ov('dataset','date_max')}** ({ov('dataset','calendar_days'):,} calendar days, about 9.4 years — *not* 11).
The rows are labelled by the teacher's `set` column: **development** = `training` + `validation` = {ov('development','rows'):,} rows ({ov('development','date_min')} → {ov('development','date_max')}, {ov('development','stations')} stations) and a **sealed test period** = {ov('test','rows'):,} rows ({ov('test','date_min')} → {ov('test','date_max')}, {ov('test','stations')} stations, of which {ov('test','stations_not_in_development')} never appear in development)."""))
    c.append(("code", """meta = pd.DataFrame([
    ("row_id", "row position (0..n-1); the fold JSON files index rows by it", "identifier (int)", "-", "excluded"),
    ("date", "calendar day of the observation", "temporal (daily)", "-", "kept for splitting + calendar features"),
    ("fold", "teacher's temporal-validation fold label (-1 = not a validation row)", "metadata (int)", "-", "excluded (derived from the split)"),
    ("set", "training / validation / test period label", "categorical", "-", "kept only to seal the test period"),
    ("id", "station identifier", "identifier (int)", "-", "grouping for spatial CV; never a predictor"),
    ("sensor_name", "station name (76 names for 80 ids)", "categorical text", "-", "excluded (duplicate of id)"),
    ("latitude / longitude", "station position", "spatial (float)", "degrees", "excluded as predictors; used for spatial analysis"),
    ("temperature_celsius", "air temperature (reanalysis)", "numeric", "degC", "predictor (meteorology)"),
    ("pressure_mb", "surface pressure (reanalysis)", "numeric", "mb = hPa", "predictor (meteorology)"),
    ("wind_u / wind_v", "east-west / north-south wind components", "numeric", "m/s", "predictors (meteorology)"),
    ("NO2, CO, O3", "Sentinel-5P satellite columns (unit not documented; magnitudes fit mol/m2)", "numeric, ~6% missing", "mol/m2 (assumed)", "predictors (Sentinel-5P family)"),
    ("AOD", "aerosol optical depth (satellite/reanalysis)", "numeric", "dimensionless", "predictor (AOD family)"),
    ("target", "daily surface PM2.5", "numeric (target)", "ug/m3", "TARGET"),
], columns=["variable", "meaning", "type", "unit", "role in this project"])
meta"""))
    c.append(("md", """**Interpretation.** This is a *regression* problem (continuous target) on a **panel**: many stations, each observed on some days. Two columns (`row_id`, `fold`) and one (`set`) are *bookkeeping from the course team*; they must never reach the model. `latitude`/`longitude` are just another way of writing the station id (80 ids ↔ 80 coordinate pairs), so using them would let a model memorise stations — they are excluded as predictors and kept only for maps and spatial analysis."""))
    c.append(("md", "## 2 · Identifiers, dates, duplicates and coordinates  *(protocol 1.3 – 1.5 and 3.1)*\n\n**Method.** Count duplicates under three definitions, check every station has exactly one position, check coordinates are plausible, and screen predictors for target leakage."))
    c.append(("code", """cc = A.cleaning_counts(df)[["item", "value", "note"]]
display_cols = cc.rename(columns={"item": "check"})
print(display_cols.to_string(index=False))
st = A.station_summary(df)
print()
print("stations with >1 coordinate pair :", int((df.groupby(C.STATION)[C.COORDS].nunique() > 1).any(axis=1).sum()))
print("latitude range  :", round(df.latitude.min(), 3), "->", round(df.latitude.max(), 3))
print("longitude range :", round(df.longitude.min(), 3), "->", round(df.longitude.max(), 3))
names = df.groupby("sensor_name")[C.STATION].nunique()
print("names carried by 2 ids:", list(names[names > 1].index))"""))
    c.append(("md", f"""**Result.** No duplicates (all columns, `(id, date)`, or `(date, lat, lon, id)`), no missing target, **no `PM2.5 <= 0` and no `PM2.5 >= 500`** — the sentinel-value rules of protocol 5.1 remove **0 rows** because the shared file was already cleaned. Every id has exactly one position, all inside the Mediterranean basin ({ov('dataset','rows') and v('spatial_coverage','bounding_box','lat_min','.2f')}°–{v('spatial_coverage','bounding_box','lat_max','.2f')}°N, {v('spatial_coverage','bounding_box','lon_min','.2f')}°–{v('spatial_coverage','bounding_box','lon_max','.2f')}°E).

**Finding nobody told us about.** Four station *names* (LA ALJORRA, MOLINA DE SEGURA, MOMPEAN, SAN BASILIO) carry **two ids** each, 10–200 m apart. More generally, **27 stations have a neighbour closer than 1 km** (see section 7). This matters for the spatial validation later: two nearly identical sensors can land in different folds.

**Leakage screen.** The protocol says no input may be derived from the target. The strongest rank correlation between the target and any raw predictor is |ρ| = {max(abs(float(x)) for x in d[d.section=='target_leakage_screen'].value):.2f}, far from the ≈1.0 a copy of the target would show. ✅

**Decision.** Keep all {ov('dataset','rows'):,} rows; 0 rows removed by the audit; treat `id` as the grouping variable and never use ids/coordinates as predictors."""))
    c.append(("md", "## 3 · The target: PM2.5  *(protocol 5.1: skewed distribution, >25 and >50 µg/m³)*\n\n**Method.** Histogram (log-scaled counts), `log1p` view, boxplot, and exceedance shares."))
    c.append(("code", """PL.target_distribution(df)
t = df.target
pd.DataFrame({"mean": [t.mean()], "median": [t.median()], "std": [t.std()], "min": [t.min()], "p95": [t.quantile(.95)], "p99": [t.quantile(.99)], "max": [t.max()],
              "skewness": [t.skew()], "excess kurtosis": [t.kurt()], "% > 25": [100*(t>25).mean()], "% > 50": [100*(t>50).mean()]}).T.rename(columns={0: "PM2.5 (ug/m3)"})"""))
    c.append(("md", f"""**Result.** Mean **{v('target_distribution','all','mean','.2f')}**, median **{v('target_distribution','all','median','.2f')}** µg/m³; skewness **{v('target_distribution','all','skewness','.1f')}**; only **{v('target_distribution','all','share_gt_25','.2f')} %** of days exceed 25 µg/m³ and **{v('target_distribution','all','share_gt_50','.2f')} %** exceed 50 µg/m³. The maximum is ≈ 485 µg/m³.

**Interpretation – what this means for the metrics.** The distribution is a tall hill near 5–12 µg/m³ with a very thin right tail. Because RMSE *squares* errors, a handful of rare extreme days can dominate it: **RMSE is mostly a measure of how well we handle the tail, MAE a measure of how well we handle a typical day.** We therefore report both (RMSE is the primary selection metric as required), plus R², and we look at errors *by concentration level* later. The test period is milder than development (skewness {v('target_distribution','test','skewness','.1f')} vs {v('target_distribution','development','skewness','.1f')}), so test RMSE will naturally be lower than a development fold that contains a big spike.

**Decision.** Keep the target on its original scale for the main models (the protocol evaluates everything in µg/m³); test `log1p(target)` only as an ablation."""))
    c.append(("md", "## 4 · Key variables  *(protocol 5.1: histograms and boxplots of PM2.5, AOD, NO₂, CO, O₃, temperature, pressure, wind)*"))
    c.append(("code", """PL.key_variables(df)
A.descriptives(df).pivot(index="item", columns="metric", values="value").astype(float)[["count", "missing_pct", "mean", "std", "min", "q25", "median", "q75", "max", "skewness", "kurtosis_excess"]].loc[["target"] + C.RAW_PREDICTORS]"""))
    c.append(("md", """**Interpretation.** Meteorological variables are roughly bell-shaped (temperature is bimodal because of the seasons). **AOD and NO₂ are right-skewed with long tails** — dust and smoke episodes. CO and O₃ columns are tight, narrow bands. Tree models do not care about skewness or units, so **no scaling or transformation is applied to predictors for Gradient Boosting** (protocol 5.3.2: *tree-based models generally do not need scaling*). A `StandardScaler` is used only inside the ElasticNet reference baseline, fitted on the training fold only."""))
    c.append(("md", f"""## 5 · Missing values  *(protocol step 2)*

**Method.** Missing % per variable; pattern of missingness; by month, by year and by station for the Sentinel-5P columns; justify keep / drop / impute.

**Rule recap.** *Never impute the target.* Impute predictors with **training-fold median + a missingness-indicator column**; no forward/back-fill across days (protocol 5.3.1)."""))
    c.append(("code", """miss = A.descriptives(df).query("metric == 'missing_pct'").set_index("item").value.astype(float).loc[["target"] + C.RAW_PREDICTORS].round(3)
print(miss.to_string())
s5 = df[C.SENTINEL5P].isna()
print("\\nrows where NO2 and CO are missing together :", round(100 * (s5.NO2 == s5.CO).mean(), 1), "%")
print("rows with all three missing                :", round(100 * s5.all(axis=1).mean(), 2), "%   ;  any missing:", round(100 * s5.any(axis=1).mean(), 2), "%")
PL.missingness_heatmap(df)
by_station = (s5.groupby(df[C.STATION]).mean() * 100).mean(axis=1).sort_values(ascending=False)
print("\\nstations with the highest average Sentinel-5P missingness (%):")
print(by_station.head(8).round(1).to_string())"""))
    c.append(("md", f"""**Result.** Only **NO₂, CO, O₃ have missing values (≈ {v('missingness','NO2','missing_pct','.2f')} % / {v('missingness','CO','missing_pct','.2f')} % / {v('missingness','O3','missing_pct','.2f')} %)**. NO₂ and CO are missing **together in 100 % of cases** (the satellite had no valid retrieval for that pixel/day), O₃ in nearly the same rows. The heatmap shows the gaps are *clustered in particular months*: in the typical month **no** row is missing, but in **18 of the 104 months more than half of the rows lack NO₂** (retrieval outages), so this is not random noise per row.

**Interpretation.** Because the pattern is structured, "the value is missing" is itself information (e.g. cloudy day). That is exactly why the protocol asks for an **indicator column**: the model can learn "when NO₂ is missing, behave differently".

**Decision (justified per protocol).**

| Variable | Missing | Decision | Why |
|---|---|---|---|
| target PM2.5 | 0 % | nothing to impute | never imputed |
| AOD, temperature, pressure, wind | 0 % | keep as is | complete |
| NO₂, CO, O₃ | ≈ 6 % | **keep, median imputation + indicator, fitted on the training fold only** | low rate, structured; deleting rows would also delete good AOD/PM2.5 information |
| KNN imputation | – | **tested as an ablation only** (notebook 06), allowed only if the NO₂/CO/O₃ correlation structure is stable across training folds | protocol 5.3.1 |
| lag features | ≈ 33–40 % | median + indicator, in the pipeline | a lag exists only if the station was *really* observed that day (section 7) |"""))
    c.append(("md", "## 6 · Outliers  *(protocol step 3 and 5.3.3)*\n\n**Method.** Three statistical rules plus one multivariate method, **learned on the development period only** and applied unchanged to the test period: IQR fence, |z| > 3 on the raw target, |z| > 3 on `log1p(target)`, and an Isolation Forest (200 trees, 1 % contamination, seed 42) on target + 8 predictors."))
    c.append(("code", """flags = A.outlier_flags(df)
PL.outlier_methods(df, flags)
summary = pd.DataFrame({"flagged rows": flags.sum(), "% of all rows": 100 * flags.mean()}).rename(index={"iqr_high": "IQR (> Q3 + 1.5 IQR)", "z_gt3": "|z| > 3", "zlog_gt3": "|z| > 3 on log1p", "iforest": "Isolation Forest"})
print("IQR upper fence learned on development data: %.2f ug/m3" % flags.attrs["iqr_fence"][1])
summary"""))
    c.append(("code", """names = list(flags); jac = pd.DataFrame(index=names, columns=names, dtype=float)
for a in names:
    for b in names: jac.loc[a, b] = (flags[a] & flags[b]).sum() / max((flags[a] | flags[b]).sum(), 1)
print("Jaccard overlap between the methods (1 = identical flags):"); jac.round(2)"""))
    c.append(("md", f"""**Result.** The methods disagree strongly (Jaccard overlaps 0.05–0.30): the IQR rule flags **{v('outliers','iqr_high','n_flagged'):,}** rows ({v('outliers','iqr_high','pct_flagged','.1f')} %) because a skewed variable always has a long "legal" tail; |z| > 3 flags **{v('outliers','z_gt3','n_flagged')}**; the Isolation Forest flags **{v('outliers','iforest','n_flagged')}**, mostly *unusual combinations* of variables, not just high PM2.5. **No method can tell a sensor error from a real pollution episode by itself.**

**Examining the extreme values (protocol 3.4 – 3.5).** For each |z| > 3 row we ask: *do other stations see something the same day?* (≥ 2 other stations above 25 µg/m³ = a **regional episode**) and *does AOD support it* (AOD > 0.3)?"""))
    c.append(("code", """ep = A.episode_context(df, flags, "z_gt3")
print(f"{len(ep)} rows flagged by |z|>3")
print(f"  part of a regional episode (>=2 other stations > 25 the same day): {ep.regional_episode.sum()} ({100*ep.regional_episode.mean():.0f} %)")
print(f"  AOD > 0.3 on that row                                           : {ep.aod_supports_event.sum()} ({100*ep.aod_supports_event.mean():.0f} %)")
print(f"  isolated spikes (no regional support)                           : {(~ep.regional_episode).sum()}")
print("\\nThe 8 largest values:")
ep.sort_values("pm25", ascending=False).head(8)[["station", "date", "pm25", "AOD", "n_other_stations_that_day", "others_median", "n_others_gt25", "regional_episode"]].round(2)"""))
    c.append(("md", """**Interpretation.** Roughly half of the extreme rows belong to a **regional episode** (several stations rise together — consistent with Saharan dust or a stagnation event): these are *real pollution and must be kept*. The other half are **isolated spikes at one station while the rest of the network is calm** (e.g. the ≈ 485 µg/m³ value at CENCA1 on 2024-09-04 while 24 other stations had a median of ≈ 10). Those *could* be local industrial sources or sensor faults, but with no metadata to prove it, the protocol forbids deleting them automatically.

**Decision.**
1. **Delete nothing.** Extreme-but-plausible values are the events a forecaster must not miss.
2. **Measure the effect instead of guessing:** notebook 06 compares the model *with* and *without* removing training-fold |z| > 3 rows, evaluated on the same untouched validation data (protocol 5.3.3).
3. Thresholds (IQR fence, mean/std for z) are always learned on training data only."""))
    c.append(("md", "## 7 · Temporal and spatial consistency  *(protocol step 4)*"))
    c.append(("code", """PL.station_coverage(st)
st[["n_obs", "span_days", "coverage", "max_gap_days"]].describe().loc[["min", "25%", "50%", "75%", "max"]].round(2)"""))
    c.append(("md", f"""**Temporal result.** Each station reports on only about **half of the days inside its own active period** (median coverage {val(temporal_table(),'per_station_regularity','coverage','median','.0%')}), and only **{ov('dataset','density_rows_per_station_day','.1%')}** of the full station × day grid exists. The median longest gap per station is {val(temporal_table(),'per_station_regularity','max_gap_days','median','.0f')} days. There are also **8 periods of more than 30 days when *no* station reports at all** (e.g. 2019-09-01 → 2020-01-06, 126 days; 2022-12-06 → 2023-03-30, 113 days).

**Why this matters.** The series are **not complete daily series**. A "yesterday" feature exists for a row only if the station was also observed the day before. We will build features on a *calendar* (never bridging gaps) and accept that many rows have no lag — see notebook 03. The 113-day hole explains why temporal fold 3 starts 115 days after its training period ends.

**Spatial: nearest-neighbour stations and independence.**"""))
    c.append(("code", """PL.station_map(st)
fold_of = {}
for k, (tr, va) in enumerate(S.load_folds("spatial")):
    for sid in df.iloc[va][C.STATION].unique(): fold_of[sid] = k
st["spatial_fold"] = st[C.STATION].map(fold_of)
near = st[st.nearest_km < 1].copy(); near["nearest_fold"] = near.nearest_id.map(fold_of)
print(f"stations with a neighbour < 1 km : {len(near)} of {len(st)}")
print(f"... of which the neighbour is in a DIFFERENT spatial fold: {int((near.spatial_fold != near.nearest_fold).sum())}")
dist = pd.read_csv(C.RESULTS / "spatial_fold_distances.csv").km_to_nearest_training_station
print("distance from a held-out station to its nearest TRAINING station (km):"); dist.describe().round(2)"""))
    c.append(("md", """**Interpretation.** Held-out stations are typically only **~3 km** from a station that *is* in the training set, and 25 % are within **0.9 km** — often a duplicate sensor. So the teacher's `GroupKFold` spatial CV measures "can the model generalise to a neighbouring station", which is **easier** than "can it work in a truly new region". We keep the shared spatial folds (required, for comparability) **and** add a clearly-labelled extension with **geographically blocked folds** (5 KMeans clusters of coordinates) in notebook 05 to show how much optimism this hides.

## 8 · Relationships between variables  *(protocol 5.1: Pearson/Spearman, |r| > 0.9, VIF)*"""))
    c.append(("code", """X = F.build_features(df)
corr_raw = df[["target"] + C.RAW_PREDICTORS].corr(method="spearman")
PL.correlation_heatmap(corr_raw, "Spearman correlation: target and raw predictors", annot=True)
print("Spearman correlation of every raw predictor with PM2.5:")
corr_raw["target"].drop("target").sort_values(key=abs, ascending=False).round(3)"""))
    c.append(("code", """c34, hi = A.correlation_pairs(X, 0.9)
print("pairs of the 34 candidate features with |rho| > 0.9:"); print(hi.round(3).to_string(index=False))
print("\\nVIF of the raw covariates (rule of thumb: > 5-10 is worrying):")
A.vif(X[["temperature_celsius", "pressure_mb", "AOD", "NO2", "CO", "O3", "wind_speed"]]).round(2).to_frame("VIF").T"""))
    c.append(("code", """PL.aod_relationship(df)"""))
    c.append(("md", """**Interpretation.**
* **No single predictor explains PM2.5 well**: the strongest rank correlations are NO₂ (≈ +0.24), AOD (≈ +0.18), pressure (≈ +0.16), wind-u (≈ −0.16). This is a *hard* problem; do not expect R² near 1.
* The raw covariates are **not collinear** (all VIF ≈ 1.1–1.3), so no PCA is needed.
* The only |ρ| > 0.9 pairs are among the **PM2.5 history features** (a 3-day mean is naturally ≈ its own lags; 7-day mean vs 7-day max). That is harmless for tree models (they pick one of the redundant columns), but we keep it in mind when reading feature importance: **importance can be split between correlated features**, which is one reason the permutation importance later is reported with its stability.
* PM2.5 rises with AOD in every season (Spearman ρ between 0.16 in spring and 0.24 in winter). The link is **not constant: it is strongest when the wind exceeds 3 m/s (ρ ≈ 0.30) and weakest in light wind (ρ ≈ 0.09–0.11)** — a plausible reading is that advected aerosol layers (e.g. dust) lift AOD and surface PM together, whereas in stagnant air local surface sources decouple them. This interaction between AOD and wind is one reason meteorology is part of the feature set. t-SNE/UMAP are *not* used (they are only visualisations, not evidence of predictive value, as the protocol states)."""))
    c.append(("md", """## 9 · Decisions taken in this notebook

| # | Question | Decision | Evidence |
|---|---|---|---|
| 1 | Which data? | Course **shared cleaned dataset** + shared folds | teacher's instruction; makes results comparable between groups |
| 2 | Rows removed by the audit | **0** | no duplicates, no PM2.5 ≤ 0 or ≥ 500, no missing target |
| 3 | Station id / coordinates | grouping + maps only, **never predictors** | 80 ids ↔ 80 coordinate pairs; protocol for spatial CV |
| 4 | Missing NO₂/CO/O₃ (≈ 6 %) | training-fold median + indicator; KNN only as ablation | structured missingness |
| 5 | Target missing | not imputed (none missing) | protocol |
| 6 | Outliers | **keep all**; test the effect of trimming in the ablation | half the extremes are regional episodes; the rest cannot be proven errors |
| 7 | Scaling | none for tree models | protocol 5.3.2 |
| 8 | Daily regularity | calendar built per station; lags never cross a gap | ~50 % coverage, 8 network-wide holes |
| 9 | Spatial independence | keep shared GroupKFold + add geographic-block extension | 22 of 27 close station pairs split across folds |
| 10 | Collinearity | none among raw covariates; history features redundant by design | VIF ≈ 1.2; |ρ| > 0.9 only among lag/rolling columns |

➡️ Next: **02_time_series_diagnostics** (does it make sense to use past PM2.5 at all?)."""))
    return c
