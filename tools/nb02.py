from nb_common import *

def cells():
    t = temporal_table(); v = lambda s, i, m, f=None: val(t, s, i, m, f)
    c = []
    c.append(("md", f"""# 02 · Time-series exploration and the "decision gate"

**Protocol section 5.2.** *Decide whether temporal validation and lag-based features are appropriate from the timestamp quality, temporal dependence and the intended forecasting scenario.*

This notebook answers one practical question: **is yesterday's PM2.5 (and yesterday's satellite data) useful for predicting today's PM2.5 — and is a classical time-series model (AR/ARIMA/SARIMA) the right tool for this dataset?**

### A 60-second primer (for readers new to time series)
* **Autocorrelation (ACF)** at lag *k* = how strongly today's value is correlated with the value *k* days ago. High at lag 1 and decaying = "memory".
* **PACF** at lag *k* = the *extra* link at lag *k* after removing what lags 1…k-1 already explain. If the PACF drops to ≈ 0 after lag 1, the series behaves like an AR(1): *"yesterday tells me almost everything the past can tell me."*
* **Stationarity** = mean/variance don't drift over time. The **ADF test** has the null hypothesis "unit root (non-stationary)"; **small p-value ⇒ stationary**.
* **Ljung–Box test** has the null hypothesis "no autocorrelation"; **small p-value ⇒ there is autocorrelation**.
* **|z|** (absolute z-score) = how many standard deviations a value is from the mean, ignoring the sign; **|z| > 3** is the usual outlier flag.

All tests here are implemented with NumPy/SciPy in `src/ts_diagnostics.py` and were sanity-checked on simulated white noise, a random walk and an AR(1) process."""))
    c.append(("code", SETUP))
    c.append(("md", "## 1 · Timestamp quality, daily sampling, missing dates, duplicates, irregular observations  *(5.2, bullet 1)*"))
    c.append(("code", """tq = A.temporal_quality(df)
print(tq[tq.section == "timestamp_quality"][["metric", "value"]].to_string(index=False))
print()
reg = tq[tq.section == "per_station_regularity"].pivot(index="item", columns="metric", values="value")[["min", "median", "max"]]
print(reg.astype(float).round(2).to_string())
print()
holes = tq[tq.section == "global_date_holes"][["item", "value"]].rename(columns={"item": "network-wide hole", "value": "days without any report"})
holes"""))
    c.append(("md", f"""**Result.**
* Timestamps are clean: **0 duplicate (station, date) pairs**, all dates parse, rows are sorted, sampling is **daily** (no time of day).
* But the series are **irregular**: the median station has observations on only **{v('per_station_regularity','coverage','median','.0%')}** of the days of its own period; **{v('per_station_regularity','gap_between_consecutive_obs','share_exactly_1_day_pct','.0f')} %** of consecutive observations are exactly one day apart, **{v('per_station_regularity','gap_between_consecutive_obs','share_gt_7_days_pct','.1f')} %** are separated by more than a week.
* Eight network-wide holes (> 30 days with *no* station) exist.

**Consequence (design rule).** A regular daily timeline is built **separately for each station**; a lag is computed only on that calendar and is simply *missing* when the day before wasn't observed. **We never interpolate, forward-fill or back-fill across gaps** (protocol 5.3.4)."""))
    c.append(("md", "## 2 · How much memory does PM2.5 have?  *(autocorrelation, 5.2 bullet 2)*\n\n**Method.** For lag *k*, take every pair of days (t, t−k) that both exist at the same station and correlate them. Reported *pooled* (all pairs) and as the *median over stations* (each station gets one vote)."))
    c.append(("code", """ac = A.autocorrelation_tables(df)
tab = ac.pivot_table(index="item", columns="metric", values="value")
tab = tab[[f"median_station_lag{k}" for k in (1, 2, 3, 7)] + [f"pooled_lag{k}" for k in (1, 2, 3, 7)]]
PL.lag_decay(ac)
tab.loc[["target", "AOD", "NO2", "temperature_celsius"]].round(3)"""))
    c.append(("md", f"""**Interpretation.** PM2.5(t) vs PM2.5(t−1): **r = {v('pairwise_autocorrelation','target','median_station_lag1','.2f')}** (median station), decaying to {v('pairwise_autocorrelation','target','median_station_lag2','.2f')} (2 days), {v('pairwise_autocorrelation','target','median_station_lag3','.2f')} (3 days) and {v('pairwise_autocorrelation','target','median_station_lag7','.2f')} (7 days). The pooled correlation is lower ({v('pairwise_autocorrelation','target','pooled_lag1','.2f')} at lag 1) because pooling mixes stations with different base levels. **Yesterday's PM2.5 is a genuinely informative feature**, and so are 2–3-day lags; the weekly lag is much weaker.

AOD is strongly persistent as well (aerosol layers last days), NO₂ much less. Temperature is almost a calendar variable."""))
    c.append(("md", "## 3 · ACF, PACF, Ljung–Box and ADF  *(5.2 bullet 2)*\n\n**Method.** These tools assume an *uninterrupted* series, so we apply them only to the **longest run of consecutive daily observations per station**, and only if that run has ≥ 30 days."))
    c.append(("code", """seg, acfs, pacfs = A.segment_tests(df)
print(f"stations with a >=30-day uninterrupted run: {len(seg)} of {df[C.STATION].nunique()}   (run length {seg.n_days.min()}-{seg.n_days.max()} days)")
PL.acf_pacf(acfs, pacfs)
pd.Series({"median ACF lag1": seg.acf_lag1.median(), "median ACF lag2": seg.acf_lag2.median(), "median PACF lag1": seg.pacf_lag1.median(),
           "median PACF lag2": seg.pacf_lag2.median(), "share Ljung-Box p<0.05 (autocorr. present)": (seg.ljung_box_p < .05).mean(),
           "share ADF p<0.05 (stationary)": (seg.adf_p < .05).mean()}).to_frame("value")"""))
    c.append(("code", """seg.sort_values("ljung_box_p")[["station", "start", "n_days", "acf_lag1", "pacf_lag2", "ljung_box_p", "adf_tau", "adf_p"]].round(3).head(8)"""))
    c.append(("md", f"""**Result.** Only **{v('stationarity_tests','stations_eligible_(>=30_consecutive_days)','count')} of 80 stations** have an uninterrupted 30-day run (runs are 30–48 days). On these: median ACF(1) ≈ **{v('stationarity_tests','acf_lag1','median','.2f')}**, PACF(2) ≈ **{v('stationarity_tests','pacf_lag2','median','.2f')}** (≈ 0 after lag 1 ⇒ *AR(1)-like short memory*), Ljung–Box rejects "no autocorrelation" for **{v('stationarity_tests','ljung_box_p<0.05','share_pct','.0f')} %** of them, ADF rejects the unit root for only **{v('stationarity_tests','adf_p<0.05','share_pct','.0f')} %**.

**Careful reading (this is where students often over-claim).** ADF has very low power on ~30 points, so "not rejected" does **not** prove non-stationarity; and 30-day windows cannot show anything about a seasonal cycle. What we *can* say: short-memory autocorrelation is clearly present, and the evidence on stationarity is **inconclusive** at this length. This is a documented limitation, not a finding about the atmosphere."""))
    c.append(("md", "## 4 · Drift, seasonality and weekday pattern  *(5.2 bullets 3–4)*"))
    c.append(("code", """dr = A.target_drift(df)
PL.drift(dr)
PL.seasonal_boxplots(df)
yr = dr[dr.section == "target_drift_year"].pivot(index="item", columns="metric", values="value")[["n", "median", "iqr", "share_gt25_pct", "share_gt50_pct"]]
yr.round(2)"""))
    c.append(("md", """**Interpretation.** The yearly median stays between about 5.7 and 10 µg/m³ with no monotonic trend, but the **share of days above 25 µg/m³ swings between 0.4 % (2018) and 4.4 % (2026)** (episodes such as dust events are unevenly distributed) — the test period will not look exactly like development. The **monthly cycle** is modest but visible: monthly medians are highest in February (≈ 9.4) and August (≈ 9.3) and lowest in April–May (≈ 6.5–6.9); `doy_sin/doy_cos` capture this smoothly. The weekday medians are almost identical (7.6–8.2 µg/m³), so a weekday signal is expected to be weak (we keep a single `is_weekend` flag and let ablation judge it)."""))
    c.append(("md", "## 5 · Lead–lag relationships with the predictors  *(5.2 bullet 5)*\n\n**Method.** Spearman correlation between PM2.5(t) and X(t+j) for j from −3 to +3, same station, exact calendar offsets (j < 0 means X comes from the **past**)."))
    c.append(("code", """ll = A.leadlag_table(df)
PL.leadlag(ll)
ll.pivot(index="variable", columns="shift_days", values="spearman").round(3)"""))
    c.append(("md", """**Interpretation.** NO₂ and AOD correlate with PM2.5 **even at j = −1 and −2** (yesterday's/2-days-ago NO₂ ≈ 0.24/0.18, AOD ≈ 0.12/0.07): yesterday's satellite data are informative and they are legitimately available at forecast time ⇒ **lag features of AOD (1–3 days) and NO₂ (1 day) are justified**, exactly the examples named in the protocol. CO is nearly uninformative at any lag; temperature has a weak, mostly seasonal link.
Pressure shows a lagged/leading structure (≈ 0.16–0.18 for j ≤ 0): pressure *tendency* (change from yesterday) is therefore tested as a feature.

⚠️ Correlation is not causation, and Spearman on pooled pairs mixes seasonal effects; this table *motivates* the features, the **ablation study in notebook 06 is what tests them**."""))
    c.append(("md", f"""## 6 · Decision gate – conclusions

| Question | Evidence | Decision |
|---|---|---|
| Are timestamps usable? | 0 duplicates, daily, sorted | **Yes** |
| Is temporal validation appropriate? | data span 9.4 years, stable-ish yearly levels, an independent future period exists | **Yes** – shared `TimeSeriesSplit` folds + sealed 2025-26 test period |
| Are lag features appropriate? | PM2.5 lag-1 r ≈ {v('pairwise_autocorrelation','target','median_station_lag1','.2f')}; AOD/NO₂ lagged correlations > 0.1 | **Yes** – exact calendar lags 1,2,3,7 of PM2.5, 1–3 of AOD, 1 of NO₂ |
| Can lags always be computed? | median station has ~{v('per_station_regularity','coverage','median','.0%')} calendar coverage | **No** → a lag is missing when the day before is unobserved; median imputation + indicator inside the fold |
| Are classical models (AR/ARIMA/SARIMA) suited? | only {v('stationarity_tests','stations_eligible_(>=30_consecutive_days)','count')}/80 stations have an unbroken 30-day run | **Not for this group's model**; for the other groups they would need to be fitted station-by-station on short, gap-ridden series – an important limitation to mention |
| Is the series stationary? | ADF inconclusive on 30-day windows | **Not claimed** – documented limitation |
| Forecast scenario | PM2.5 history only up to *t−1*; satellite/meteorological values of day *t* assumed available (as in the shared dataset) | stated explicitly; ablation also reports a *strict day-ahead* variant without same-day covariates |

➡️ Next: **03_preprocessing_features_splits**."""))
    return c
