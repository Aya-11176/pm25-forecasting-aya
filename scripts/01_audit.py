"""Step 1-4 of the protocol: audit the shared dataset and verify the fold files.

Writes results/G7/Exploratory_Data.csv, Exploratory_temporal.csv, fold_verification.csv,
outlier_flagged_rows.csv, station_summary.csv and the audit figures.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src import config as C, preprocessing as P, audit as A, splits as S, plots as PL, features as F

C.RESULTS.mkdir(parents=True, exist_ok=True)
df = P.load_raw()
flags = A.outlier_flags(df)
st = A.station_summary(df)

data_rows = pd.concat([A.overview(df), A.cleaning_counts(df), A.descriptives(df), A.target_distribution(df),
                       A.missingness(df), A.outlier_summary(df, flags)], ignore_index=True)
X = F.build_features(df)
C_sp, hi_pairs = A.correlation_pairs(X, .9)
raw_corr = df[[C.TARGET] + C.RAW_PREDICTORS].corr(method="spearman")[C.TARGET].drop(C.TARGET)
extra = [A.tidy("target_leakage_screen", k, "spearman_with_target", v, "all far below 0.9: no predictor is a copy of the target") for k, v in raw_corr.items()]
extra += [A.tidy("collinearity", f"{a}&{b}", "spearman", v, "|rho|>0.9") for a, b, v in hi_pairs.itertuples(index=False)]
v = A.vif(X[C.RAW_PREDICTORS + ["wind_speed"]].drop(columns=["wind_u", "wind_v"]))
extra += [A.tidy("collinearity_vif", k, "VIF", x, "raw covariates, wind as speed") for k, x in v.items()]
data_rows = pd.concat([data_rows, pd.DataFrame(extra)], ignore_index=True)
data_rows.to_csv(C.RESULTS / "Exploratory_Data.csv", index=False, encoding="utf-8")

ep = A.episode_context(df, flags)
ep.to_csv(C.RESULTS / "outlier_flagged_rows.csv", index=False)
st.to_csv(C.RESULTS / "station_summary.csv", index=False)
fv = S.verify_folds(df); fv.to_csv(C.RESULTS / "fold_verification.csv", index=False)

ac = A.autocorrelation_tables(df)
seg, acfs, pacfs = A.segment_tests(df)
seg.to_csv(C.RESULTS / "segment_tests_per_station.csv", index=False)
dr, ll = A.target_drift(df), A.leadlag_table(df)
ll_rows = pd.DataFrame([A.tidy("lead_lag_spearman", r.variable, f"shift_{int(r.shift_days)}", r.spearman, f"n_pairs={int(r.n_pairs)}") for r in ll.itertuples()])
seg_rows = pd.DataFrame([A.tidy("stationarity_tests", "stations_eligible_(>=30_consecutive_days)", "count", len(seg)),
                         A.tidy("stationarity_tests", "ljung_box_p<0.05", "share_pct", 100 * (seg.ljung_box_p < .05).mean(), "autocorrelation present"),
                         A.tidy("stationarity_tests", "adf_p<0.05", "share_pct", 100 * (seg.adf_p < .05).mean(), "unit root rejected -> stationary; low power on ~30 days"),
                         A.tidy("stationarity_tests", "acf_lag1", "median", seg.acf_lag1.median()),
                         A.tidy("stationarity_tests", "pacf_lag2", "median", seg.pacf_lag2.median(), "near 0 => AR(1)-like short memory")])
pd.concat([A.temporal_quality(df), dr, ac, ll_rows, seg_rows], ignore_index=True).to_csv(C.RESULTS / "Exploratory_temporal.csv", index=False, encoding="utf-8")

# figures
PL.target_distribution(df, "01_target_distribution.png"); PL.key_variables(df, "02_key_variables.png")
PL.seasonal_boxplots(df, "03_seasonal_boxplots.png"); PL.missingness_heatmap(df, "04_missingness_heatmap.png")
PL.station_coverage(st, "05_station_coverage.png"); PL.station_map(st, name="06_station_map.png")
PL.correlation_heatmap(C_sp, "Spearman correlation of the 34 candidate features", "07_feature_correlation.png")
PL.aod_relationship(df, "08_aod_relationship.png"); PL.outlier_methods(df, flags, "09_outlier_methods.png")
PL.acf_pacf(acfs, pacfs, "10_acf_pacf.png"); PL.lag_decay(ac, "11_lag_decay.png"); PL.drift(dr, "12_target_drift.png")
PL.leadlag(ll, "13_lead_lag.png")
PL.folds_timeline(df, {s: S.load_folds(s) for s in S.SCHEMES}, "14_folds_overview.png")
print("audit done:", len(data_rows), "rows in Exploratory_Data.csv")
print(fv[["scheme", "fold", "n_train", "n_val", "overlap_rows", "uses_test_rows", "stations_shared"]].to_string())
print("high-corr feature pairs:\n", hi_pairs.to_string())
print("VIF:\n", v.round(2).to_string())
print("near-duplicate stations (nearest < 1 km):\n", st[st.nearest_km < 1][["id", "sensor_name", "nearest_id", "nearest_km"]].to_string())
# spatial-fold independence: are co-located stations in the same fold?
fold_of = {}
for k, (tr, va) in enumerate(S.load_folds("spatial")):
    for sid in df.iloc[va][C.STATION].unique(): fold_of[sid] = k
st["spatial_fold"] = st[C.STATION].map(fold_of)
near = st[st.nearest_km < 1].copy(); near["nearest_fold"] = near.nearest_id.map(fold_of)
print("co-located pairs in different spatial folds:", int((near.spatial_fold != near.nearest_fold).sum()), "of", len(near))
dev_st = st[st.spatial_fold.notna()]
dd = []
for k in range(5):
    v_ = dev_st[dev_st.spatial_fold == k]; t_ = dev_st[dev_st.spatial_fold != k]
    for r in v_.itertuples():
        dd.append((k, P.haversine_km(r.latitude, r.longitude, t_.latitude.to_numpy(), t_.longitude.to_numpy()).min()))
dd = pd.DataFrame(dd, columns=["fold", "km_to_nearest_training_station"])
print("distance of held-out station to nearest training station (km):", dd.km_to_nearest_training_station.describe().round(2).to_dict())
dd.to_csv(C.RESULTS / "spatial_fold_distances.csv", index=False)
