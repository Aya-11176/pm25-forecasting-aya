"""Central configuration: paths, constants, feature families, search space.

Everything that an experiment depends on lives here so that scripts and
notebooks cannot silently disagree.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_CSV = DATA / "raw" / "shared_cleaned_dataset.csv"
FOLDS_DIR = ROOT / "folds"
RESULTS = ROOT / "results" / "G7"          # rename G7 -> your official BXX-YY group id
CONSOLIDATED = ROOT / "results" / "consolidated"
FIGURES = ROOT / "figures"

SEED = 42
GROUP_ID = "G7"
MODEL_NAME = "GradientBoosting"

# ---- raw columns --------------------------------------------------------
TARGET = "target"                      # daily surface PM2.5, ug/m3
STATION = "id"                         # station identifier (grouping only)
DATE = "date"
COORDS = ["latitude", "longitude"]     # never predictors
RAW_PREDICTORS = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v",
                  "AOD", "NO2", "CO", "O3"]
SENTINEL5P = ["NO2", "CO", "O3"]       # columns with missing values

# ---- split bookkeeping ---------------------------------------------------
DEV_SETS = ("training", "validation")  # rows labelled 'training'/'validation' = development period
TEST_SET = "test"                      # 2025-01-01 -> 2026-04-06, sealed until the final evaluation

# ---- feature families (used by the ablation study) -------------------------
FAMILIES = {
    "AOD": ["AOD", "aod_lag1", "aod_lag2", "aod_lag3", "aod_diff1", "aod_roll3_mean",
            "aod_roll7_max", "days_since_high_aod"],
    "NO2_CO_O3": ["NO2", "CO", "O3", "no2_lag1", "no2_diff1"],
    "Meteorology": ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "wind_speed",
                    "temp_diff1", "pressure_diff1"],
    "Calendar": ["doy_sin", "doy_cos", "is_weekend"],
    "Lag_and_rolling": ["pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag7", "pm25_roll3_mean",
                        "pm25_roll7_mean", "pm25_roll7_std", "pm25_roll7_max", "pm25_diff1",
                        "pm25_n_obs_7d", "days_since_last_obs",
                        "aod_lag1", "aod_lag2", "aod_lag3", "aod_diff1", "aod_roll3_mean",
                        "aod_roll7_max", "days_since_high_aod", "no2_lag1", "no2_diff1",
                        "temp_diff1", "pressure_diff1"],
    # extra family (not required by the protocol): history of the TARGET itself
    "PM25_history": ["pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag7", "pm25_roll3_mean",
                     "pm25_roll7_mean", "pm25_roll7_std", "pm25_roll7_max", "pm25_diff1",
                     "pm25_n_obs_7d", "days_since_last_obs"],
}
SAME_DAY_COVARIATES = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "wind_speed",
                       "AOD", "NO2", "CO", "O3", "aod_diff1", "no2_diff1", "temp_diff1",
                       "pressure_diff1"]

HIGH_AOD_THRESHOLD = 0.3   # fixed a-priori constant (NOT learned from data) for 'days since high AOD'

# ---- hyper-parameter search space (Section 6.5 of the protocol, G7 row) ----
SEARCH_SPACE = {
    "n_estimators": [100, 200, 500],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_depth": [3, 5, 7],
}
STARTING_CONFIG = {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3}  # Section 6.6 reference

TRAIN_FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]
N_BOOT = 2000   # bootstrap resamples for CIs
N_PERM = 10000  # permutation-test resamples
