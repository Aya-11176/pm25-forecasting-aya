"""Run with:  pytest -q   (from the repository root)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src import preprocessing as P, features as F, splits as S, config as C

df = P.load_raw(); X = F.build_features(df)


def test_features_are_future_invariant():
    for D in ["2018-06-30", "2021-03-15", "2023-08-01"]:
        cut = df[df.date <= D]
        Xc = F.build_features(cut.reset_index(drop=True).assign(row_id=cut.row_id.to_numpy())).sort_index()
        assert np.allclose(Xc.to_numpy(float), X.loc[Xc.index].to_numpy(float), equal_nan=True)


def test_own_target_is_invisible_to_own_features():
    ix = int(df.index[df.date > "2020-01-01"][1234])
    corrupt = df.copy(); corrupt.loc[ix, C.TARGET] = 9999.0
    Xk = F.build_features(corrupt)
    assert np.allclose(Xk.loc[ix].to_numpy(float), X.loc[ix].to_numpy(float), equal_nan=True)


def test_folds_are_clean():
    fv = S.verify_folds(df)
    assert (fv.overlap_rows == 0).all() and not fv.uses_test_rows.any()
    t = fv[fv.scheme == "temporal"]; assert t.val_after_train.all()
    s = fv[fv.scheme == "spatial"]; assert (s.stations_shared == 0).all()


def test_no_identifier_is_a_feature():
    banned = {"id", "latitude", "longitude", "sensor_name", "row_id", "fold", "set", "target"}
    assert banned.isdisjoint(F.FEATURE_ORDER)


def test_no_target_derived_raw_predictor():
    c = df[[C.TARGET] + C.RAW_PREDICTORS].corr(method="spearman")[C.TARGET].drop(C.TARGET).abs()
    assert (c < 0.9).all()


def test_strict_day_ahead_feature_set_excludes_same_day_covariates():
    """The primary one-day-ahead analysis must use only t-1-or-earlier inputs."""
    from src import evaluation as E
    strict = E.feature_columns("full34", drop=C.SAME_DAY_COVARIATES)
    assert len(strict) == 21
    assert set(strict).isdisjoint(C.SAME_DAY_COVARIATES)
    assert set(strict).isdisjoint(C.RAW_PREDICTORS)
    assert "wind_speed" not in strict
