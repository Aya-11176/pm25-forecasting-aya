"""Loading, validating and auditing the shared dataset (protocol steps 1-5)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import config as C


def load_raw() -> pd.DataFrame:
    """Load the shared cleaned dataset sorted by date (row order = fold-index order)."""
    df = pd.read_csv(C.RAW_CSV, parse_dates=[C.DATE])
    assert df["row_id"].is_unique and (df["row_id"].to_numpy() == np.arange(len(df))).all(), \
        "fold JSON files index rows by position == row_id; the file order must not change"
    assert df[C.DATE].is_monotonic_increasing, "dataset must stay sorted by date"
    return df


def development(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["set"].isin(C.DEV_SETS)]


def test_period(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["set"] == C.TEST_SET]


def sentinel_and_duplicate_counts(df: pd.DataFrame) -> dict:
    """Counts needed for the 'cleaning counts' table (rows removed = 0 if the provider cleaned them)."""
    t = df[C.TARGET]
    cols_wo_rowid = [c for c in df.columns if c != "row_id"]
    return {
        "rows": len(df),
        "target_missing": int(t.isna().sum()),
        "target_le_0": int((t <= 0).sum()),
        "target_ge_500": int((t >= 500).sum()),
        "duplicate_rows_all_columns": int(df.duplicated(cols_wo_rowid).sum()),
        "duplicate_station_date": int(df.duplicated([C.STATION, C.DATE]).sum()),
        "duplicate_date_lat_lon_station": int(df.duplicated([C.DATE, *C.COORDS, C.STATION]).sum()),
    }


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def station_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per station: coordinates, name, observation counts and calendar coverage."""
    g = df.groupby(C.STATION)
    st = g.agg(sensor_name=("sensor_name", "first"), latitude=("latitude", "first"),
               longitude=("longitude", "first"), n_obs=(C.TARGET, "size"),
               first_date=(C.DATE, "min"), last_date=(C.DATE, "max"),
               pm25_mean=(C.TARGET, "mean"), pm25_median=(C.TARGET, "median"),
               pm25_max=(C.TARGET, "max"),
               share_gt25=(C.TARGET, lambda s: float((s > 25).mean())))
    st["span_days"] = (st["last_date"] - st["first_date"]).dt.days + 1
    st["coverage"] = st["n_obs"] / st["span_days"]
    gaps = g[C.DATE].apply(lambda s: s.sort_values().diff().dt.days.dropna())
    gaps = gaps.reset_index(level=1, drop=True) if isinstance(gaps.index, pd.MultiIndex) else gaps
    st["max_gap_days"] = gaps.groupby(level=0).max()
    st["median_gap_days"] = gaps.groupby(level=0).median()
    return st.reset_index()


def nearest_station_km(st: pd.DataFrame) -> pd.DataFrame:
    """Nearest *other* station (km) for every station: used to judge spatial-CV independence."""
    lat, lon = st["latitude"].to_numpy(), st["longitude"].to_numpy()
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    np.fill_diagonal(d, np.inf)
    j = d.argmin(1)
    return pd.DataFrame({C.STATION: st[C.STATION].to_numpy(),
                         "nearest_id": st[C.STATION].to_numpy()[j],
                         "nearest_km": d[np.arange(len(st)), j]})
