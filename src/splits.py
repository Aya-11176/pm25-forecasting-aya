"""Loading and *verifying* the shared fold definitions.

The teacher-provided JSON files index rows of shared_cleaned_dataset.csv by
position (= row_id). They are loaded as-is (never regenerated) so that results
are comparable between groups; `verify_folds` proves the properties we rely on.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import config as C

SCHEMES = ("temporal", "spatial", "standard")   # 'standard' = shuffled K-fold (diagnostic only)


def load_folds(scheme: str):
    """List of (train_idx, val_idx) integer arrays."""
    with open(C.FOLDS_DIR / f"folds_{scheme}.json") as fh:
        raw = json.load(fh)
    raw = sorted(raw, key=lambda r: r["fold"])
    return [(np.asarray(r["train_indices"], dtype=int), np.asarray(r["validation_indices"], dtype=int))
            for r in raw]


def verify_folds(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (scheme, fold) with the integrity checks used in the report."""
    dev_max = int(df.index[df["set"].isin(C.DEV_SETS)].max())
    rows = []
    for scheme in SCHEMES:
        for k, (tr, va) in enumerate(load_folds(scheme)):
            t, v = df.iloc[tr], df.iloc[va]
            rows.append({
                "scheme": scheme, "fold": k, "n_train": len(tr), "n_val": len(va),
                "overlap_rows": len(set(tr) & set(va)),
                "uses_test_rows": bool((df.iloc[np.r_[tr, va]]["set"] == C.TEST_SET).any()),
                "max_index_le_dev_end": bool(max(tr.max(), va.max()) <= dev_max),
                "train_start": t[C.DATE].min().date(), "train_end": t[C.DATE].max().date(),
                "val_start": v[C.DATE].min().date(), "val_end": v[C.DATE].max().date(),
                "val_after_train": bool(v[C.DATE].min() > t[C.DATE].max()) if scheme == "temporal" else None,
                "gap_days": int((v[C.DATE].min() - t[C.DATE].max()).days) if scheme == "temporal" else None,
                "n_train_stations": t[C.STATION].nunique(), "n_val_stations": v[C.STATION].nunique(),
                "stations_shared": len(set(t[C.STATION]) & set(v[C.STATION])),
            })
    return pd.DataFrame(rows)
