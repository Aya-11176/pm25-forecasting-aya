"""Helpers shared by the notebook definitions."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from src import config as C

SETUP = '''import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 80)
pd.set_option("display.float_format", lambda v: f"{v:,.4g}")
from src import config as C, preprocessing as P, audit as A, features as F, splits as S, plots as PL, models as M, evaluation as E, stats as ST, explain as EX, ts_diagnostics as T
df = P.load_raw()
dev, test = P.development(df), P.test_period(df)
print(f"{len(df):,} rows x {df.shape[1]} columns loaded from {C.RAW_CSV.relative_to(ROOT)}")'''

def data_table():
    return pd.read_csv(C.RESULTS / "Exploratory_Data.csv")

def temporal_table():
    return pd.read_csv(C.RESULTS / "Exploratory_temporal.csv")

def val(t, section, item, metric, fmt=None):
    r = t[(t.section == section) & (t["item"].astype(str) == str(item)) & (t.metric.astype(str) == str(metric))]
    assert len(r) == 1, (section, item, metric, len(r))
    v = r.value.iloc[0]
    try:
        f = float(v)
    except ValueError:
        return v
    if fmt is None:
        return int(f) if f == int(f) else f
    return format(f, fmt)
