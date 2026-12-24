import sys, importlib, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nbbuild
ROOT = Path(__file__).resolve().parents[1]
which = sys.argv[1:] or ["nb01", "nb02", "nb03", "nb04", "nb05", "nb06"]
names = {"nb01": "01_data_audit_and_eda", "nb02": "02_time_series_diagnostics", "nb03": "03_preprocessing_features_splits",
         "nb04": "04_model_and_hyperparameter_tuning", "nb05": "05_evaluation_and_robustness", "nb06": "06_ablation_statistics_explainability",
         "nb07": "07_strict_day_ahead_reanalysis"}
import os
os.chdir(ROOT / "notebooks")
for k in which:
    t = time.time(); mod = importlib.import_module(k)
    nbbuild.build(mod.cells(), ROOT / "notebooks" / f"{names[k]}.ipynb")
    print("built", names[k], "%.0fs" % (time.time() - t), flush=True)
