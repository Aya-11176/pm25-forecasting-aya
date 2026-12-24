"""Step 9a: exhaustive grid search (3 x 4 x 3 = 36 configurations <= 50-evaluation budget)
on the SHARED TEMPORAL folds, training folds only. Raw fold-level scores are saved to
results/G7/grid_search_raw.csv; scripts/03_select_hyperparameters.py ranks them."""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src import config as C, preprocessing as P, features as F, evaluation as E

C.RESULTS.mkdir(parents=True, exist_ok=True)
df = P.load_raw(); X = F.build_features(df); cols = E.feature_columns("full34")
raw, wall = E.grid_search_temporal(df, X, cols, n_jobs=2, cache_dir=C.RESULTS / 'parts' / 'grid_cache')
raw.to_csv(C.RESULTS / "grid_search_raw.csv", index=False)
json.dump({"wall_seconds": wall, "n_configs": int(raw.groupby(["n_estimators", "learning_rate", "max_depth"]).ngroups),
           "n_cpu": 2, "search": "exhaustive grid, 5 temporal folds, staged evaluation of n_estimators"},
          open(C.RESULTS / "grid_search_timing.json", "w"), indent=1)
print("grid finished in %.0f s" % wall)
