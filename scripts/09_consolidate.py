"""Assemble the standardized CSV deliverables (section 9.3) from the parts/ written by scripts 01-08."""
import sys, json, datetime as dt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src import config as C, evaluation as E

PARTS = C.RESULTS / "parts"; R = C.RESULTS; OUT = C.CONSOLIDATED; OUT.mkdir(parents=True, exist_ok=True)
sel = json.load(open(R / "selected_config.json"))
def tag(d): d.insert(0, "group", C.GROUP_ID); return d

cv = pd.read_csv(PARTS / "cv_results.csv"); te = pd.read_csv(PARTS / "test_results.csv"); sz = pd.read_csv(PARTS / "size_curve.csv")
sz = sz.assign(scheme="size_curve", feature_set="full34", fold=sz.fraction.map(lambda p: f"{int(p*100)}pct"))
ab = pd.read_csv(PARTS / "ablation_folds.csv")
results = pd.concat([cv.assign(stage="cv"), te.assign(stage="final_test"), sz.assign(stage="size_curve"), ab.assign(stage="ablation")], ignore_index=True)
results["seed"] = C.SEED; results["repetition"] = 1
tag(results).to_csv(R / "results.csv", index=False, encoding="utf-8")

hp = pd.read_csv(R / "hyperparameters.csv")
fi = pd.read_csv(PARTS / "importance_folds.csv"); fi = tag(fi)
agg = (fi.groupby(["model", "scheme", "feature_set", "feature"], as_index=False).agg(importance_mean=("importance_mean", "mean"), importance_std=("importance_mean", "std"), impurity_importance=("impurity_importance", "mean")))
agg["rank"] = agg.groupby(["model", "scheme", "feature_set"]).importance_mean.rank(ascending=False, method="first").astype(int); agg["fold"] = "mean"; agg = tag(agg)
pd.concat([fi, agg], ignore_index=True).to_csv(R / "feature_importance.csv", index=False)
comp = pd.read_csv(PARTS / "comparisons_raw.csv"); tag(comp).to_csv(R / "comparisons.csv", index=False)
ablall = pd.read_csv(PARTS / "ablation_all.csv"); tag(ablall).to_csv(R / "ablation.csv", index=False)
stab = pd.read_csv(PARTS / "ranking_stability_raw.csv"); tag(stab).to_csv(R / "ranking_stability.csv", index=False)

env = E.environment_info(); timing = {}
for f in ["grid_search_timing.json"]: timing["grid"] = json.load(open(R / f))
timing["cv"] = json.load(open(PARTS / "cv_timing.json"))
exp = pd.DataFrame([{"group": C.GROUP_ID, "run_date": dt.date.today().isoformat(), "step": k, "wall_seconds": v["wall_seconds"], "seed": C.SEED,
                     "selected_config_hash": E.config_hash(sel["best"]), "selected_config": json.dumps(sel["best"]), **env} for k, v in timing.items()])
exp.to_csv(R / "experiments.csv", index=False)
for f in ["Exploratory_Data.csv", "Exploratory_temporal.csv", "results.csv", "hyperparameters.csv", "feature_importance.csv", "comparisons.csv", "experiments.csv", "ablation.csv", "ranking_stability.csv"]:
    pd.read_csv(R / f).to_csv(OUT / f, index=False, encoding="utf-8")
print("consolidated:", sorted(p.name for p in OUT.iterdir()))
