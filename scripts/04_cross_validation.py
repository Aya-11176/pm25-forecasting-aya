"""Steps 10 (part 1): fold-level evaluation of the tuned model under every validation scheme,
plus reference baselines, top-3 configurations, the spatial-cluster extension and permutation importance.

Outputs (results/G7/parts/): cv_results.csv, importance_folds.csv, + results/G7/oof_predictions.csv.gz
"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from src import config as C, preprocessing as P, features as F, models as M, evaluation as E, splits as S, explain as EX

PARTS = C.RESULTS / "parts"; PARTS.mkdir(parents=True, exist_ok=True)
sel = json.load(open(C.RESULTS / "selected_config.json")); best, top3 = sel["best"], sel["top3"]
df = P.load_raw(); X = F.build_features(df); station = df[C.STATION]
import pickle
CK = PARTS / "cv_checkpoint.pkl"
state = pickle.load(open(CK, "rb")) if CK.exists() else {"results": [], "oofs": [], "imps": [], "done": set()}
results, oofs, imps, done = state["results"], state["oofs"], state["imps"], state["done"]


def save_ck():
    pickle.dump(state, open(CK, "wb"))


def add(res, oof, model, fs):
    res["model"] = model; res["feature_set"] = fs; oof["model"] = model; oof["feature_set"] = fs
    results.append(res); oofs.append(oof); done.add((model, res.scheme.iloc[0], fs)); save_ck()


def skip(model, scheme, fs):
    return (model, scheme, fs) in done


def importance_cb(model_name, scheme, fs):
    def cb(model, k, Xva, yva, Xtr):
        imp = EX.permutation_importance(model, Xva, yva, n_repeats=5)
        gi = EX.impurity_importance(model, list(Xva.columns))
        imp["impurity_importance"] = imp.feature.map(gi); imp["scheme"] = scheme; imp["fold"] = k; imp["model"] = model_name; imp["feature_set"] = fs
        imps.append(imp)
    return cb


t_all = time.perf_counter()
# 1) tuned GB under all schemes and both feature sets ------------------------------------------------------
for scheme in ["temporal", "standard", "spatial"]:
    for fs in ["full34", "no_history23"]:
        cols = E.feature_columns(fs)
        if skip("GB_tuned_rank1", scheme, fs): continue
        want_imp = (scheme, fs) in {("temporal", "full34"), ("standard", "full34"), ("spatial", "no_history23")}
        t0 = time.perf_counter()
        res, oof = E.run_cv(df, X, scheme, lambda Xtr: M.make_gb_pipeline(best), cols, label="GB_tuned_rank1",
                            callback=importance_cb("GB_tuned_rank1", scheme, fs) if want_imp else None)
        add(res, oof, "GB_tuned_rank1", fs); print(scheme, fs, "RMSE %.3f" % res.rmse.mean(), "%.0fs" % (time.perf_counter() - t0), flush=True)

# 2) top-2 / top-3 configurations (temporal, full feature set) -------------------------------------------------
for rk, cfg in enumerate(top3[1:], start=2):
    if skip(f"GB_tuned_rank{rk}", "temporal", "full34"): continue
    res, oof = E.run_cv(df, X, "temporal", lambda Xtr, c=cfg: M.make_gb_pipeline(c), E.feature_columns("full34"), label=f"GB_tuned_rank{rk}",
                        callback=importance_cb(f"GB_tuned_rank{rk}", "temporal", "full34"))
    add(res, oof, f"GB_tuned_rank{rk}", "full34"); print("rank", rk, "RMSE %.3f" % res.rmse.mean(), flush=True)

# 3) untuned starting configuration of Section 6.6 (what tuning buys us) ----------------------------------------
for scheme, fs in [("temporal", "full34"), ("spatial", "no_history23"), ("standard", "full34")]:
    if skip("GB_starting_config", scheme, fs): continue
    res, oof = E.run_cv(df, X, scheme, lambda Xtr: M.make_gb_pipeline(C.STARTING_CONFIG), E.feature_columns(fs), label="GB_starting_config")
    add(res, oof, "GB_starting_config", fs)

# 4) reference baselines -------------------------------------------------------------------------------------------
for scheme in ["temporal", "standard", "spatial"]:
    fs = "no_history23" if scheme == "spatial" else "full34"; cols = E.feature_columns(fs)
    if scheme != "spatial" and not skip("Persistence", scheme, "full34"):
        res, oof = E.run_cv(df, X, scheme, lambda Xtr: M.PersistenceModel(), E.feature_columns("full34"), label="Persistence"); add(res, oof, "Persistence", "full34")
    if not skip("StationClimatology", scheme, fs):
        res, oof = E.run_cv(df, X, scheme, lambda Xtr: M.StationClimatology(station), cols, label="StationClimatology"); add(res, oof, "StationClimatology", fs)
    for name in ["ElasticNet", "ExtraTrees"]:
        if skip(name, scheme, fs): continue
        res, oof = E.run_cv(df, X, scheme, lambda Xtr, n=name: M.make_reference(n), cols, label=name); add(res, oof, name, fs)
    print("baselines", scheme, flush=True)

# 5) extension: spatial-cluster (blocked) CV, saved once and reused ---------------------------------------------------
dev = df[df["set"].isin(C.DEV_SETS)]; st = dev.groupby(C.STATION)[["latitude", "longitude"]].first()
cl = pd.Series(KMeans(n_clusters=5, n_init=10, random_state=C.SEED).fit_predict(st.to_numpy()), index=st.index)
fold_json = []
for k in range(5):
    va = dev.index[dev[C.STATION].map(cl) == k].to_numpy(); tr = dev.index[dev[C.STATION].map(cl) != k].to_numpy()
    fold_json.append({"fold": k, "train_indices": tr.tolist(), "validation_indices": va.tolist()})
json.dump(fold_json, open(C.FOLDS_DIR / "folds_spatial_blocked_extension.json", "w"))
blocked = [(np.asarray(f["train_indices"]), np.asarray(f["validation_indices"])) for f in fold_json]
if not skip("GB_tuned_rank1", "spatial_blocked", "no_history23"):
  res, oof = E.run_cv(df, X, "spatial_blocked", lambda Xtr: M.make_gb_pipeline(best), E.feature_columns("no_history23"), folds=blocked, label="GB_tuned_rank1")
  add(res, oof, "GB_tuned_rank1", "no_history23"); print("blocked RMSE %.3f" % res.rmse.mean(), flush=True)

pd.concat(results, ignore_index=True).to_csv(PARTS / "cv_results.csv", index=False)
pd.concat(oofs, ignore_index=True).to_csv(C.RESULTS / "oof_predictions.csv.gz", index=False, compression="gzip")
pd.concat(imps, ignore_index=True).to_csv(PARTS / "importance_folds.csv", index=False)
json.dump({"wall_seconds": time.perf_counter() - t_all}, open(PARTS / "cv_timing.json", "w"))
print("done in %.0f s" % (time.perf_counter() - t_all))
