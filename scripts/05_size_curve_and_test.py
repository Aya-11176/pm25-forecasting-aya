"""Training-set-size sensitivity (6.4.2) and the single final evaluation on the sealed test period (step 10)."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src import config as C, preprocessing as P, features as F, models as M, evaluation as E, splits as S, stats as ST

PARTS = C.RESULTS / "parts"; PARTS.mkdir(parents=True, exist_ok=True)
sel = json.load(open(C.RESULTS / "selected_config.json")); best, top3 = sel["best"], sel["top3"]
df = P.load_raw(); X = F.build_features(df); y = df[C.TARGET]; cols = E.feature_columns("full34")

# ---- 1) learning curve: most recent p% of the pre-validation history, fixed validation block (temporal fold 4) ----------
tr_all, va = S.load_folds("temporal")[4]
rows = []
for p in C.TRAIN_FRACTIONS:
    n = int(round(p * len(tr_all))); tr = tr_all[-n:]                    # chronological order, nearest to the validation block
    for name, mk in [("GB_tuned_rank1", lambda: M.make_gb_pipeline(best)), ("ExtraTrees", lambda: M.make_reference("ExtraTrees")),
                     ("GB_starting_config", lambda: M.make_gb_pipeline(C.STARTING_CONFIG))]:
        m = mk(); pred, fs, ps = M.fit_predict(m, X.iloc[tr][cols], y.iloc[tr], X.iloc[va][cols])
        rows.append({"model": name, "fraction": p, "n_train": n, "train_start": str(df.iloc[tr][C.DATE].min().date()), **M.metrics(y.iloc[va], pred), "fit_time_s": fs})
    m = M.PersistenceModel().fit(X.iloc[tr], y.iloc[tr]); rows.append({"model": "Persistence", "fraction": p, "n_train": n, **M.metrics(y.iloc[va], m.predict(X.iloc[va])), "fit_time_s": 0})
    print("size", p, flush=True)
sc = pd.DataFrame(rows)
# plateau: first fraction after which the next size improves RMSE by < 5 %
pl = []
for name, g in sc.groupby("model"):
    g = g.sort_values("fraction").reset_index(drop=True); imp = 100 * (g.rmse.shift(1) - g.rmse) / g.rmse.shift(1)
    plateau = next((g.fraction[i - 1] for i in range(1, len(g)) if imp[i] < 5), g.fraction.iloc[-1])
    pl.append({"model": name, "plateau_fraction": plateau, "plateau_definition": "smallest fraction after which more data improves RMSE by < 5 %"})
    sc.loc[g.index.map(lambda i: sc.index[(sc.model == name)][i]), "rmse_improvement_vs_previous_pct"] = imp.to_numpy()
sc.to_csv(PARTS / "size_curve.csv", index=False); pd.DataFrame(pl).to_csv(PARTS / "size_curve_plateau.csv", index=False)

# ---- 2) final test: fit on ALL development rows once, predict the sealed test period -----------------------------------
dev_idx = df.index[df["set"].isin(C.DEV_SETS)].to_numpy(); te_idx = df.index[df["set"] == C.TEST_SET].to_numpy()
dev_st = set(df.iloc[dev_idx][C.STATION]); Xd, Xt, yd, yt = X.iloc[dev_idx][cols], X.iloc[te_idx][cols], y.iloc[dev_idx], y.iloc[te_idx]
res, preds, models = [], [], {}
def evaluate(name, model, fs, Xd_, Xt_):
    pred, fs_s, ps_s = M.fit_predict(model, Xd_, yd, Xt_)
    n_trees, n_leaves = M.tree_counts(model)
    r = {"model": name, "feature_set": fs, "scheme": "final_test", "fold": 0, "n_train": len(yd), "n_val": len(yt), "n_val_stations": df.iloc[te_idx][C.STATION].nunique(),
         **M.metrics(yt, pred), "fit_time_s": fs_s, "predict_time_s": ps_s, "n_trees": n_trees, "n_leaves": n_leaves, "model_size_bytes": M.model_size_bytes(model)}
    res.append(r); preds.append(pd.DataFrame({"row_id": df.index[te_idx], "y": yt.to_numpy(), "pred": pred, "model": name, "feature_set": fs}))
    models[name] = model; print("TEST", name, fs, "RMSE %.3f" % r["rmse"], flush=True)
for rk, cfg in enumerate(top3, start=1): evaluate(f"GB_tuned_rank{rk}", M.make_gb_pipeline(cfg), "full34", Xd, Xt)
evaluate("GB_starting_config", M.make_gb_pipeline(C.STARTING_CONFIG), "full34", Xd, Xt)
evaluate("GB_tuned_rank1", M.make_gb_pipeline(best), "no_history23", Xd[E.feature_columns("no_history23")], Xt[E.feature_columns("no_history23")])
evaluate("Persistence", M.PersistenceModel(), "full34", Xd, Xt)
evaluate("StationClimatology", M.StationClimatology(df[C.STATION]), "full34", Xd, Xt)
evaluate("ElasticNet", M.make_reference("ElasticNet"), "full34", Xd, Xt)
evaluate("ExtraTrees", M.make_reference("ExtraTrees"), "full34", Xd, Xt)
pd.DataFrame(res).to_csv(PARTS / "test_results.csv", index=False)
tp = pd.concat(preds, ignore_index=True); tp.to_csv(C.RESULTS / "test_predictions.csv.gz", index=False, compression="gzip")

# ---- 3) error structure of the selected model on the test period ---------------------------------------------------------
b = tp[(tp.model == "GB_tuned_rank1") & (tp.feature_set == "full34")].copy()
b["date"] = df.loc[b.row_id, C.DATE].to_numpy(); b["station"] = df.loc[b.row_id, C.STATION].to_numpy(); b["month"] = pd.to_datetime(b.date).dt.to_period("M").astype(str)
b["seen_in_development"] = b.station.isin(dev_st); b["err"] = b.pred - b.y
monthly = b.groupby("month").apply(lambda g: pd.Series({"n": len(g), "rmse": M.rmse(g.y, g.pred), "mae": float(np.abs(g.err).mean()), "bias": float(g.err.mean()), "mean_obs": g.y.mean()}), include_groups=False).reset_index()
# same months for the persistence baseline
pb = tp[tp.model == "Persistence"].copy(); pb["month"] = pd.to_datetime(df.loc[pb.row_id, C.DATE]).dt.to_period("M").astype(str).to_numpy()
monthly["rmse_persistence"] = monthly.month.map(pb.groupby("month").apply(lambda g: M.rmse(g.y, g.pred), include_groups=False))
monthly.to_csv(PARTS / "test_monthly.csv", index=False)
bins = pd.cut(b.y, [0, 10, 25, 50, np.inf], labels=["<10", "10-25", "25-50", ">50"], right=False)
lvl = b.groupby(bins, observed=True).apply(lambda g: pd.Series({"n": len(g), "rmse": M.rmse(g.y, g.pred), "mae": float(np.abs(g.err).mean()), "bias_pred_minus_obs": float(g.err.mean())}), include_groups=False).reset_index().rename(columns={"y": "pm25_level"})
lvl.to_csv(PARTS / "test_by_level.csv", index=False)
seen = b.groupby("seen_in_development").apply(lambda g: pd.Series({"n_rows": len(g), "n_stations": g.station.nunique(), **M.metrics(g.y, g.pred)}), include_groups=False).reset_index()
seen.to_csv(PARTS / "test_seen_unseen.csv", index=False)
st_err = b.groupby("station").apply(lambda g: pd.Series({"n": len(g), "rmse": M.rmse(g.y, g.pred), "bias": float(g.err.mean()), "mean_obs": g.y.mean()}), include_groups=False).reset_index()
st_err = st_err.merge(df.drop_duplicates(C.STATION)[[C.STATION, "sensor_name", "latitude", "longitude"]].rename(columns={C.STATION: "station"}), on="station")
st_err.to_csv(PARTS / "test_station_errors.csv", index=False)
est, lo, hi = ST.cluster_boot_rmse(b.y, b.pred, b.station)
json.dump({"rmse_pooled": est, "ci95_low": lo, "ci95_high": hi, "bootstrap": "station-cluster bootstrap, %d resamples" % C.N_BOOT, "n_rows": len(b), "n_stations": int(b.station.nunique()),
           "test_start": str(b.date.min().date()), "test_end": str(b.date.max().date())}, open(PARTS / "test_ci.json", "w"), indent=1)
print(monthly.round(2).to_string()); print(lvl.round(2).to_string()); print(seen.round(2).to_string()); print("CI", est, lo, hi)
