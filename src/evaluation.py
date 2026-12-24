"""Cross-validation runner, grid search and test evaluation."""
from __future__ import annotations
import itertools, time, hashlib, json, platform, sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from . import config as C, models as M, splits as S, features as F


def feature_columns(feature_set: str = "full34", drop=()):
    cols = list(F.FEATURE_ORDER)
    if feature_set == "no_history23":
        cols = [c for c in cols if c not in C.FAMILIES["PM25_history"]]
    elif feature_set != "full34":
        raise ValueError(feature_set)
    return [c for c in cols if c not in set(drop)]


def run_cv(df, X, scheme, model_factory, columns, folds=None, label="", trim_outliers=False, extra=None, callback=None):
    """Fit a fresh model on every training fold; return (fold-level metrics DataFrame, OOF predictions DataFrame)."""
    folds = S.load_folds(scheme) if folds is None else folds
    y = df[C.TARGET]; rows, oof = [], []
    for k, (tr, va) in enumerate(folds):
        Xtr, Xva = X.iloc[tr][columns], X.iloc[va][columns]
        ytr, yva = y.iloc[tr], y.iloc[va]
        if trim_outliers:                       # threshold learned on this training fold only
            keep = M.zscore_trim_mask(ytr); Xtr, ytr = Xtr[keep], ytr[keep]
        model = model_factory(Xtr)
        pred, fit_s, pred_s = M.fit_predict(model, Xtr, ytr, Xva)
        met = M.metrics(yva, pred)
        if callback is not None: callback(model, k, Xva, yva, Xtr)
        n_trees, n_leaves = M.tree_counts(model)
        rows.append({"scheme": scheme, "fold": k, "variant": label, "n_features": len(columns), "n_train": len(ytr), "n_val": len(va),
                     "n_val_stations": df.iloc[va][C.STATION].nunique(), **met, "fit_time_s": fit_s, "predict_time_s": pred_s,
                     "n_trees": n_trees, "n_leaves": n_leaves, **(extra or {})})
        oof.append(pd.DataFrame({"row_id": df.index[va], "fold": k, "y": yva.to_numpy(), "pred": np.asarray(pred), "variant": label, "scheme": scheme}))
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True)


# --------------------------------------------------------------------------- grid search (staged)
def _grid_task(Xtr, ytr, Xva, yva, fold, lr, depth, n_list):
    t0 = time.perf_counter()
    imp = SimpleImputer(strategy="median", add_indicator=True).fit(Xtr)
    A, B = imp.transform(Xtr), imp.transform(Xva)
    gb = GradientBoostingRegressor(n_estimators=max(n_list), learning_rate=lr, max_depth=depth, random_state=C.SEED).fit(A, ytr)
    fit_s = time.perf_counter() - t0
    out = []
    for i, p in enumerate(gb.staged_predict(B), start=1):
        if i in n_list:
            out.append({"fold": fold, "n_estimators": i, "learning_rate": lr, "max_depth": depth, **M.metrics(yva, p),
                        "fit_time_s_500_run": fit_s})
    return out


def grid_search_temporal(df, X, columns, n_jobs=2, space=None, cache_dir=None):
    """Full grid on the shared temporal folds. n_estimators levels share one 500-tree run (staged predictions),
    which is exactly equivalent to separate fits because sklearn's boosting is deterministic given the seed.
    Every finished (fold, lr, depth) task is checkpointed to cache_dir so an interrupted run can resume."""
    from pathlib import Path
    space = space or C.SEARCH_SPACE
    n_list = sorted(space["n_estimators"]); folds = S.load_folds("temporal"); y = df[C.TARGET]
    cache = Path(cache_dir) if cache_dir else None
    if cache: cache.mkdir(parents=True, exist_ok=True)
    tasks = []
    for k, (tr, va) in enumerate(folds):
        for lr, d in itertools.product(space["learning_rate"], space["max_depth"]):
            tasks.append((len(tr) * d, k, lr, d))
    tasks.sort(reverse=True)
    f = lambda k, lr, d: cache / f"f{k}_lr{lr}_d{d}.csv"
    todo = [t for t in tasks if not (cache and f(t[1], t[2], t[3]).exists())]
    t0 = time.perf_counter()
    for i in range(0, len(todo), n_jobs):
        chunk = todo[i:i + n_jobs]
        res = Parallel(n_jobs=n_jobs)(
            delayed(_grid_task)(X.iloc[folds[k][0]][columns], y.iloc[folds[k][0]], X.iloc[folds[k][1]][columns], y.iloc[folds[k][1]], k, lr, d, n_list)
            for _, k, lr, d in chunk)
        for (_, k, lr, d), r in zip(chunk, res):
            if cache: pd.DataFrame(r).to_csv(f(k, lr, d), index=False)
        print(f"grid: {min(i + n_jobs, len(todo))}/{len(todo)} tasks done, {time.perf_counter() - t0:.0f}s", flush=True)
    parts = [pd.read_csv(f(k, lr, d)) for _, k, lr, d in tasks] if cache else []
    return pd.concat(parts, ignore_index=True), time.perf_counter() - t0


def environment_info():
    import sklearn, scipy, matplotlib
    return {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": __import__("os").cpu_count(),
            "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__}


def config_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]
