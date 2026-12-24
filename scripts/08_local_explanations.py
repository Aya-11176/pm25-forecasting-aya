"""Section 6.7.3: representative days (low / medium / high / extreme + largest error), top-3 configurations compared on the same cases."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src import config as C, preprocessing as P, features as F, models as M, evaluation as E, splits as S, explain as EX

PARTS = C.RESULTS / "parts"
sel = json.load(open(C.RESULTS / "selected_config.json")); top3 = sel["top3"]
df = P.load_raw(); X = F.build_features(df); y = df[C.TARGET]; cols = E.feature_columns("full34")
tr, va = S.load_folds("temporal")[4]            # last temporal fold: 2024-02-21 .. 2024-12-31
models = {f"GB_tuned_rank{i}": M.make_gb_pipeline(c).fit(X.iloc[tr][cols], y.iloc[tr]) for i, c in enumerate(top3, 1)}
Xva, yva = X.iloc[va][cols], y.iloc[va]
preds = {k: m.predict(Xva) for k, m in models.items()}
err = np.abs(preds["GB_tuned_rank1"] - yva.to_numpy())
cases = {"low (<10)": (yva < 10), "medium (10-25)": (yva >= 10) & (yva < 25), "high (25-50)": (yva >= 25) & (yva < 50), "extreme (>50)": (yva >= 50)}
chosen = {}
for name, mask in cases.items():                # the case closest to the class median keeps the choice deterministic and unbiased
    sub = yva[mask]; chosen[name] = sub.index[np.argmin(np.abs(sub.to_numpy() - sub.median()))]
chosen["largest error (rank-1 model)"] = yva.index[int(err.argmax())]
med = X.iloc[tr][cols].median(); rows = []
for name, ix in chosen.items():
    pos = list(yva.index).index(ix); r = {"case": name, "row_id": ix, "date": df.loc[ix, C.DATE].date(), "station": df.loc[ix, "sensor_name"], "observed": float(yva.loc[ix])}
    for k in preds: r[f"pred_{k}"] = float(preds[k][pos]); r[f"abs_err_{k}"] = abs(r[f"pred_{k}"] - r["observed"])
    base, sens = EX.median_substitution_sensitivity(models["GB_tuned_rank1"], Xva.loc[ix], med, cols)
    top = sens.reindex(sens.abs().sort_values(ascending=False).index).head(3)
    r["top3_sensitive_features(rank1)"] = "; ".join(f"{k} (value {Xva.loc[ix, k]:.3g} vs training median {med[k]:.3g}: {v:+.1f})" for k, v in top.items())
    rows.append(r)
pd.DataFrame(rows).to_csv(PARTS / "local_cases.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string())
