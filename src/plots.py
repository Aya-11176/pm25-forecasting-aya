"""Figure helpers shared by scripts and notebooks (matplotlib, headless-safe)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config as C

PAL = {"blue": "#2f6db5", "orange": "#e07b39", "green": "#3a9a6b", "red": "#c8423b", "purple": "#7a5ea8",
       "grey": "#6b7280", "gold": "#c9a227", "teal": "#2a9d8f"}
SCHEME_COLOR = {"temporal": PAL["blue"], "spatial": PAL["green"], "standard": PAL["orange"]}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "font.size": 9.5, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "figure.autolayout": False})


def save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES / name, bbox_inches="tight")
    return fig


def target_distribution(df, name=None):
    t = df[C.TARGET]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].hist(t, bins=120, color=PAL["blue"]); ax[0].set_yscale("log")
    ax[0].set(title="PM2.5 daily value (log-scaled counts)", xlabel="ug/m3", ylabel="rows")
    for v, c in [(25, PAL["gold"]), (50, PAL["red"])]: ax[0].axvline(v, color=c, ls="--", lw=1.2, label=f">{v}: {100*(t>v).mean():.2f}%")
    ax[0].legend()
    ax[1].hist(np.log1p(t), bins=80, color=PAL["teal"]); ax[1].set(title="log1p(PM2.5): much closer to symmetric", xlabel="log(1 + ug/m3)")
    ax[2].boxplot(t, vert=True, showfliers=True, flierprops=dict(marker=".", markersize=2, alpha=.4), widths=.5)
    ax[2].set(title=f"Boxplot (skew = {t.skew():.1f})", xticks=[], ylabel="ug/m3")
    if name: save(fig, name)
    return fig


def key_variables(df, name=None):
    cols = [("target", "PM2.5 (ug/m3)"), ("AOD", "AOD"), ("NO2", "NO2 (mol/m2)"), ("CO", "CO (mol/m2)"), ("O3", "O3 (mol/m2)"),
            ("temperature_celsius", "Temperature (degC)"), ("pressure_mb", "Pressure (mb)"), ("wind_u", "Wind u (m/s)")]
    fig, ax = plt.subplots(2, 8, figsize=(17, 5), gridspec_kw={"height_ratios": [3, 1.6]})
    for i, (c, lab) in enumerate(cols):
        s = df[c].dropna()
        ax[0, i].hist(s, bins=60, color=PAL["blue"]); ax[0, i].set_title(lab, fontsize=9); ax[0, i].tick_params(labelsize=7)
        ax[1, i].boxplot(s, vert=False, widths=.6, flierprops=dict(marker=".", markersize=2, alpha=.3)); ax[1, i].set_yticks([]); ax[1, i].tick_params(labelsize=7)
    if name: save(fig, name)
    return fig


def seasonal_boxplots(df, name=None):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    d = df.assign(month=df[C.DATE].dt.month, year=df[C.DATE].dt.year, dow=df[C.DATE].dt.dayofweek)
    for a, k, ttl in zip(ax, ["month", "year", "dow"], ["By month", "By year", "By weekday (0 = Mon)"]):
        groups = [g[C.TARGET].to_numpy() for _, g in d.groupby(k)]
        a.boxplot(groups, tick_labels=sorted(d[k].unique()), showfliers=False, patch_artist=True, boxprops=dict(facecolor="#d6e4f5"))
        a.set(title=f"PM2.5 {ttl} (outliers hidden)", ylabel="ug/m3")
        if k == "year": a.tick_params(axis="x", labelsize=7)
    if name: save(fig, name)
    return fig


def missingness_heatmap(df, name=None):
    s = df[C.SENTINEL5P].isna().groupby([df[C.DATE].dt.year.rename("y"), df[C.DATE].dt.month.rename("m")]).mean() * 100
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for a, c in zip(ax, C.SENTINEL5P):
        m = s[c].unstack("m")
        im = a.imshow(m.to_numpy(), aspect="auto", cmap="magma_r", vmin=0, vmax=100)
        a.set(title=f"{c}: % missing", xticks=range(12), xticklabels=range(1, 13), yticks=range(len(m)), yticklabels=m.index); a.grid(False)
    fig.colorbar(im, ax=ax, fraction=.02, label="% missing")
    if name: save(fig, name)
    return fig


def station_coverage(st, name=None):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].hist(st["coverage"] * 100, bins=25, color=PAL["blue"]); ax[0].set(title="Calendar coverage per station", xlabel="% of days between first and last obs that exist")
    ax[1].hist(st["n_obs"], bins=25, color=PAL["teal"]); ax[1].set(title="Rows per station", xlabel="rows")
    ax[2].hist(st["max_gap_days"].clip(upper=400), bins=30, color=PAL["orange"]); ax[2].set(title="Longest gap per station (clipped at 400 d)", xlabel="days")
    if name: save(fig, name)
    return fig


def station_map(st, dev_ids=None, name=None):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    sc = ax[0].scatter(st.longitude, st.latitude, c=st.pm25_mean, s=40, cmap="viridis"); fig.colorbar(sc, ax=ax[0], label="mean PM2.5")
    ax[0].set(title="Stations (colour = mean PM2.5)", xlabel="longitude", ylabel="latitude")
    ax[1].hist(st["nearest_km"].clip(upper=60), bins=40, color=PAL["purple"]); ax[1].set(title="Distance to nearest other station", xlabel="km (clipped at 60)", ylabel="stations")
    if name: save(fig, name)
    return fig


def correlation_heatmap(c, title, name=None, annot=False):
    fig, ax = plt.subplots(figsize=(0.33 * len(c) + 4, 0.33 * len(c) + 3))
    im = ax.imshow(c.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
    ax.set_xticks(range(len(c))); ax.set_xticklabels(c.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(c))); ax.set_yticklabels(c.index, fontsize=7); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=.04)
    if annot:
        for i in range(len(c)):
            for j in range(len(c)): ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    if name: save(fig, name)
    return fig


def aod_relationship(df, name=None):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    d = df[df.AOD < 1.5]
    season = d[C.DATE].dt.month.map(lambda m: "DJF" if m in (12, 1, 2) else "MAM" if m in (3, 4, 5) else "JJA" if m in (6, 7, 8) else "SON")
    cols = dict(DJF=PAL["blue"], MAM=PAL["green"], JJA=PAL["red"], SON=PAL["orange"])
    for s, c in cols.items():
        g = d[season == s]; ax[0].scatter(g.AOD, g[C.TARGET].clip(upper=100), s=3, alpha=.25, color=c, label=s)
    ax[0].set(title="PM2.5 vs AOD by season", xlabel="AOD", ylabel="PM2.5 (clipped at 100)"); ax[0].legend(markerscale=4)
    bins = pd.qcut(d.AOD, 12); g = d.groupby(bins, observed=True)[C.TARGET].median()
    ax[1].plot(range(len(g)), g.values, "o-", color=PAL["blue"]); ax[1].set(title="Median PM2.5 per AOD decile-ish bin", xlabel="AOD bin (low -> high)", ylabel="median PM2.5")
    wb = pd.cut(np.hypot(d.wind_u, d.wind_v), [0, 1, 2, 3, 50], labels=["<1", "1-2", "2-3", ">3"])
    rr = d.groupby(wb, observed=True).apply(lambda x: x.AOD.corr(x[C.TARGET], method="spearman"), include_groups=False)
    ax[2].bar(rr.index.astype(str), rr.values, color=PAL["teal"]); ax[2].set(title="AOD-PM2.5 Spearman by wind speed (m/s)", ylabel="rho")
    if name: save(fig, name)
    return fig


def outlier_methods(df, flags, name=None):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    labels = {"iqr_high": "IQR (>Q3+1.5 IQR)", "z_gt3": "|z|>3", "zlog_gt3": "|z|>3 on log1p", "iforest": "Isolation Forest"}
    ax[0].bar([labels[c] for c in flags], flags.sum().to_numpy(), color=[PAL["blue"], PAL["orange"], PAL["green"], PAL["purple"]])
    ax[0].set(title="Rows flagged by each method", ylabel="rows"); ax[0].tick_params(axis="x", labelsize=8)
    ax[1].scatter(df.AOD, df[C.TARGET].clip(upper=100), s=3, color="#c9d3df", label="all rows")
    f = flags["iforest"]; ax[1].scatter(df.AOD[f], df[C.TARGET][f].clip(upper=100), s=5, color=PAL["purple"], label="Isolation Forest")
    f = flags["z_gt3"]; ax[1].scatter(df.AOD[f], df[C.TARGET][f].clip(upper=100), s=14, color=PAL["red"], marker="x", label="|z|>3")
    ax[1].set(xlim=(0, 1.5), title="Where flagged rows sit", xlabel="AOD", ylabel="PM2.5 (clipped at 100)"); ax[1].legend(markerscale=2)
    if name: save(fig, name)
    return fig


def acf_pacf(acfs, pacfs, name=None):
    A, Pc = np.array(acfs), np.array(pacfs); k = np.arange(A.shape[1])
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for a, M, ttl in zip(ax, [A, Pc], ["ACF", "PACF"]):
        for row in M: a.plot(k, row, color="#b9c7d8", lw=.8)
        a.plot(k, np.nanmedian(M, 0), "o-", color=PAL["blue"], label="median of stations")
        a.axhline(0, color="k", lw=.6); a.axhline(.36, color=PAL["red"], ls=":", lw=.8, label="approx. 95% band (n=30)"); a.axhline(-.36, color=PAL["red"], ls=":", lw=.8)
        a.set(title=f"{ttl} of PM2.5 on contiguous 30+ day runs ({len(M)} stations)", xlabel="lag (days)")
    ax[0].legend()
    if name: save(fig, name)
    return fig


def lag_decay(ac, name=None):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    a = ac[(ac.item == "target") & ac.metric.str.startswith("median_station")]
    lags = [int(m.split("lag")[1]) for m in a.metric]
    ax.bar([str(l) for l in lags], a.value.to_numpy(), color=PAL["blue"]); ax.set(title="PM2.5(t) vs PM2.5(t-k): median station correlation", xlabel="k (days)", ylabel="Pearson r")
    for i, v in enumerate(a.value): ax.text(i, v + .01, f"{v:.2f}", ha="center")
    if name: save(fig, name)
    return fig


def drift(drift_df, name=None):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    y = drift_df[drift_df.section == "target_drift_year"].pivot(index="item", columns="metric", values="value")
    ax[0].errorbar(y.index, y["median"], yerr=[np.zeros(len(y)), y["iqr"]], fmt="o-", color=PAL["blue"], capsize=3); ax[0].set(title="Yearly median PM2.5 (+IQR bar)", ylabel="ug/m3")
    ax[1].bar(y.index, y["share_gt25_pct"], color=PAL["orange"]); ax[1].set(title="% of days above 25 ug/m3, per year")
    m = drift_df[drift_df.section == "target_drift_month"].pivot(index="item", columns="metric", values="value"); m.index = m.index.astype(int); m = m.sort_index()
    ax[2].plot(m.index, m["median"], "o-", color=PAL["teal"], label="median"); ax[2].plot(m.index, m["median"] + m["iqr"], "--", color=PAL["grey"], label="median + IQR")
    ax[2].set(title="Seasonal cycle (month)", xlabel="month"); ax[2].legend()
    if name: save(fig, name)
    return fig


def leadlag(ll, name=None):
    p = ll.pivot(index="variable", columns="shift_days", values="spearman")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    im = ax.imshow(p.to_numpy(), cmap="RdBu_r", vmin=-.3, vmax=.3, aspect="auto"); ax.grid(False)
    ax.set(xticks=range(p.shape[1]), xticklabels=p.columns, yticks=range(p.shape[0]), yticklabels=p.index,
           title="Spearman corr: PM2.5(t) vs X(t+j)   (j<0 = X from the past)", xlabel="shift j (days)")
    for i in range(p.shape[0]):
        for j in range(p.shape[1]): ax.text(j, i, f"{p.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    if name: save(fig, name)
    return fig


def folds_timeline(df, folds_by_scheme, name=None):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    d = df[C.DATE].to_numpy()
    for k, (tr, va) in enumerate(folds_by_scheme["temporal"]):
        ax[0].plot([d[tr].min(), d[tr].max()], [k, k], lw=7, color=PAL["blue"], solid_capstyle="butt", label="train" if k == 0 else None)
        ax[0].plot([d[va].min(), d[va].max()], [k, k], lw=7, color=PAL["orange"], solid_capstyle="butt", label="validation" if k == 0 else None)
    t0 = df.index[df["set"] == C.TEST_SET].min()
    ax[0].plot([d[t0], d[-1]], [5, 5], lw=7, color=PAL["red"], solid_capstyle="butt", label="sealed test")
    ax[0].set(yticks=range(6), yticklabels=[f"fold {k}" for k in range(5)] + ["final test"], title="Temporal CV (expanding window)"); ax[0].legend(loc="upper left"); ax[0].invert_yaxis()
    st = df.groupby(C.STATION)[["latitude", "longitude"]].first()
    colors = plt.cm.tab10(np.arange(5))
    for k, (tr, va) in enumerate(folds_by_scheme["spatial"]):
        ids = df.iloc[va][C.STATION].unique(); s = st.loc[ids]
        ax[1].scatter(s.longitude, s.latitude, s=45, color=colors[k], label=f"val fold {k}", edgecolor="k", linewidth=.3)
    ax[1].set(title="Spatial CV: which stations are held out", xlabel="longitude", ylabel="latitude"); ax[1].legend(fontsize=7)
    if name: save(fig, name)
    return fig
