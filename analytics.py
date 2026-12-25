"""analytics.py - reusable analytical functions for the G-14 Divvy project.

Contents (no Streamlit code, so the notebook, the dashboard and the command line share the same logic):
  * design tokens          Okabe-Ito colour-blind-safe palette used by charts everywhere
  * detect_anomalies       28-day rolling baseline screening of daily demand
  * cluster_stations       standardised K-means station segmentation (+ per-station silhouette)
  * cluster_diagnostics    honest quality summary of a clustering (used by the dashboard limitation panel)
  * select_k / run_*       the batch jobs that write data/processed/*.csv and docs/*.json
  * forecast backtest      walk-forward demand forecasting extension (emerging-trends component)

Command line (reads data/processed, writes data/processed, docs and figures):
    python analytics.py                 # clusters + anomalies + forecast
    python analytics.py clusters        # only K-means selection and station clusters
    python analytics.py anomalies       # only the daily anomaly table
    python analytics.py forecast        # only the forecasting backtest and figure
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
P = ROOT / "data" / "processed"
SEED, MIN_TRIPS = 42, 2000

# ---------------------------------------------------------------- design tokens
MEMBER, CASUAL = "#0072B2", "#E69F00"
CLASSIC, EBIKE, SCOOTER = "#009E73", "#CC79A7", "#666666"
INK, GREY, LIGHT = "#222222", "#5F6B7A", "#E8EAED"
RIDER_COLORS = {"member": MEMBER, "casual": CASUAL}
BIKE_COLORS = {"classic_bike": CLASSIC, "electric_bike": EBIKE, "electric_scooter": SCOOTER}
CLUSTER_COLORS = ["#D55E00", "#56B4E9", "#009E73", "#CC79A7", "#8C6D1F", "#222222"]  # deliberately not member-blue / casual-orange
DIV_SCALE = [[0, CASUAL], [0.5, "#D9D9D9"], [1, MEMBER]]
SEQ_SCALE = [[0, "#E8F1F8"], [1, "#00406B"]]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DUR_ORDER = ["<1 min", "1-5 min", "5-10 min", "10-15 min", "15-20 min", "20-30 min",
             "30-45 min", "45-60 min", "1-2 h", "2-24 h", ">24 h"]


# ---------------------------------------------------------------- anomalies
def detect_anomalies(daily: pd.Series, window: int = 28, k: float = 2.0,
                     weekday_adjust: bool = True) -> pd.DataFrame:
    """Rolling baseline screening. daily: trips per day, DatetimeIndex (daily, no gaps).
    Baseline for day t = mean/SD of the previous `window` days (t excluded).
    weekday_adjust: values divided by a weekday factor (mean of weekday / overall mean,
    computed over the whole series) first, so ordinary weekend/weekday swings are not flagged.
    Flag if |x - mean| > k * SD. First `window` days have no baseline (NaN)."""
    s = daily.astype(float).asfreq("D").fillna(0)
    if weekday_adjust:
        f = s.groupby(s.index.dayofweek).mean() / s.mean()
        factor = s.index.dayofweek.map(f).to_numpy()
    else:
        factor = np.ones(len(s))
    adj = s / factor
    base = adj.shift(1).rolling(window, min_periods=window)
    mu, sd = base.mean(), base.std()
    z = (adj - mu) / sd
    out = pd.DataFrame({"trips": s, "adjusted": adj, "baseline": mu * factor,
                        "lower": (mu - k * sd) * factor, "upper": (mu + k * sd) * factor,
                        "z": z})
    out["flag"] = np.where(z > k, "High", np.where(z < -k, "Low", ""))
    out["pct_vs_baseline"] = out["trips"] / out["baseline"] - 1
    out["weekday"] = out.index.day_name()
    return out

def holiday_names(idx: pd.DatetimeIndex) -> pd.Series:
    """US federal holiday name (context only) for each date, '' if none."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    cal = USFederalHolidayCalendar()
    h = cal.holidays(start=idx.min(), end=idx.max(), return_name=True)
    return pd.Series(idx.map(lambda d: h.get(d, "")), index=idx)

# ---------------------------------------------------------------- clustering
CLUSTER_FEATURES = {
    "trips_per_active_day": ("Demand (trips/active day)", True),
    "share_member": ("Member share", False),
    "share_electric": ("E-bike share", False),
    "share_weekend": ("Weekend share", False),
    "share_am_peak": ("AM-peak share (7-9h)", False),
    "share_pm_peak": ("PM-peak share (16-18h)", False),
    "mean_duration_min": ("Mean duration (min)", True),
    "mean_distance_km": ("Mean distance (km)", False),
    "net_flow_ratio": ("Net-flow ratio", False),
    "lat": ("Latitude", False),
    "lng": ("Longitude", False),
}

def describe_cluster(z_row: pd.Series, thresh: float = 0.5, top: int = 3) -> str:
    """Plain-language description built only from standardized feature deviations."""
    z = z_row[[c for c in CLUSTER_FEATURES]].astype(float)
    z = z[z.abs() >= thresh].reindex(z[z.abs() >= thresh].abs().sort_values(ascending=False).index)[:top]
    if z.empty: return "Close to the average station on every feature."
    parts = [f"{'higher' if v > 0 else 'lower'} {CLUSTER_FEATURES[c][0].split(' (')[0].lower()}" for c, v in z.items()]
    return "Stands out by: " + ", ".join(parts) + "."

def cluster_stations(sp: pd.DataFrame, k: int, min_trips: int = 2000, seed: int = 42):
    """Standardised K-means on station features. Clusters are numbered by mean demand
    (1 = busiest) so numbering is reproducible. Returns (stations, z-profile, raw profile, pca_var, loadings)."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_samples
    from sklearn.preprocessing import StandardScaler
    feats = list(CLUSTER_FEATURES)
    d = sp[sp.trips >= min_trips].dropna(subset=feats).copy().reset_index(drop=True)
    X = d[feats].copy()
    for c, (_, lg) in CLUSTER_FEATURES.items():
        if lg: X[c] = np.log1p(X[c])
    Z = StandardScaler().fit_transform(X)
    lab = KMeans(k, n_init=50, random_state=seed).fit_predict(Z)
    order = d.assign(l=lab).groupby("l").trips_per_active_day.mean().sort_values(ascending=False).index
    remap = {o: i + 1 for i, o in enumerate(order)}
    d["cluster"] = [remap[l] for l in lab]
    d["silhouette"] = silhouette_samples(Z, lab)   # per-station fit: < 0 means closer to another cluster
    pca = PCA(2, random_state=seed).fit(Z); pc = pca.transform(Z)
    d["pc1"], d["pc2"] = pc[:, 0], pc[:, 1]
    zdf = pd.DataFrame(Z, columns=feats); zdf["cluster"] = d.cluster.to_numpy()
    zprof = zdf.groupby("cluster").mean()
    prof = d.groupby("cluster")[feats].mean()
    prof.insert(0, "stations", d.groupby("cluster").size()); prof.insert(1, "total_trips", d.groupby("cluster").trips.sum())
    prof["description"] = [describe_cluster(zprof.loc[c]) for c in prof.index]
    load = pd.DataFrame(pca.components_.T, index=feats, columns=["PC1", "PC2"])
    return d, zprof, prof, [float(v) for v in pca.explained_variance_ratio_], load


def cluster_diagnostics(d: pd.DataFrame, k: int, ksel: pd.DataFrame | None = None) -> dict:
    """Quality summary for a clustering returned by cluster_stations (needs the 'silhouette' column).
    Everything shown to users about how far the clusters can be trusted comes from here."""
    s = d["silhouette"]
    per = d.groupby("cluster").silhouette.mean().round(3)
    out = dict(k=k, n=len(d), silhouette=float(s.mean()),
               share_negative=float((s < 0).mean()), n_negative=int((s < 0).sum()),
               per_cluster=per.to_dict(), sizes=d.cluster.value_counts().sort_index().to_dict(),
               weakest_cluster=int(per.idxmin()), strongest_cluster=int(per.idxmax()))
    if ksel is not None and (ksel.k == k).any():
        out["stability_ari"] = float(ksel.set_index("k").loc[k, "stability_ari_mean"])
    return out

def silhouette_label(v: float) -> str:
    """Conventional reading of an average silhouette (Kaufman & Rousseeuw, 1990): above 0.50 reasonable structure,
    0.26 to 0.50 weak structure, 0.25 or below no substantial structure."""
    return "reasonable structure" if v > 0.50 else "weak structure" if v > 0.25 else "very weak structure (no substantial structure on the usual scale)"

# ---------------------------------------------------------------- batch job: clustering
def select_k(Z: np.ndarray, ks=range(2, 9), seed: int = SEED) -> pd.DataFrame:
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    rows = []
    for k in ks:
        lab = KMeans(k, n_init=20, random_state=seed).fit_predict(Z)
        aris = [adjusted_rand_score(lab, KMeans(k, n_init=5, random_state=s).fit_predict(Z)) for s in range(1, 9)]
        rows.append(dict(k=k, silhouette=silhouette_score(Z, lab), inertia=KMeans(k, n_init=20, random_state=seed).fit(Z).inertia_,
                         stability_ari_mean=float(np.mean(aris)), min_cluster_size=int(np.bincount(lab).min())))
    return pd.DataFrame(rows)

def run_clustering() -> dict:
    from sklearn.preprocessing import StandardScaler
    sp = pd.read_csv(P / "station_profile.csv")
    d0 = sp[sp.trips >= MIN_TRIPS].dropna(subset=list(CLUSTER_FEATURES)).copy()
    X = d0[list(CLUSTER_FEATURES)].copy()
    for c, (_, lg) in CLUSTER_FEATURES.items():
        if lg: X[c] = np.log1p(X[c])
    Z = StandardScaler().fit_transform(X)
    ks = select_k(Z)
    cand = ks[(ks.k.between(3, 6)) & (ks.min_cluster_size >= 15)]
    best_k = int(cand.sort_values("silhouette", ascending=False).iloc[0].k)
    d, zprof, prof, pvar, loadings = cluster_stations(sp, best_k, MIN_TRIPS, SEED)
    d.to_csv(P / "station_clusters.csv", index=False)
    prof.round(4).to_csv(P / "cluster_profile.csv"); zprof.round(4).to_csv(P / "cluster_profile_zscores.csv")
    ks.round(4).to_csv(P / "cluster_k_selection.csv", index=False); loadings.round(3).to_csv(P / "cluster_pca_loadings.csv")
    diag = cluster_diagnostics(d, best_k, ks)
    print(ks.round(3).to_string()); print(prof.round(2).to_string())
    return dict(stations_clustered=len(d), min_trips=MIN_TRIPS, best_k=best_k, silhouette=diag["silhouette"],
                stability_ari=diag.get("stability_ari"), share_stations_negative_silhouette=diag["share_negative"],
                silhouette_reading=silhouette_label(diag["silhouette"]), pca_var=pvar)

# ---------------------------------------------------------------- batch job: anomalies
def run_anomalies() -> dict:
    cd = pd.read_parquet(P / "cube_date_hour.parquet")
    daily = cd.groupby("start_date").trips.sum()
    an = detect_anomalies(daily, 28, 2.0, True); an["holiday"] = holiday_names(an.index)
    an.round(3).to_csv(P / "daily_anomalies.csv", index_label="date")
    raw = detect_anomalies(daily, 28, 2.0, False)
    print(an[an.flag != ""][["trips", "baseline", "z", "flag", "holiday"]].round(2).to_string())
    return dict(anomaly_days_weekday_adjusted=int((an.flag != "").sum()), anomaly_days_unadjusted=int((raw.flag != "").sum()),
                days_with_baseline=int(an.z.notna().sum()), anomaly_high=int((an.flag == "High").sum()),
                anomaly_low=int((an.flag == "Low").sum()), flagged_on_us_holiday=int(((an.flag != "") & (an.holiday != "")).sum()))

# ---------------------------------------------------------------- batch job: forecasting extension
FORECAST_MODELS = ["naive7", "yearago", "ets", "gboost"]

def run_forecast(test_start: str = "2025-07-01", horizons=(1, 7)) -> pd.DataFrame:
    """Walk-forward backtest of daily-trips forecasts. Models: naive7 (same weekday last week),
    yearago (t-364 scaled by recent level ratio), ets (damped-trend Holt-Winters on log trips),
    gboost (HistGradientBoosting on calendar + level + year-ago features, refit weekly).
    Every model sees only data available at the forecast origin."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    warnings.filterwarnings("ignore")
    cube = pd.read_parquet(P / "cube_date_hour.parquet")
    daily = cube.groupby("start_date").trips.sum().asfreq("D").fillna(0)
    y = daily.to_numpy(float); n = len(y); dates = daily.index
    hol = (holiday_names(dates) != "").to_numpy().astype(int)
    T0 = int(np.where(dates == test_start)[0][0])

    def mean_win(o, k): return y[o - k + 1:o + 1].mean()
    def feats(o, h):
        t = o + h; m28 = mean_win(o, 28); lag = t - 7 * int(np.ceil(h / 7))
        ya = y[t - 364] if t - 364 >= 0 else np.nan
        prev28 = y[o - 28 + 1 - 364:o + 1 - 364].mean() if o - 28 + 1 - 364 >= 0 else np.nan
        doy = dates[t].dayofyear
        return [dates[t].dayofweek, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25), hol[t],
                mean_win(o, 7) / m28, y[lag] / m28, (ya / m28) if ya == ya else np.nan, (m28 / prev28) if prev28 == prev28 else np.nan], m28, lag, ya, prev28

    rows = []
    for h in horizons:
        X_all, y_all, o_all = [], [], []
        for o in range(28, n - h):
            f, m28, *_ = feats(o, h); X_all.append(f); y_all.append(y[o + h] / m28); o_all.append(o)
        X_all, y_all, o_all = np.array(X_all, float), np.array(y_all), np.array(o_all)
        model = None
        for o in range(T0 - h, n - h):
            t = o + h
            f, m28, lag, ya, prev28 = feats(o, h)
            if (o - (T0 - h)) % 7 == 0:   # weekly refit using only targets known at origin o
                ok = o_all + h <= o
                model = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=10, random_state=SEED).fit(X_all[ok], y_all[ok])
            p_gb = model.predict(np.array([f], float))[0] * m28
            p_ya = ya * (m28 / prev28) if ya == ya and prev28 == prev28 else np.nan
            fit = ExponentialSmoothing(np.log1p(y[:o + 1]), trend="add", damped_trend=True, seasonal="add", seasonal_periods=7).fit()
            p_ets = float(np.expm1(fit.forecast(7)[h - 1]))
            rows.append(dict(horizon=h, date=dates[t], actual=y[t], naive7=y[lag], yearago=p_ya, ets=p_ets, gboost=p_gb))
    return pd.DataFrame(rows)

def forecast_metrics(bt: pd.DataFrame, flags: pd.Series) -> pd.DataFrame:
    bt = bt.assign(flag=bt.date.map(flags).fillna("")); out = []
    for h, g in bt.groupby("horizon"):
        for m in FORECAST_MODELS:
            e = (g[m] - g.actual).abs(); ok = g[m].notna()
            out.append(dict(horizon_days=h, model=m, n=int(ok.sum()), MAE=e[ok].mean(), WAPE_pct=100 * e[ok].sum() / g.actual[ok].sum(),
                            MAPE_pct=100 * (e[ok] / g.actual[ok]).mean(), bias_pct=100 * (g[m][ok] - g.actual[ok]).sum() / g.actual[ok].sum(),
                            MAE_flagged_days=e[ok & (g.flag != "")].mean(), MAE_other_days=e[ok & (g.flag == "")].mean(), flagged_n=int((ok & (g.flag != "")).sum())))
    return pd.DataFrame(out).round(2)

def forecast_figure(bt: pd.DataFrame, met: pd.DataFrame, flags: pd.Series, path: Path) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [2.2, 1]})
    g = bt[bt.horizon == 7].assign(flag=lambda x: x.date.map(flags).fillna(""))
    ax[0].plot(g.date, g.actual, color=INK, lw=1.6, label="Actual")
    ax[0].plot(g.date, g.gboost, color=EBIKE, lw=1.4, label="Gradient boosting")
    ax[0].plot(g.date, g.naive7, color=CLASSIC, lw=1.2, ls="--", label="Same weekday last week")
    fl = g[g.flag != ""]; ax[0].scatter(fl.date, fl.actual, marker="v", s=36, color=CASUAL, zorder=3, label="Flagged day (Section 5)")
    ax[0].set_title("Seven-day-ahead forecasts, July to December 2025", loc="left", fontweight="bold", fontsize=12)
    ax[0].set_ylim(0, 40000); ax[0].set_ylabel("Trips per day"); ax[0].legend(frameon=False, ncol=2, fontsize=9, loc="upper right")
    ax[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k")); ax[0].tick_params(axis="x", rotation=30)
    mm = met[met.horizon_days == 7].set_index("model").loc[FORECAST_MODELS]
    b = ax[1].bar(["Last week", "Year ago\n(scaled)", "Holt-\nWinters", "Gradient\nboosting"], mm.WAPE_pct, color=[CLASSIC, GREY, MEMBER, EBIKE], edgecolor="white", linewidth=2)
    for r, v in zip(b, mm.WAPE_pct): ax[1].text(r.get_x() + r.get_width() / 2, v + 0.3, f"{v:.1f}%", ha="center", fontsize=10)
    ax[1].set_title("Error at 7 days (WAPE, lower is better)", loc="left", fontweight="bold", fontsize=12); ax[1].set_ylim(0, mm.WAPE_pct.max() * 1.2)
    plt.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)

def run_forecast_job() -> None:
    bt = run_forecast(); bt.to_csv(P / "forecast_backtest.csv", index=False)
    flags = pd.read_csv(P / "daily_anomalies.csv", parse_dates=["date"]).set_index("date").flag
    met = forecast_metrics(bt, flags); met.to_csv(ROOT / "docs" / "forecast_metrics.csv", index=False)
    (ROOT / "figures").mkdir(exist_ok=True); forecast_figure(bt, met, flags, ROOT / "figures" / "fig15_forecast.png")
    print(met.to_string(index=False)); print("saved figures/fig15_forecast.png")

# ---------------------------------------------------------------- command line
def main(argv: list[str]) -> None:
    what = argv[0] if argv else "all"
    if what not in ("all", "clusters", "anomalies", "forecast"):
        sys.exit(__doc__)
    summ = {}
    if what in ("all", "clusters"): summ.update(run_clustering())
    if what in ("all", "anomalies"): summ.update(run_anomalies())
    if summ:
        f = ROOT / "docs" / "visual_analytics_summary.json"
        old = json.loads(f.read_text()) if f.exists() else {}
        old.update(summ); f.write_text(json.dumps(old, indent=2)); print(json.dumps(old, indent=2))
    if what in ("all", "forecast"): run_forecast_job()

if __name__ == "__main__":
    main(sys.argv[1:])
