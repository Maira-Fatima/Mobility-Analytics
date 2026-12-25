"""G-14 Bike-Sharing Mobility Analytics - interactive dashboard (Divvy, Chicago, Jan 2024 - Dec 2025).
Run:  streamlit run app.py
Reads only the small aggregated cubes in data/processed (no raw trip rows, no individual riders)."""
from __future__ import annotations
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (MEMBER, CASUAL, CLASSIC, EBIKE, SCOOTER, INK, GREY, LIGHT, RIDER_COLORS, BIKE_COLORS, CLUSTER_COLORS,  # noqa: E402
                       DIV_SCALE, SEQ_SCALE, WEEKDAYS, DUR_ORDER, CLUSTER_FEATURES, detect_anomalies, holiday_names,
                       cluster_stations, cluster_diagnostics, silhouette_label)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "processed"
st.set_page_config(page_title="G-14 Divvy Mobility Analytics", page_icon="🚲", layout="wide")
# ---- presentation helpers (UI only; analytical logic lives in analytics.py)
def fmt_int(x): return f"{int(round(x)):,}"
def fmt_pct(x, d=1): return f"{100*x:.{d}f}%"

def style_fig(fig, height=330, legend=True):
    """Common thin, quiet chart styling."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=44, b=8), template="simple_white",
        font=dict(family="Inter, Segoe UI, Arial", size=12, color=INK),
        title=dict(font=dict(size=14, color=INK), x=0, xanchor="left"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None, font=dict(size=11)), showlegend=legend,
        hoverlabel=dict(bgcolor="white", font_size=12, font_color=INK),
        paper_bgcolor="white", plot_bgcolor="white")
    fig.update_xaxes(showgrid=False, linecolor=LIGHT, tickfont=dict(color=GREY), automargin=True)
    fig.update_yaxes(gridcolor=LIGHT, zeroline=False, linecolor="white", tickfont=dict(color=GREY))
    return fig

NET_SCALE = [[0, "#D55E00"], [0.5, "#D9D9D9"], [1, "#56B4E9"]]
VEH_LABEL = {"classic_bike": "Classic bike", "electric_bike": "Electric bike", "electric_scooter": "Electric scooter"}
RID_LABEL = {"member": "Member", "casual": "Casual"}

# ------------------------------------------------------------------ data
@st.cache_resource(show_spinner="Loading aggregated data ...")
def load():
    dh = pd.read_parquet(DATA / "cube_date_hour.parquet")
    db = pd.read_parquet(DATA / "cube_duration_bins.parquet")
    sw = pd.read_parquet(DATA / "cube_station_week.parquet")
    od = pd.read_parquet(DATA / "cube_od_month.parquet")
    for df, cols in ((dh, ["member_casual", "rideable_type"]), (db, ["member_casual", "rideable_type", "dur_bin"]),
                     (sw, ["role", "member_casual", "rideable_type", "station"]),
                     (od, ["year_month", "member_casual", "rideable_type", "start_station", "end_station"])):
        for c in cols: df[c] = df[c].astype("category")
    cats = pd.CategoricalDtype(sorted(set(od.start_station.cat.categories) | set(od.end_station.cat.categories)))
    od["start_station"] = od.start_station.astype(cats); od["end_station"] = od.end_station.astype(cats)
    sp = pd.read_csv(DATA / "station_profile.csv")
    hm = pd.read_csv(DATA / "station_hour_matrix.csv").set_index("station")
    return dh, db, sw, od, sp, hm

dh, db, sw, od, sp, hm = load()
DMIN, DMAX = dh.start_date.min().date(), dh.start_date.max().date()
STATIONS = list(sp.sort_values("trips", ascending=False).station)
COORD = sp.set_index("station")[["lat", "lng"]]

# ------------------------------------------------------------------ state (cross-filter plumbing)
for k, v in {"dr": (DMIN, DMAX), "riders": list(RID_LABEL), "bikes": list(VEH_LABEL), "gran": "Week",
             "station": "(none)", "_sig": {}}.items():
    st.session_state.setdefault(k, v)
if "_pending_dr" in st.session_state: st.session_state["dr"] = st.session_state.pop("_pending_dr")
if "_pending_station" in st.session_state: st.session_state["station"] = st.session_state.pop("_pending_station")

def reset_all():
    st.session_state.update(dr=(DMIN, DMAX), riders=list(RID_LABEL), bikes=list(VEH_LABEL), gran="Week", station="(none)")

def new_click(ev, key, getter):
    """Return the newly clicked value of a plotly selection (once), else None."""
    pts = ev.selection.points if ev is not None and ev.selection else []
    sig = tuple(getter(p) for p in pts)
    if sig != st.session_state["_sig"].get(key, ()):
        st.session_state["_sig"][key] = sig
        return sig[0] if sig else None
    return None

# ------------------------------------------------------------------ sidebar: global filters
with st.sidebar:
    st.header("Global filters")
    st.caption("Every tab responds to these filters except Segments, which clusters stations over all 24 months (stated on that tab).")
    dr = st.slider("Date range", DMIN, DMAX, key="dr", format="YYYY-MM-DD")
    riders_sel = st.multiselect("Rider type", list(RID_LABEL), key="riders", format_func=RID_LABEL.get)
    bikes_sel = st.multiselect("Vehicle type", list(VEH_LABEL), key="bikes", format_func=VEH_LABEL.get)
    gran = st.radio("Trend granularity", ["Day", "Week", "Month"], key="gran", horizontal=True)
    st.selectbox("Focus station (cross-filter)", ["(none)"] + STATIONS, key="station",
                 help="Also set by clicking a station on the map or in a bar chart.")
    st.button("Reset all filters", on_click=reset_all, width="stretch")
    st.divider()
    st.caption("Click a month bar on the Overview to zoom the date range. Click a station on the map or a bar to focus it.")

if not riders_sel or not bikes_sel:
    st.warning("Select at least one rider type and one vehicle type."); st.stop()
S, E = pd.Timestamp(dr[0]), pd.Timestamp(dr[1])
FOCUS = st.session_state["station"] if st.session_state["station"] != "(none)" else None
RS, BS = tuple(riders_sel), tuple(bikes_sel)

def sel(df, start=S, end=E, date_col="start_date"):
    m = (df[date_col] >= start) & (df[date_col] <= end)
    if "member_casual" in df: m &= df.member_casual.isin(RS)
    if "rideable_type" in df: m &= df.rideable_type.isin(BS)
    return df[m]

f = sel(dh)
if f.empty:
    st.warning("No trips match the current filters."); st.stop()
ndays = (E - S).days + 1

# ------------------------------------------------------------------ header + KPIs
st.title("🚲 Divvy Bike-Sharing Mobility Analytics - Chicago")
st.caption(f"Jan 2024 - Dec 2025 · {fmt_int(dh.trips.sum())} trips in the cleaned dataset · showing "
           f"{S:%d %b %Y} - {E:%d %b %Y} ({ndays} days) · {', '.join(RID_LABEL[r] for r in RS)} · "
           f"{', '.join(VEH_LABEL[b] for b in BS)}")

def kpis(d, n_days):
    t = d.trips.sum()
    return dict(total=t, per_day=t / n_days, member=d.loc[d.member_casual == "member", "trips"].sum() / t if t else np.nan,
                ebike=d.loc[d.rideable_type == "electric_bike", "trips"].sum() / t if t else np.nan,
                dur=d.dur_sum.sum() / d.valid_n.sum() if d.valid_n.sum() else np.nan)

cur = kpis(f, ndays)
pS, pE = S - pd.Timedelta(days=ndays), S - pd.Timedelta(days=1)
prev = kpis(sel(dh, pS, pE), ndays) if pS.date() >= DMIN else None

def delta(key, kind="rel"):
    if prev is None or prev["total"] == 0: return None
    a, b = cur[key], prev[key]
    if kind == "rel": return f"{(a / b - 1) * 100:+.1f}% vs previous period"
    if kind == "pp": return f"{(a - b) * 100:+.1f} pp vs previous period"
    return f"{a - b:+.1f} min vs previous period"

c = st.columns(5)
c[0].metric("Total trips", fmt_int(cur["total"]), delta("total"), delta_color="off", border=True)
c[1].metric("Avg trips per day", fmt_int(cur["per_day"]), delta("per_day"), delta_color="off", border=True)
c[2].metric("Member share", fmt_pct(cur["member"]), delta("member", "pp"), delta_color="off", border=True,
            help="Member trips / all selected trips")
c[3].metric("E-bike share", fmt_pct(cur["ebike"]), delta("ebike", "pp"), delta_color="off", border=True,
            help="Electric-bike trips / all selected trips (scooters counted separately)")
c[4].metric("Mean trip duration", f"{cur['dur']:.1f} min", delta("dur", "min"), delta_color="off", border=True,
            help="Mean over valid durations (1 min - 24 h) only")
if prev is None:
    st.caption("Previous-period comparison is unavailable because the preceding equal-length window starts before Jan 2024.")

def table_view(df, label="View data table"):
    with st.expander(label):
        st.dataframe(df, width="stretch")

tab_ov, tab_map, tab_flow, tab_seg, tab_ano, tab_dec = st.tabs(
    ["Overview", "Stations & map", "Flows (origin-destination)", "Segments (clusters)", "Anomalies", "Decisions & notes"])

# ------------------------------------------------------------------ station aggregates (weekly cube)
@st.cache_data(show_spinner=False)
def station_metrics(s, e, riders, bikes):
    w = sw[(sw.week_start >= s - pd.Timedelta(days=6)) & (sw.week_start <= e) &
           sw.member_casual.isin(riders) & sw.rideable_type.isin(bikes)]
    # station labels as plain strings: categorical indexes break the joins below when a filter leaves a group empty
    st_ = w[w.role == "start"].assign(station=lambda x: x.station.astype(str), member_trips=lambda x: x.trips.where(x.member_casual == "member", 0))
    en = w[w.role == "end"].assign(station=lambda x: x.station.astype(str))
    a = st_.groupby("station").agg(starts=("trips", "sum"), valid=("valid_n", "sum"), dur=("dur_sum", "sum"), member_starts=("member_trips", "sum"))
    a = a.join(en.groupby("station").trips.sum().rename("ends"), how="left").fillna(0)
    a["member_share"] = a.member_starts / a.starts.replace(0, np.nan)
    a["mean_dur"] = a.dur / a.valid.replace(0, np.nan)
    a["net"] = a.starts - a.ends
    a["net_ratio"] = a.net / (a.starts + a.ends).replace(0, np.nan)
    return a.join(COORD).reset_index()

SM = station_metrics(S, E, RS, BS)

# ================================================================== OVERVIEW
with tab_ov:
    freq = {"Day": "D", "Week": "W-MON", "Month": "MS"}[gran]
    kw = dict(label="left", closed="left") if gran == "Week" else {}
    t = (f.groupby([pd.Grouper(key="start_date", freq=freq, **kw), "member_casual"], observed=True).trips.sum()
         .unstack(fill_value=0).reset_index())
    tl = t.melt("start_date", var_name="Rider", value_name="Trips")
    tl["Rider"] = tl["Rider"].astype(str).map(RID_LABEL)
    fig = px.line(tl, x="start_date", y="Trips", color="Rider", title=f"Trips per {gran.lower()}",
                  color_discrete_map={RID_LABEL[k]: v for k, v in RIDER_COLORS.items()}, markers=(gran == "Month"))
    fig.update_traces(line_width=2, hovertemplate="%{x|%d %b %Y}<br>%{y:,.0f} trips<extra>%{fullData.name}</extra>")
    fig.update_xaxes(rangeslider_visible=False, title=None); fig.update_yaxes(title="Trips")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(style_fig(fig, 340), width="stretch")
    st.caption("Partial first/last periods are shown as they are. Week = Monday start. Use the sidebar slider or click a month bar below to change the date range.")
    table_view(t.rename(columns={"start_date": "period"}), "Data table: trend")

    r1 = st.columns([3, 2])
    # --- month bars (click to zoom)
    mb = sel(dh, pd.Timestamp(DMIN), pd.Timestamp(DMAX))
    mb = mb.assign(month=mb.start_date.dt.strftime("%Y-%m")).groupby(["month", "member_casual"], observed=True).trips.sum().reset_index()
    mb["Rider"] = mb.member_casual.astype(str).map(RID_LABEL)
    inr = {m for m in pd.period_range(S, E, freq="M").strftime("%Y-%m")}
    fig = px.bar(mb, x="month", y="trips", color="Rider", barmode="stack", title="Monthly trips - click a bar to zoom the date range",
                 color_discrete_map={RID_LABEL[k]: v for k, v in RIDER_COLORS.items()})
    for tr in fig.data:
        mths = [x for x in tr.x]; tr.marker.opacity = [1.0 if m in inr else 0.3 for m in mths]
    fig.update_traces(marker_line_color="white", marker_line_width=1, hovertemplate="%{x}<br>%{y:,.0f} trips<extra>%{fullData.name}</extra>")
    fig.update_xaxes(title=None, tickangle=-60, type="category"); fig.update_yaxes(title="Trips")
    ev = r1[0].plotly_chart(style_fig(fig, 330), width="stretch", key="monthbars", on_select="rerun", selection_mode="points")
    m = new_click(ev, "monthbars", lambda p: p["x"])
    if m:
        a = pd.Period(m, "M"); st.session_state["_pending_dr"] = (max(a.start_time.date(), DMIN), min(a.end_time.date(), DMAX)); st.rerun()
    r1[0].caption("Faded bars lie outside the selected date range.")

    # --- rider composition
    rc = f.groupby("member_casual", observed=True).trips.sum().reset_index()
    rc["Rider"] = rc.member_casual.astype(str).map(RID_LABEL)
    fig = px.pie(rc, names="Rider", values="trips", hole=0.6, title="Rider composition",
                 color="Rider", color_discrete_map={RID_LABEL[k]: v for k, v in RIDER_COLORS.items()})
    fig.update_traces(textinfo="label+percent", textfont_color="white", marker_line_color="white", marker_line_width=2,
                      hovertemplate="%{label}: %{value:,.0f} trips (%{percent})<extra></extra>", sort=False)
    r1[1].plotly_chart(style_fig(fig, 330, legend=False), width="stretch")

    # --- year over year: same calendar months, 2024 vs 2025 (follows rider/vehicle filters, ignores the date range so both years are comparable)
    yy = sel(dh, pd.Timestamp(DMIN), pd.Timestamp(DMAX)).assign(year=lambda x: x.start_date.dt.year.astype(str), m=lambda x: x.start_date.dt.month)
    yy = yy.groupby(["year", "m"], observed=True).trips.sum().reset_index()
    MN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    yy["Month"] = yy.m.map(lambda i: MN[i - 1])
    fig = px.line(yy, x="Month", y="trips", color="year", markers=True, title="Same months, two years (year over year)",
                  color_discrete_map={"2024": "#8A94A6", "2025": INK}, category_orders={"Month": MN})
    fig.update_traces(line_width=2.4, hovertemplate="%{x} %{fullData.name}<br>%{y:,.0f} trips<extra></extra>")
    for tr in fig.data:
        if tr.name == "2024": tr.line.dash = "dash"
    fig.update_xaxes(title=None); fig.update_yaxes(title="Trips per month", rangemode="tozero")
    yc = st.columns([3, 2])
    yc[0].plotly_chart(style_fig(fig, 330), width="stretch")
    pv = yy.pivot(index="m", columns="year", values="trips").reindex(range(1, 13))
    if {"2024", "2025"} <= set(pv.columns):
        pv["chg"] = pv["2025"] / pv["2024"] - 1
        ok = pv.dropna(subset=["chg"])
        if len(ok):
            lo, hi = ok.chg.idxmin(), ok.chg.idxmax()
            yc[1].markdown("**Year-over-year change (2025 vs 2024)**")
            yc[1].metric(f"Largest fall: {MN[lo - 1]}", f"{ok.chg[lo]:+.0%}", border=True)
            yc[1].metric(f"Largest rise: {MN[hi - 1]}", f"{ok.chg[hi]:+.0%}", border=True)
    yc[1].caption("Follows the rider and vehicle filters but ignores the date range, so both years stay comparable. "
                  "Sep 2024 includes 144k electric-scooter trips (a vehicle type absent from other months), which inflates that month; "
                  "untick Electric scooter in the sidebar to remove it.")
    table_view(pv.rename(index=dict(enumerate(MN, 1))).round(3), "Data table: trips by month and year")

    r2 = st.columns(2)
    # --- vehicle mix by month
    vm = f.assign(month=f.start_date.dt.strftime("%Y-%m")).groupby(["month", "rideable_type"], observed=True).trips.sum().reset_index()
    vm["share"] = vm.trips / vm.groupby("month").trips.transform("sum"); vm["Vehicle"] = vm.rideable_type.astype(str).map(VEH_LABEL)
    fig = px.bar(vm, x="month", y="share", color="Vehicle", title="Vehicle mix by month (share of trips)",
                 color_discrete_map={VEH_LABEL[k]: v for k, v in BIKE_COLORS.items()},
                 category_orders={"Vehicle": list(VEH_LABEL.values())}, custom_data=["trips"])
    fig.update_traces(marker_line_color="white", marker_line_width=1, hovertemplate="%{x}<br>%{y:.1%} (%{customdata[0]:,.0f} trips)<extra>%{fullData.name}</extra>")
    fig.update_yaxes(tickformat=".0%", title=None); fig.update_xaxes(title=None, tickangle=-60, type="category")
    r2[0].plotly_chart(style_fig(fig, 330), width="stretch")
    r2[0].caption("Electric scooters appear only in Sep 2024 (and a few trips in Aug 2024); see Notes.")

    # --- weekday x hour heatmap
    mode = r2[1].radio("Weekday x hour heatmap", ["Average trips per hour", "Member share"], horizontal=True, label_visibility="collapsed")
    dows = pd.Series(pd.date_range(S, E)).dt.dayofweek.value_counts()
    g = f.assign(dow=f.start_date.dt.dayofweek).groupby(["dow", "hour"], observed=True)
    tot = g.trips.sum().unstack(fill_value=0).reindex(index=range(7), columns=range(24), fill_value=0)
    if mode == "Average trips per hour":
        z = tot.div(dows.reindex(range(7)).fillna(1).to_numpy(), axis=0)
        fig = go.Figure(go.Heatmap(z=z.values, x=list(range(24)), y=WEEKDAYS, colorscale=SEQ_SCALE, xgap=1, ygap=1,
                        colorbar=dict(title="Trips", thickness=10), hovertemplate="%{y} %{x}:00<br>%{z:,.0f} trips per day-hour<extra></extra>"))
        ttl = "Demand by weekday and hour"
    elif len(RS) == 2:
        mem = f[f.member_casual == "member"].assign(dow=lambda x: x.start_date.dt.dayofweek).groupby(["dow", "hour"], observed=True).trips.sum()
        mem = mem.unstack(fill_value=0).reindex(index=range(7), columns=range(24), fill_value=0)
        z = (mem / tot.replace(0, np.nan)); mid = cur["member"]
        fig = go.Figure(go.Heatmap(z=z.values, x=list(range(24)), y=WEEKDAYS, colorscale=DIV_SCALE, xgap=1, ygap=1, zmid=mid,
                        colorbar=dict(title="Member share", thickness=10, tickformat=".0%"), hovertemplate="%{y} %{x}:00<br>member share %{z:.0%}<extra></extra>"))
        ttl = f"Member share by weekday and hour (grey = overall {mid:.0%})"
    else:
        fig = go.Figure(); ttl = "Member share needs both rider types selected"
    fig.update_layout(title=ttl); fig.update_yaxes(autorange="reversed", title=None); fig.update_xaxes(title="Hour of day", dtick=2)
    r2[1].plotly_chart(style_fig(fig, 330, legend=False), width="stretch")
    table_view(tot.rename(index=dict(enumerate(WEEKDAYS))), "Data table: total trips by weekday and hour")

    r3 = st.columns(2)
    # --- duration distribution
    dbf = sel(db); dbf = dbf[~dbf.dur_bin.astype(str).str.contains("invalid")]
    dd = dbf.groupby(["member_casual", "dur_bin"], observed=True).trips.sum().reset_index()
    dd["share"] = dd.trips / dd.groupby("member_casual", observed=True).trips.transform("sum"); dd["Rider"] = dd.member_casual.astype(str).map(RID_LABEL)
    dd["dur_bin"] = pd.Categorical(dd.dur_bin.astype(str), DUR_ORDER, ordered=True); dd = dd.sort_values("dur_bin")
    fig = px.bar(dd, x="dur_bin", y="share", color="Rider", barmode="group", title="Trip-duration distribution (share of each rider group)",
                 color_discrete_map={RID_LABEL[k]: v for k, v in RIDER_COLORS.items()}, custom_data=["trips"])
    fig.update_traces(hovertemplate="%{x}<br>%{y:.1%} (%{customdata[0]:,.0f} trips)<extra>%{fullData.name}</extra>")
    fig.update_yaxes(tickformat=".0%", title=None); fig.update_xaxes(title="Duration", type="category")
    r3[0].plotly_chart(style_fig(fig, 330), width="stretch")
    r3[0].caption("Durations under 1 min and over 24 h are shown here but excluded from the mean-duration KPI; non-positive durations are omitted.")

    # --- top stations
    top = SM.nlargest(10, "starts").sort_values("starts")
    fig = go.Figure(go.Bar(x=top.starts, y=top.station, orientation="h", customdata=np.c_[top.member_share, top.mean_dur],
                           marker=dict(color=top.member_share, colorscale=DIV_SCALE, cmid=cur["member"], cmin=0, cmax=1, line=dict(color="white", width=1),
                                       colorbar=dict(title="Member share", thickness=10, tickformat=".0%")),
                           hovertemplate="%{y}<br>%{x:,.0f} starts<br>member share %{customdata[0]:.0%}<br>mean duration %{customdata[1]:.1f} min<extra></extra>"))
    fig.update_layout(title="Top 10 start stations - click a bar to focus"); fig.update_xaxes(title="Trips started")
    ev = r3[1].plotly_chart(style_fig(fig, 330, legend=False), width="stretch", key="topbars", on_select="rerun", selection_mode="points")
    v = new_click(ev, "topbars", lambda p: p["y"])
    if v: st.session_state["_pending_station"] = v; st.rerun()
    r3[1].caption("Station views use weekly resolution (weeks overlapping the range) and only trips with a recorded start station (about 80% of trips).")

# ================================================================== STATIONS & MAP
with tab_map:
    mc = st.columns([2, 2, 2, 3])
    metric = mc[0].selectbox("Colour stations by", ["Member share", "Trips started", "Mean duration (min)", "Net flow ratio (starts - ends)"])
    minn = mc[1].slider("Minimum trips started", 0, 2000, 100, step=50)
    base = mc[2].radio("Base map", ["Street map", "Plain coordinates"], horizontal=True,
                       help="Street map loads tiles from the internet; Plain coordinates works offline.")
    mdf = SM[(SM.starts >= minn)].dropna(subset=["lat", "lng"]).copy()
    mc[3].markdown(f"**{len(mdf):,}** stations shown · {fmt_int(mdf.starts.sum())} trips started")
    col, ttl, scale, mid = {"Member share": ("member_share", "Member share", DIV_SCALE, cur["member"]),
                            "Trips started": ("starts", "Trips started", SEQ_SCALE, None),
                            "Mean duration (min)": ("mean_dur", "Mean duration (min)", SEQ_SCALE, None),
                            "Net flow ratio (starts - ends)": ("net_ratio", "Net flow ratio", NET_SCALE, 0)}[metric]
    if metric.startswith("Net"):
        lim = float(mdf.net_ratio.abs().quantile(0.98)) if len(mdf) else 0.1
        mdf["c"] = mdf.net_ratio.clip(-lim, lim)
    elif metric.startswith("Member"): mdf["c"] = mdf.member_share
    else: mdf["c"] = mdf[col].clip(upper=mdf[col].quantile(0.98))
    mdf["size"] = np.sqrt(mdf.starts.clip(lower=1))
    mdf["Focus"] = np.where(mdf.station == FOCUS, "focus", "")
    hov = dict(station=True, starts=":,.0f", ends=":,.0f", member_share=":.0%", mean_dur=":.1f", net_ratio=":+.3f", c=False, size=False, lat=False, lng=False, Focus=False)
    cs = dict(color_continuous_scale=scale)
    if mid is not None:
        lim_ = (mdf.c - mid).abs().max() if len(mdf) else 1
        cs.update(range_color=(mid - lim_, mid + lim_) if metric.startswith("Net") else (0, 1), color_continuous_midpoint=mid)
    if len(mdf):
        if base == "Street map":
            fig = px.scatter_map(mdf, lat="lat", lon="lng", color="c", size="size", size_max=18, hover_name="station", hover_data=hov,
                                 custom_data=["station"], map_style="carto-positron", zoom=10.2, center=dict(lat=41.88, lon=-87.65), **cs)
        else:
            fig = px.scatter(mdf, x="lng", y="lat", color="c", size="size", size_max=16, hover_name="station", hover_data=hov, custom_data=["station"], **cs)
            fig.update_yaxes(scaleanchor="x", scaleratio=1 / 0.744, title="Latitude", range=[41.64, 42.07]); fig.update_xaxes(title="Longitude", range=[-87.95, -87.5])
            fig.update_traces(marker=dict(line=dict(width=0.5, color="white"), opacity=0.85))
        if FOCUS and FOCUS in set(mdf.station):
            r = mdf[mdf.station == FOCUS].iloc[0]
            if base == "Street map":
                fig.add_trace(go.Scattermap(lat=[r.lat], lon=[r.lng], mode="markers", marker=dict(size=22, color="#222222", opacity=0.9), hoverinfo="skip", showlegend=False, name="Focus"))
                fig.add_trace(go.Scattermap(lat=[r.lat], lon=[r.lng], mode="markers", marker=dict(size=14, color="white"), hoverinfo="skip", showlegend=False))
            else:
                fig.add_trace(go.Scatter(x=[r.lng], y=[r.lat], mode="markers", marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(width=3, color="#222222")), hoverinfo="skip", showlegend=False))
        fig.update_layout(coloraxis_colorbar=dict(title=ttl, thickness=10), title=f"Stations - colour: {metric.lower()}, size: trips started (click to focus)")
        ev = st.plotly_chart(style_fig(fig, 560, legend=False), width="stretch", key="map", on_select="rerun", selection_mode="points")
        v = new_click(ev, "map", lambda p: (p.get("customdata") or [p.get("hovertext")])[0])
        if v: st.session_state["_pending_station"] = v; st.rerun()
        st.caption("Positive net flow = more departures than arrivals (the station drains); negative = more arrivals (it fills). "
                   "Colours are capped at the 98th percentile so a few extreme stations do not wash out the scale.")
    else:
        st.info("No stations meet the minimum-trips threshold.")

    st.subheader("Station detail" + (f": {FOCUS}" if FOCUS else ""))
    if not FOCUS:
        st.info("Click a station on the map or a bar, or choose a Focus station in the sidebar, to see its profile.")
    else:
        row = SM[SM.station == FOCUS]
        if row.empty: st.warning("This station has no trips under the current filters.")
        else:
            r = row.iloc[0]; d1 = st.columns(5)
            d1[0].metric("Trips started", fmt_int(r.starts), border=True); d1[1].metric("Trips ended", fmt_int(r.ends), border=True)
            d1[2].metric("Net (starts - ends)", f"{r.net:+,.0f}", border=True); d1[3].metric("Member share", fmt_pct(r.member_share), border=True)
            d1[4].metric("Mean duration", f"{r.mean_dur:.1f} min", border=True)
            dcols = st.columns(3)
            h = hm.loc[FOCUS] if FOCUS in hm.index else None
            if h is not None:
                fig = px.bar(x=list(range(24)), y=h.values, title="Starts by hour (all 24 months, unfiltered)")
                fig.update_traces(marker_color=GREY, marker_line_color="white", marker_line_width=1, hovertemplate="%{x}:00 - %{y:,.0f} starts<extra></extra>")
                fig.update_xaxes(title="Hour", dtick=3); fig.update_yaxes(title=None)
                dcols[0].plotly_chart(style_fig(fig, 280, legend=False), width="stretch")
            w = sw[(sw.station == FOCUS) & (sw.week_start >= S - pd.Timedelta(days=6)) & (sw.week_start <= E) & sw.member_casual.isin(RS) & sw.rideable_type.isin(BS)]
            ww = w.groupby(["week_start", "role"], observed=True).trips.sum().reset_index(); ww["Role"] = ww.role.astype(str).map({"start": "Starts", "end": "Ends"})
            fig = px.line(ww, x="week_start", y="trips", color="Role", title="Weekly starts and ends",
                          color_discrete_map={"Starts": "#56B4E9", "Ends": "#D55E00"})
            fig.update_traces(line_width=2, hovertemplate="%{x|%d %b %Y}<br>%{y:,.0f}<extra>%{fullData.name}</extra>"); fig.update_xaxes(title=None); fig.update_yaxes(title=None)
            dcols[1].plotly_chart(style_fig(fig, 280), width="stretch")
            rm = w[w.role == "start"].groupby("member_casual", observed=True).trips.sum().reset_index(); rm["Rider"] = rm.member_casual.astype(str).map(RID_LABEL)
            fig = px.bar(rm, x="Rider", y="trips", color="Rider", title="Starts by rider type", color_discrete_map={RID_LABEL[k]: v for k, v in RIDER_COLORS.items()})
            fig.update_traces(marker_line_color="white", hovertemplate="%{x}: %{y:,.0f}<extra></extra>"); fig.update_xaxes(title=None); fig.update_yaxes(title=None)
            dcols[2].plotly_chart(style_fig(fig, 280, legend=False), width="stretch")
            st.caption("Hourly profile uses the full 24 months and ignores the filters; the other two panels follow the filters.")
    st.subheader("Station ranking table")
    rk = SM[SM.starts >= max(minn, 1)][["station", "starts", "ends", "net", "member_share", "mean_dur"]].sort_values("starts", ascending=False)
    st.dataframe(rk, width="stretch", hide_index=True, height=300, column_config={
        "station": "Station", "starts": st.column_config.NumberColumn("Starts", format="localized"), "ends": st.column_config.NumberColumn("Ends", format="localized"),
        "net": st.column_config.NumberColumn("Net (starts - ends)", format="%+d"), "member_share": st.column_config.ProgressColumn("Member share", format="percent", min_value=0, max_value=1),
        "mean_dur": st.column_config.NumberColumn("Mean duration (min)", format="%.1f")})

# ================================================================== FLOWS
@st.cache_data(show_spinner=False)
def od_months(s, e, riders, bikes):
    ms = set(pd.period_range(s, e, freq="M").strftime("%Y-%m"))
    return od[od.year_month.isin(ms) & od.member_casual.isin(riders) & od.rideable_type.isin(bikes)]

@st.cache_data(show_spinner=False)
def od_pairs(s, e, riders, bikes, drop_round):
    d = od_months(s, e, riders, bikes)
    if drop_round: d = d[d.start_station != d.end_station]
    g = d.groupby(["start_station", "end_station"], observed=True).agg(trips=("trips", "sum"), valid=("valid_n", "sum"), dur=("dur_sum", "sum")).reset_index()
    g = g[g.trips > 0]; g["mean_dur"] = g.dur / g.valid.replace(0, np.nan)
    return g

with tab_flow:
    st.info("Origin-destination views follow the **date, rider and vehicle** filters, like the other tabs. Two differences: the date range snaps to whole months, "
            "and only trips with both a start and an end station are counted, restricted to station pairs that have at least 30 trips over the two years "
            "(all vehicle and rider types together). A narrow filter can therefore show pairs with fewer than 30 trips.")
    fc = st.columns([2, 3, 2, 2])
    direction = fc[0].radio("Direction", ["From the station (destinations)", "Into the station (origins)"])
    default_station = FOCUS or STATIONS[0]
    # a station newly focused elsewhere (map, bar, PCA, sidebar) becomes this tab's station too; the tab's own choice still sticks otherwise
    if FOCUS and FOCUS != st.session_state.get("_flow_focus_seen"):
        st.session_state["flow_station"] = FOCUS
    st.session_state["_flow_focus_seen"] = FOCUS
    fstation = fc[1].selectbox("Station", STATIONS, index=STATIONS.index(default_station), key="flow_station")
    topn = fc[2].slider("Show top N", 5, 25, 12)
    drop_round = fc[3].checkbox("Exclude round trips", value=True, help="Round trip = same start and end station.")
    odm = od_months(S, E, RS, BS); out = direction.startswith("From")
    mine = odm[odm.start_station == fstation] if out else odm[odm.end_station == fstation]
    other = "end_station" if out else "start_station"
    g = mine.groupby(other, observed=True).agg(trips=("trips", "sum"), valid=("valid_n", "sum"), dur=("dur_sum", "sum")).reset_index()
    g = g[g.trips > 0]; g["mean_dur"] = g.dur / g.valid.replace(0, np.nan)
    members = mine[mine.member_casual == "member"].groupby(other, observed=True).trips.sum()
    g["member_share"] = g[other].map(members).fillna(0) / g.trips
    g[other] = g[other].astype(str)
    rt = int(g.loc[g[other] == fstation, "trips"].sum()); tot_od = int(g.trips.sum())
    if g.empty:
        st.warning("No qualifying station pairs for this station, period, rider and vehicle selection.")
    else:
        k1 = st.columns(3); k1[0].metric("Trips in qualifying pairs", fmt_int(tot_od), border=True)
        k1[1].metric("Round trips (same station)", f"{fmt_int(rt)} ({rt / tot_od:.0%})", border=True)
        k1[2].metric("Distinct partner stations", fmt_int(len(g)), border=True)
        gt = (g[g[other] != fstation] if drop_round else g).nlargest(topn, "trips").sort_values("trips")
        if gt.empty:
            st.info(f"All {fmt_int(tot_od)} qualifying trips for this station and selection are round trips (same start and end station), "
                    "so nothing remains after excluding them. Untick 'Exclude round trips' to see them, or choose another station.")
        else:
            fig = go.Figure(go.Bar(x=gt.trips, y=gt[other], orientation="h", customdata=np.c_[gt.member_share, gt.mean_dur, gt.trips / tot_od],
                                   marker=dict(color=gt.member_share, colorscale=DIV_SCALE, cmin=0, cmax=1, cmid=cur["member"], line=dict(color="white", width=1),
                                               colorbar=dict(title="Member share", thickness=10, tickformat=".0%")),
                                   hovertemplate="%{y}<br>%{x:,.0f} trips (%{customdata[2]:.1%} of this station's pairs)<br>member share %{customdata[0]:.0%}<br>mean duration %{customdata[1]:.1f} min<extra></extra>"))
            fig.update_layout(title=(f"Top destinations from {fstation}" if out else f"Top origins into {fstation}"))
            fig.update_xaxes(title="Trips")
            st.plotly_chart(style_fig(fig, max(320, 26 * topn + 90), legend=False), width="stretch")
            table_view(g.sort_values("trips", ascending=False).round(3), "Data table: all partner stations")

    st.subheader("System-wide flows: busiest station pairs")
    sc = st.columns([2, 2])
    npairs = sc[0].slider("Number of pairs", 10, 30, 15); sc[1].caption("Uses the round-trip setting above.")
    pairs = od_pairs(S, E, RS, BS, drop_round).nlargest(npairs, "trips")
    if len(pairs):
        srcs = list(dict.fromkeys(pairs.start_station.astype(str))); dsts = list(dict.fromkeys(pairs.end_station.astype(str)))
        lab = [s_ + "  " for s_ in srcs] + [d_ for d_ in dsts]
        si = {s_: i for i, s_ in enumerate(srcs)}; di = {d_: len(srcs) + i for i, d_ in enumerate(dsts)}
        fig = go.Figure(go.Sankey(arrangement="snap", node=dict(label=lab, pad=14, thickness=12, color=GREY, line=dict(color="white", width=0.5)),
                                  link=dict(source=[si[s_] for s_ in pairs.start_station.astype(str)], target=[di[d_] for d_ in pairs.end_station.astype(str)],
                                            value=pairs.trips.tolist(), color="rgba(0,114,178,0.30)",
                                            hovertemplate="%{source.label} → %{target.label}<br>%{value:,.0f} trips<extra></extra>")))
        fig.update_layout(title="Origin (left) → destination (right); link width = trips")
        st.plotly_chart(style_fig(fig, 520, legend=False), width="stretch")
        pt = pairs.assign(start_station=pairs.start_station.astype(str), end_station=pairs.end_station.astype(str))[["start_station", "end_station", "trips", "mean_dur"]]
        table_view(pt.round(2), "Data table: busiest pairs")

# ================================================================== SEGMENTS
@st.cache_data(show_spinner="Clustering stations ...")
def clusters(k): return cluster_stations(sp, k, 2000, 42)

with tab_seg:
    ksel = pd.read_csv(DATA / "cluster_k_selection.csv"); bestk = int(ksel[(ksel.k.between(3, 6)) & (ksel.min_cluster_size >= 15)].sort_values("silhouette", ascending=False).iloc[0].k)
    sc = st.columns([2, 5])
    k = sc[0].slider("Number of clusters (k)", 2, 8, bestk, help=f"Default k = {bestk}: highest silhouette among k = 3-6 with every cluster ≥ 15 stations.")
    cd, zprof, prof, pvar, load = clusters(k)
    sc[1].info(f"K-means on {len(cd)} stations with ≥ 2,000 trips, using 11 standardised features (demand and duration log-transformed). "
               f"Clusters are computed on all 24 months and do **not** change with the date, rider or vehicle filters. Numbering: 1 = busiest.")
    dg = cluster_diagnostics(cd, k, ksel)
    st.warning(
        f"**How far to trust these clusters.** Average silhouette at k = {k} is **{dg['silhouette']:.2f}**, which is conventionally read as *{silhouette_label(dg['silhouette'])}* "
        f"(1 = well separated, 0 = overlapping). **{dg['n_negative']} of {dg['n']} stations ({dg['share_negative']:.0%})** are closer to another cluster than to their own, "
        f"and Cluster {dg['weakest_cluster']} is the loosest (average silhouette {dg['per_cluster'][dg['weakest_cluster']]:.2f}). "
        f"Re-running with other random seeds reproduces the grouping only partly (adjusted Rand index {dg['stability_ari']:.2f}, where 1 = identical).\n\n"
        "Treat the clusters as a convenient way to group stations for discussion, not as natural station types.")
    with st.expander("Limitations of the clustering (read before using it for a decision)", expanded=True):
        st.markdown(f"""
- **Weak separation:** stations vary along a continuum, so K-means cuts it into groups that overlap. The PCA plot shows this overlap directly; its two axes capture only {pvar[0] + pvar[1]:.0%} of the variance, so the picture itself is a partial view.
- **k is a judgement:** the default k = {bestk} has the best silhouette among k = 3 to 6 with every cluster at least 15 stations. Other values are almost as good (see *Silhouette by k*), and changing k moves stations between groups.
- **Only busy, docked stations:** {len(cd)} stations with at least 2,000 trips are clustered. About 20% of trips have no start station and are not represented, and low-use stations are left out.
- **Location is a feature:** latitude and longitude are among the 11 features, so nearby stations tend to share a cluster partly because of where they are, not only how they are used.
- **Method assumptions:** K-means assumes compact, similar-sized groups and depends on the feature choice, the log transform of demand and duration, and equal weighting after standardising.
- **Fixed period:** clusters use all 24 months and do not respond to the date, rider or vehicle filters. Seasonal or fleet changes inside the period are averaged out.
- **Description, not explanation:** the profile text only lists which features stand out. It does not say why a station behaves that way, and it should not drive operational decisions on its own.
""")
    sel_cl = st.multiselect("Show clusters", sorted(cd.cluster.unique()), default=sorted(cd.cluster.unique()), format_func=lambda c: f"Cluster {c}")
    cview = cd[cd.cluster.isin(sel_cl)].copy(); cview["Cluster"] = "Cluster " + cview.cluster.astype(str)
    cmap = {f"Cluster {c}": CLUSTER_COLORS[(c - 1) % len(CLUSTER_COLORS)] for c in sorted(cd.cluster.unique())}
    syms = {f"Cluster {c}": ["circle", "square", "diamond", "triangle-up", "cross", "x", "star", "hexagon"][(c - 1) % 8] for c in sorted(cd.cluster.unique())}
    s1 = st.columns(2)
    fig = px.scatter(cview, x="pc1", y="pc2", color="Cluster", symbol="Cluster", hover_name="station", color_discrete_map=cmap, symbol_map=syms,
                     custom_data=["station"], hover_data=dict(trips=":,.0f", share_member=":.0%", mean_duration_min=":.1f", pc1=False, pc2=False, Cluster=False),
                     title=f"Stations in 2-D (PCA: {pvar[0]:.0%} + {pvar[1]:.0%} of variance)")
    fig.update_traces(marker=dict(size=8, opacity=0.8, line=dict(width=0.5, color="white")))
    fig.update_xaxes(title="Component 1"); fig.update_yaxes(title="Component 2")
    ev = s1[0].plotly_chart(style_fig(fig, 420), width="stretch", key="pca", on_select="rerun", selection_mode="points")
    v = new_click(ev, "pca", lambda p: (p.get("customdata") or [None])[0])
    if v: st.session_state["_pending_station"] = v; st.rerun()
    cview["Cluster"] = cview.Cluster
    if base == "Street map":
        fig = px.scatter_map(cview, lat="lat", lon="lng", color="Cluster", hover_name="station", color_discrete_map=cmap, map_style="carto-positron", zoom=9.6,
                             center=dict(lat=41.89, lon=-87.65), custom_data=["station"], title="Cluster map (click a point to focus the station)")
        fig.update_traces(marker=dict(size=9, opacity=0.85))
    else:
        fig = px.scatter(cview, x="lng", y="lat", color="Cluster", symbol="Cluster", hover_name="station", color_discrete_map=cmap, symbol_map=syms, custom_data=["station"], title="Cluster map")
        fig.update_yaxes(scaleanchor="x", scaleratio=1 / 0.744, title="Latitude"); fig.update_xaxes(title="Longitude"); fig.update_traces(marker=dict(size=8, opacity=0.85, line=dict(width=0.5, color="white")))
    ev = s1[1].plotly_chart(style_fig(fig, 420), width="stretch", key="cmap", on_select="rerun", selection_mode="points")
    v = new_click(ev, "cmap", lambda p: (p.get("customdata") or [None])[0])
    if v: st.session_state["_pending_station"] = v; st.rerun()
    s1[1].caption("Base map follows the choice on the Stations & map tab.")

    s2 = st.columns([3, 2])
    zl = zprof.rename(columns={c: CLUSTER_FEATURES[c][0] for c in zprof.columns}); zl.index = [f"Cluster {i} (n={prof.loc[i, 'stations']})" for i in zl.index]
    zmax = max(1.0, float(np.abs(zl.values).max()))
    fig = go.Figure(go.Heatmap(z=zl.values, x=zl.columns, y=zl.index, colorscale=NET_SCALE, zmid=0, zmin=-zmax, zmax=zmax, xgap=1, ygap=1,
                               text=np.round(zl.values, 1), texttemplate="%{text}", colorbar=dict(title="z-score", thickness=10),
                               hovertemplate="%{y}<br>%{x}: %{z:.2f} SD from the all-station mean<extra></extra>"))
    fig.update_layout(title="Cluster profile (feature means in SD from the average station)"); fig.update_xaxes(tickangle=-40); fig.update_yaxes(autorange="reversed")
    s2[0].plotly_chart(style_fig(fig, 340, legend=False), width="stretch")
    fig = px.bar(ksel, x="k", y="silhouette", title="Silhouette by k"); fig.update_traces(marker_color=[("#222222" if kk == k else "#B8C0CA") for kk in ksel.k], hovertemplate="k=%{x}: %{y:.3f}<extra></extra>")
    fig.update_xaxes(type="category"); fig.update_yaxes(title=None); s2[1].plotly_chart(style_fig(fig, 340, legend=False), width="stretch")
    st.markdown("**Cluster profiles in original units** (descriptions are generated from the standardised deviations only; no interpretive labels are imposed)")
    pt = prof.copy(); pt["avg_silhouette"] = pd.Series(dg["per_cluster"]); pt.index = [f"Cluster {i}" for i in pt.index]
    st.dataframe(pt.rename(columns={c: CLUSTER_FEATURES[c][0] for c in CLUSTER_FEATURES}).drop(columns=["description"]).rename(columns={"stations": "Stations", "total_trips": "Total trips", "avg_silhouette": "Avg silhouette"}).round(2), width="stretch")
    for i_, r_ in prof.iterrows(): st.markdown(f"- **Cluster {i_}** ({r_.stations} stations): {r_.description}")
    st.markdown("**Drill into one station**")
    pick = st.selectbox("Station in the clustering set", ["(choose)"] + sorted(cd.station), index=0 if not FOCUS or FOCUS not in set(cd.station) else sorted(cd.station).index(FOCUS) + 1)
    if pick != "(choose)":
        r = cd[cd.station == pick].iloc[0]
        cmp_ = pd.DataFrame({"Feature": [CLUSTER_FEATURES[c][0] for c in CLUSTER_FEATURES], "This station": [r[c] for c in CLUSTER_FEATURES],
                             f"Cluster {int(r.cluster)} mean": [prof.loc[r.cluster, c] for c in CLUSTER_FEATURES]}).round(3)
        st.write(f"**{pick}** belongs to **Cluster {int(r.cluster)}**."); st.dataframe(cmp_, hide_index=True, width="stretch")

# ================================================================== ANOMALIES
@st.cache_data(show_spinner=False)
def anomaly_frame(riders, bikes, window, kk, adj):
    d = dh[dh.member_casual.isin(riders) & dh.rideable_type.isin(bikes)]
    daily = d.groupby("start_date").trips.sum()
    daily = daily.reindex(pd.date_range(DMIN, DMAX, freq="D"), fill_value=0)
    a = detect_anomalies(daily, window, kk, adj); a["holiday"] = holiday_names(a.index); return a

with tab_ano:
    ac = st.columns(4)
    window = ac[0].select_slider("Baseline window (days)", [14, 21, 28, 42, 56], value=28)
    kk = ac[1].slider("Threshold (SD)", 1.5, 3.5, 2.0, step=0.25)
    adj = ac[2].checkbox("Adjust for weekday pattern", value=True, help="Divides each day by its weekday factor before comparing with the rolling baseline, so ordinary weekday/weekend swings are not flagged.")
    A = anomaly_frame(RS, BS, window, kk, adj); Av = A[(A.index >= S) & (A.index <= E)]
    nf = int((Av.flag != "").sum())
    ac[3].metric("Flagged days in range", f"{nf}", border=True)
    ac[3].caption(f"▲ {int((Av.flag == 'High').sum())} high · ▼ {int((Av.flag == 'Low').sum())} low")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=Av.index, y=Av.upper, line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=Av.index, y=Av.lower.clip(lower=0), fill="tonexty", fillcolor="rgba(95,107,122,0.16)", line=dict(width=0), name=f"Expected range (±{kk:g} SD)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=Av.index, y=Av.baseline, line=dict(color=GREY, width=1.2, dash="dot"), name=f"{window}-day baseline", hovertemplate="%{x|%d %b %Y}<br>baseline %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=Av.index, y=Av.trips, line=dict(color=INK, width=1.6), name="Daily trips", customdata=np.c_[Av.weekday, Av.holiday],
                             hovertemplate="%{x|%d %b %Y} (%{customdata[0]}) %{customdata[1]}<br>%{y:,.0f} trips<extra></extra>"))
    for lab, sym, colr in (("High", "triangle-up", "#D55E00"), ("Low", "triangle-down", "#56B4E9")):
        x = Av[Av.flag == lab]
        fig.add_trace(go.Scatter(x=x.index, y=x.trips, mode="markers", name=f"{lab} anomaly", marker=dict(symbol=sym, size=11, color=colr, line=dict(width=1.5, color="white")),
                                 customdata=np.c_[x.z, x.pct_vs_baseline, x.holiday], hovertemplate="%{x|%d %b %Y}<br>%{y:,.0f} trips · z = %{customdata[0]:.1f} · %{customdata[1]:+.0%} vs baseline %{customdata[2]}<extra>" + lab + "</extra>"))
    fig.update_layout(title="Daily trips with rolling baseline - click a marker to drill in", hovermode="closest"); fig.update_yaxes(title="Trips per day")
    ev = st.plotly_chart(style_fig(fig, 400), width="stretch", key="anomchart", on_select="rerun", selection_mode="points")
    v = new_click(ev, "anomchart", lambda p: p.get("x"))
    if v:
        try: st.session_state["anom_day"] = str(pd.Timestamp(v).date())
        except Exception: pass
        st.rerun()
    st.caption("Flags are **screening signals**, not proof of a cause: no weather, event or capacity data is in the dataset. "
               "Baseline for a day = mean and SD of the previous N days (the day itself is excluded), so the first N days have no baseline. "
               "Shapes (▲ high, ▼ low) as well as colours distinguish the flags.")
    fl = Av[Av.flag != ""].reset_index().rename(columns={"index": "date"})
    mon = Av[Av.flag != ""].assign(month=lambda x: x.index.strftime("%Y-%m")).groupby(["month", "flag"]).size().reset_index(name="days")
    a1 = st.columns([3, 2])
    if len(mon):
        fig = px.bar(mon, x="month", y="days", color="flag", title="Flagged days per month", color_discrete_map={"High": "#D55E00", "Low": "#56B4E9"}, category_orders={"flag": ["High", "Low"]})
        fig.update_traces(marker_line_color="white", marker_line_width=1); fig.update_xaxes(type="category", title=None, tickangle=-60); fig.update_yaxes(title=None, dtick=1)
        a1[0].plotly_chart(style_fig(fig, 300), width="stretch")
    with a1[1]:
        st.markdown("**Flagged days**")
        st.dataframe(fl[["date", "weekday", "trips", "baseline", "pct_vs_baseline", "z", "flag", "holiday"]].assign(date=lambda x: x.date.dt.date) if len(fl) else fl,
                     hide_index=True, height=250, width="stretch", column_config={"pct_vs_baseline": st.column_config.NumberColumn("vs baseline", format="percent"),
                     "trips": st.column_config.NumberColumn(format="%d"), "baseline": st.column_config.NumberColumn(format="%d"), "z": st.column_config.NumberColumn(format="%.1f")})
        if len(fl): st.download_button("Download flagged days (CSV)", fl.to_csv(index=False).encode(), "flagged_days.csv", "text/csv")
    st.subheader("Drill-in: what was different on that day?")
    opts = list(fl.date.dt.strftime("%Y-%m-%d")) if len(fl) else []
    if "anom_day" in st.session_state and st.session_state["anom_day"] not in opts and S <= pd.Timestamp(st.session_state["anom_day"]) <= E:
        opts = sorted(opts + [st.session_state["anom_day"]])
    if opts:
        if st.session_state.get("anom_day") not in opts: st.session_state["anom_day"] = opts[0]
        day = pd.Timestamp(st.selectbox("Day", opts, key="anom_day"))
        base_days = [day - pd.Timedelta(weeks=w) for w in (1, 2, 3, 4)]
        fdh = dh[dh.member_casual.isin(RS) & dh.rideable_type.isin(BS)]
        cur_h = fdh[fdh.start_date == day].groupby("hour", observed=True).trips.sum().reindex(range(24), fill_value=0)
        ref_h = fdh[fdh.start_date.isin(base_days)].groupby("hour", observed=True).trips.sum().reindex(range(24), fill_value=0) / 4
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(24)), y=ref_h, name="Avg of same weekday, previous 4 weeks", line=dict(color=GREY, width=1.6, dash="dash")))
        fig.add_trace(go.Scatter(x=list(range(24)), y=cur_h, name=f"{day:%a %d %b %Y}", line=dict(color=INK, width=2.4)))
        fig.update_layout(title="Hourly profile vs reference", hovermode="x unified"); fig.update_xaxes(title="Hour of day", dtick=2); fig.update_yaxes(title="Trips")
        dcol = st.columns([3, 2]); dcol[0].plotly_chart(style_fig(fig, 320), width="stretch")
        r = A.loc[day]
        with dcol[1]:
            st.metric("Trips that day", fmt_int(r.trips), f"{r.pct_vs_baseline:+.0%} vs rolling baseline" if pd.notna(r.pct_vs_baseline) else None, delta_color="off", border=True)
            st.markdown(f"**{r.weekday}** · z-score {r.z:.1f} · " + (f"US federal holiday: **{r.holiday}**" if r.holiday else "not a US federal holiday") if pd.notna(r.z) else f"**{r.weekday}**")
            rr = fdh[fdh.start_date == day].groupby("member_casual", observed=True).trips.sum(); rrb = fdh[fdh.start_date.isin(base_days)].groupby("member_casual", observed=True).trips.sum() / 4
            mix = pd.DataFrame({"That day": rr, "Avg same weekday (prev 4 wks)": rrb}).fillna(0); mix.index = [RID_LABEL[i] for i in mix.index.astype(str)]
            st.dataframe(mix.round(0).astype(int), width="stretch")
        st.caption("Reading it: a spike with a flat evening profile versus a missing commute peak suggests different mechanisms (leisure vs commuting), but the data cannot say why; treat it as a prompt to check weather and event calendars.")
    else:
        st.info("No flagged days in the selected range with the current settings.")

# ================================================================== DECISIONS & NOTES
with tab_dec:
    st.subheader("Decision this dashboard supports")
    st.markdown("**Decision:** where and when should the operator add, move or service bikes and docks, and which rider segments need targeted attention? "
                "**Stakeholders:** Divvy operations and rebalancing planners, and city transport planners.")
    st.subheader("Evidence-based actions for the current filters")
    acts = []
    sm2 = SM[SM.starts + SM.ends >= 500].dropna(subset=["net_ratio"])
    if len(sm2):
        dr_ = sm2.nlargest(3, "net_ratio"); fl_ = sm2.nsmallest(3, "net_ratio")
        acts.append(f"**Rebalancing:** stations that drain fastest (most departures over arrivals): {', '.join(f'{s} ({r:+.1%})' for s, r in zip(dr_.station, dr_.net_ratio))}. "
                    f"Stations that fill: {', '.join(f'{s} ({r:+.1%})' for s, r in zip(fl_.station, fl_.net_ratio))}. Prioritise these for truck or incentive-based rebalancing; net flow is a ratio of (starts - ends) to (starts + ends).")
    hh = f.groupby(["member_casual", "hour"], observed=True).trips.sum().unstack(0)
    if len(RS) == 2 and not hh.empty:
        acts.append(f"**Peak staffing:** members peak at {int(hh['member'].idxmax())}:00, casual riders at {int(hh['casual'].idxmax())}:00 in this selection. Align rebalancing completion before the member peak and weekend-afternoon capacity at casual-heavy stations.")
    mth = f.groupby(f.start_date.dt.strftime("%Y-%m")).trips.sum()
    if len(mth) > 2:
        acts.append(f"**Maintenance windows:** lowest-demand months in this selection are {', '.join(mth.nsmallest(2).index)}; schedule fleet servicing and dock repairs there.")
    if len(RS) == 2 and not SM.empty:
        cas = SM[SM.starts >= 1000].nsmallest(3, "member_share")
        acts.append(f"**Casual-heavy stations** (lowest member share, ≥ 1,000 starts): {', '.join(f'{s} ({m:.0%} member)' for s, m in zip(cas.station, cas.member_share))}. Candidates for membership-conversion offers and longer-ride pricing tests.")
    for a_ in acts: st.markdown("- " + a_)
    st.caption("These are descriptive recommendations generated from the filtered data, to be checked against operational constraints and cost; they are not causal conclusions.")
    st.subheader("How to read this dashboard")
    st.markdown("""
- **Filters** (sidebar) apply to KPIs, Overview, Stations & map, Flows and Anomalies; Segments are fixed to all 24 months. Flows snap the date range to whole months.
- **Cross-filtering:** click a month bar → date range; click a map point, station bar, PCA/cluster point → focus station; click an anomaly marker → day drill-in.
- **KPI deltas** compare with the immediately preceding window of equal length and are shown in neutral grey (no good/bad colour coding).
- **Colour:** blue = member, orange = casual (Okabe-Ito colour-blind-safe palette); every chart also carries labels, tooltips or a table view.
""")
    st.subheader("Limitations")
    st.markdown("""
- No weather, events, capacity or dock data: patterns are described, causes are not inferred.
- About 20% of trips have no start station (electric bikes and scooters left outside docks); station views cover only trips with a station.
- Sep 2024 (and 444 trips in Aug 2024) include 144,337 `electric_scooter` trips, a vehicle type absent from other months; this inflates Sep 2024 totals.
- Station names were unified by identifier; the network changed over 2024-2025, so some stations are only active part of the period.
- OD data keeps station pairs with ≥ 30 trips over the two years and only trips with both stations recorded; station views use weekly resolution, so date ranges snap to whole weeks (OD: whole months).
- Timestamps are assumed to be Chicago local time. Anomaly flags are screening signals, and the station clusters are weak (see the warning on the Segments tab); both are exploratory.
""")
    st.subheader("Data, ethics and AI disclosure")
    st.markdown("""
Source: Divvy trip data (Lyft Bikes and Scooters, LLC) under Divvy's data licence. Only aggregated summaries are used; there are no rider identifiers, and the dashboard never shows individual trips.
Parts of this code were generated with AI assistance (Claude, Anthropic) and reviewed by the team; see the README for the disclosure statement.
""")
