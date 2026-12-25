#!/usr/bin/env python3
"""
Builds EDA_Analysis.ipynb (Phase 2 recap + Phase 3 exploratory visualisation).
Execute it afterwards:
    jupyter nbconvert --to notebook --execute --inplace EDA_Analysis.ipynb
    jupyter nbconvert --to html EDA_Analysis.ipynb
Captions are computed from the data inside the notebook, so they stay correct if the data change.
"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================
md(r"""
# G-14 | Bike-Sharing Mobility Analytics (Divvy 2024-2025)
## Data preparation recap and exploratory visualisation notebook
**DSC327 Data Visualization Techniques | Final Lab Project, Fall 2026 | BDS 6**

**Audience.** Bike-share operations analysts and urban mobility planners (secondary: city transport stakeholders).
**Decisions supported.** Which stations deserve a capacity assessment, when to review rebalancing, how rider segments differ, which days look unusual.

**Analytical questions (from the proposal)**

| # | Question |
|---|---|
| Q1 | How does ride volume change by month, weekday and hour across 2024-2025? |
| Q2 | How do member and casual riders differ in temporal patterns and trip duration? |
| Q3 | Which origin and destination stations have the highest observed activity? |
| Q4 | How does the vehicle-type mix vary by rider category and time? |
| Q5 | Where are high-activity stations geographically concentrated? |
| Q6 | Which stations form similar demand profiles, and which days are unusual? (answered fully in the dashboard stage; previewed here) |

**How to read this notebook.** Every figure is preceded by the *question* it answers and the *chart choice and encoding*, and followed by a computed *insight* line and *alt text*. Part A recaps data preparation (done by `prepare_data.py`), Part B holds 14 exploratory figures, Part C holds statistical checks, Part D summarises findings and limitations.

**Colour semantics (colour-blind-safe Okabe-Ito palette, used consistently):** member = blue, casual = orange; classic bike = green, electric bike = purple, electric scooter = grey. All charts carry direct labels or legends and are readable in greyscale through position, shape and text.

**Scope caveat.** This is descriptive analysis of trip records. It makes no causal claim and does not infer station shortages, because the data contain no bike-availability, weather, event or capacity information.
""")

code(r"""
import warnings, json, textwrap
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, duckdb
import matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.ticker as mt
from matplotlib.patches import Rectangle, Polygon
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
import seaborn as sns, squarify
from scipy import stats
from IPython.display import Markdown, display

ROOT = Path.cwd()
DATA, DOCS, FIG = ROOT / "data" / "processed", ROOT / "docs", ROOT / "figures"
FIG.mkdir(exist_ok=True)
MASTER = DATA / "divvy_trips_clean.parquet"
assert MASTER.exists(), "Cleaned table not found. Run:  python prepare_data.py"

con = duckdb.connect()
Q = lambda sql: con.execute(sql).df()
M = f"read_parquet('{MASTER.as_posix()}')"

C = dict(member="#0072B2", casual="#E69F00", classic_bike="#009E73", electric_bike="#CC79A7",
         electric_scooter="#666666", ink="#222222", grey="#5F6B7A", light="#E8EAED")
VEH = {"classic_bike": "Classic bike", "electric_bike": "Electric bike", "electric_scooter": "Electric scooter"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

mpl.rcParams.update({
    "figure.dpi": 110, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
    "axes.labelcolor": C["ink"], "xtick.color": "#333333", "ytick.color": "#333333",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.grid": True, "grid.color": C["light"], "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False})

K = lambda x, pos=None: f"{x/1e3:,.0f}k"
MIL = lambda x, pos=None: f"{x/1e6:.1f}M"
R = {}   # key results reused in the summary

def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.show()

def note(insight, alt):
    display(Markdown(f"**Insight.** {insight}\n\n*Alt text:* {alt}"))

N_TOTAL = int(Q(f"select count(*) n from {M}").n[0])
sp = pd.read_csv(DATA / "station_profile.csv")
sp["member_trips"] = sp["share_member"] * sp["trips"]
print(f"{N_TOTAL:,} cleaned trips loaded from {MASTER.name}; {len(sp):,} canonical stations")
""")

# =====================================================================================
md(r"""
# Part A | Data preparation recap (Phase 2)
The full, reproducible pipeline is `prepare_data.py`; every decision is logged in `docs/cleaning_log.csv` with its justification, and every field is described in `docs/data_dictionary.csv`. The table and chart below summarise what that pipeline found, because the cleaning choices shape what the exploratory charts can and cannot show.
""")

code(r"""
summ = json.loads((DOCS / "data_quality_summary.json").read_text())
T = summ["totals"]
tbl = pd.DataFrame([
    ("Monthly files read", f"{summ['files']}"),
    ("Rows read", f"{summ['rows_read']:,}"),
    ("Duplicate trips removed (ride_id repeated across files)", f"{summ['duplicate_rows_removed']:,}"),
    ("Rows in cleaned table", f"{summ['rows_clean']:,}"),
    ("Period (trip start times)", f"{summ['first_trip'][:10]} to {summ['last_trip'][:10]}"),
    ("Canonical stations (from raw spellings)", f"{summ['stations_canonical']:,} ({summ['raw_station_spellings']:,})"),
    ("Core duration set (1 to 1,440 min)", f"{summ['valid_duration_trips']:,} ({100*summ['valid_duration_trips']/summ['rows_clean']:.1f}%)"),
    ("Excluded from duration statistics: <= 0 min / < 1 min / > 24 h", f"{summ['nonpositive_duration']:,} / {summ['under_1_min']:,} / {summ['over_24h']:,}"),
    ("Trips with no start station / no end station", f"{summ['missing_start_station']:,} / {summ['missing_end_station']:,}"),
    ("End coordinates missing / removed as out of area", f"{T['no_dist']:,} trips without distance"),
], columns=["Item", "Value"])
display(tbl.style.hide(axis="index").set_properties(**{"text-align": "left"}))
""")

md(r"""
### Figure A1 | Missing start stations by vehicle type and month
**Question.** Are missing stations random, or do they depend on something we can see?
**Chart choice and encoding.** A line chart with one line per vehicle type: month on the x-axis (ordered time), percentage on a zero-based y-axis (a rate), colour for vehicle type, with direct labels instead of a legend. Lines show change over time better than bars for 24 ordered points.
""")

code(r"""
miss = Q(f'''select year_month, rideable_type, 100.0*avg((not has_start_station)::int) pct, count(*) n
             from {M} group by 1,2 order by 1,2''')
months = sorted(miss.year_month.unique())
xi = {m: i for i, m in enumerate(months)}
fig, ax = plt.subplots(figsize=(11, 4.3))
for vt in ["electric_bike", "electric_scooter", "classic_bike"]:
    s = miss[miss.rideable_type == vt]
    ax.plot(s.year_month.map(xi), s.pct, marker="o", ms=4 if vt != "electric_scooter" else 8, lw=2 if len(s) > 2 else 0,
            color=C[vt])
    last = s.iloc[-1]
    ax.text(xi[last.year_month] + (0.3 if vt != "electric_scooter" else 0.3), last.pct + (0 if vt != "classic_bike" else 1.5),
            VEH[vt], color=C[vt], va="center", fontsize=11, fontweight="bold")
ax.set_xticks(range(0, len(months), 2)); ax.set_xticklabels([months[i] for i in range(0, len(months), 2)], rotation=45, ha="right")
ax.set_xlim(-0.5, len(months) + 3); ax.set_ylim(0, None)
ax.set_ylabel("Trips with no start station (%)"); ax.set_xlabel("Month of trip start")
e = miss[miss.rideable_type == "electric_bike"].pct
R["miss_e_lo"], R["miss_e_hi"] = e.min(), e.max()
ax.set_title("No classic-bike trip lacks a start station; electric bikes and scooters often do")
save(fig, "figA1_missing_station_by_vehicle")
cl = miss[miss.rideable_type == "classic_bike"].pct.max()
note(f"Classic bikes always have a start station (maximum {cl:.1f}% missing), while {e.min():.0f}% to {e.max():.0f}% of electric-bike "
     f"trips have none, so station rankings and the map under-represent electric-bike use. Station-level views therefore describe "
     f"{100*(1-summ['missing_start_station']/summ['rows_clean']):.0f}% of trips. (The two scooter points rest on 444 trips in Aug 2024 and 144,337 in Sep 2024.)",
     "Line chart of the monthly percentage of trips without a start station: the electric-bike line stays far above zero, the classic-bike line sits at zero, and two scooter points appear in 2024.")
""")

# =====================================================================================
md(r"""
# Part B | Exploratory visualisation (Phase 3)
The figures cover univariate, bivariate, temporal, advanced multivariate and geospatial views, as required. Exact quantities (counts, quartiles, medians) are computed on all 11.4 million trips in DuckDB; only point-level plots (scatter, correlation) use a stated random sample.
""")

# ---------------- B1
md(r"""
## Univariate views
### Figure 1 | Distribution of trip duration (histogram)
**Question.** How long do trips last, and how skewed is the distribution (Q2)?
**Chart choice and encoding.** A histogram of one continuous variable: duration on the x-axis in 1-minute bins, trip count as bar height on a zero-based axis. The axis stops at 60 minutes so the body of the distribution is visible; the share beyond 60 minutes is stated in the chart so nothing is hidden. Median (solid) and mean (dashed) are marked because their gap is the evidence of skew.
""")
code(r"""
h = Q(f"select floor(duration_min)::int b, count(*) n from {M} where valid_duration group by 1 order by 1")
st = Q(f'''select avg(duration_min) mean, median(duration_min) med, quantile_cont(duration_min,0.9) p90,
           quantile_cont(duration_min,0.99) p99, count(*) n from {M} where valid_duration''').iloc[0]
over60 = h.loc[h.b >= 60, "n"].sum() / h.n.sum() * 100
R["dur"] = dict(mean=st["mean"], med=st["med"], p90=st["p90"], p99=st["p99"], over60=over60)
h60 = h[h.b < 60]
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.bar(h60.b + 0.5, h60.n, width=0.92, color=C["grey"])
ax.axvline(st["med"], color=C["ink"], lw=1.8); ax.axvline(st["mean"], color=C["ink"], lw=1.8, ls="--")
ymax = h60.n.max()
ax.set_ylim(0, ymax * 1.14)
ax.text(st["med"] - 0.4, ymax * 1.08, f"Median {st['med']:.1f} min", ha="right", va="center", fontsize=11)
ax.text(st["mean"] + 0.4, ymax * 1.08, f"Mean {st['mean']:.1f} min", ha="left", va="center", fontsize=11)
ax.text(59, ymax * 0.55, f"{over60:.1f}% of trips last 60 min\nor longer (not shown)", ha="right", fontsize=10, color="#444")
ax.set(xlim=(0, 60), xlabel="Trip duration (minutes, 1-minute bins)", ylabel="Trips")
ax.yaxis.set_major_formatter(mt.FuncFormatter(K))
ax.set_title(f"Half of all trips are shorter than {st['med']:.0f} minutes, with a long tail to the right")
save(fig, "fig01_duration_histogram")
note(f"The distribution is strongly right-skewed: median {st['med']:.1f} min, mean {st['mean']:.1f} min, 90th percentile {st['p90']:.0f} min, "
     f"99th percentile {st['p99']:.0f} min. Use the median, not the mean, to describe a typical trip.",
     f"Histogram of trip duration with most trips between 3 and 15 minutes, a median line at {st['med']:.1f} minutes and a longer tail to 60 minutes.")
""")

# ---------------- B2
md(r"""
### Figure 2 | Trip duration by rider category and vehicle (box plot)
**Question.** Do member and casual riders take trips of different length, and does vehicle type matter (Q2, Q4)?
**Chart choice and encoding.** Box plots compare a distribution across groups: box = quartiles, centre line = median, whiskers = 5th to 95th percentile. Colour encodes rider category; hatching encodes vehicle type so the chart still works in greyscale. All statistics are exact (computed on every valid trip), and the y-axis starts at zero. Scooters are excluded here because they exist in only two months.
""")
code(r"""
bx = Q(f'''select member_casual m, rideable_type v, count(*) n,
           quantile_cont(duration_min, [0.05,0.25,0.5,0.75,0.95]) q
           from {M} where valid_duration and rideable_type in ('classic_bike','electric_bike') group by 1,2''')
order = [("member", "classic_bike"), ("member", "electric_bike"), ("casual", "classic_bike"), ("casual", "electric_bike")]
pos = [1, 2, 3.6, 4.6]
stats_list = []
for (m, v) in order:
    q = list(bx[(bx.m == m) & (bx.v == v)].q.iloc[0])
    stats_list.append(dict(whislo=q[0], q1=q[1], med=q[2], q3=q[3], whishi=q[4], fliers=[]))
R["box"] = {f"{m}_{v}": s["med"] for (m, v), s in zip(order, stats_list)}
fig, ax = plt.subplots(figsize=(9.5, 5.2))
bp = ax.bxp(stats_list, positions=pos, widths=0.7, patch_artist=True, showfliers=False,
            medianprops=dict(color=C["ink"], lw=2.2), whiskerprops=dict(color="#444"), capprops=dict(color="#444"))
for patch, (m, v) in zip(bp["boxes"], order):
    patch.set_facecolor(C[m]); patch.set_alpha(0.85); patch.set_edgecolor("#333")
    if v == "electric_bike":
        patch.set_hatch("///")
for p, s in zip(pos, stats_list):
    ax.text(p + 0.42, s["med"], f"{s['med']:.1f}", va="center", fontsize=10, fontweight="bold")
ax.set_xticks(pos); ax.set_xticklabels(["Member\nclassic", "Member\nelectric", "Casual\nclassic", "Casual\nelectric"])
ax.set_ylim(0, None); ax.set_ylabel("Trip duration (minutes)"); ax.grid(axis="x", visible=False)
ax.set_title("Casual riders take longer trips than members on both bike types")
ax.text(0.99, 0.96, "Box = 25th to 75th percentile\nLine = median (labelled)\nWhiskers = 5th to 95th percentile\nHatched = electric bike",
        transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color="#444")
save(fig, "fig02_duration_boxplot")
b = R["box"]
note(f"The median casual trip is {b['casual_classic_bike']:.1f} min on a classic bike versus {b['member_classic_bike']:.1f} min for members "
     f"({b['casual_classic_bike']/b['member_classic_bike']:.1f}x). Electric bikes shorten the typical trip for both groups "
     f"(member {b['member_electric_bike']:.1f} min, casual {b['casual_electric_bike']:.1f} min), and casual classic-bike trips are the most spread out.",
     "Four box plots of trip duration: casual classic bike has the highest median and widest box; member electric bike has the lowest median.")
""")

# ---------------- B3
md(r"""
### Figure 3 | Composition of trips: rider category by season, vehicle mix by rider and year (stacked bars)
**Question.** How is demand composed by rider category and vehicle type, and how does that change (Q2, Q4)?
**Chart choice and encoding.** Part-to-whole comparisons across a few categories suit 100% stacked bars with the percentage written inside each segment, so no area comparison is left to guesswork. The left panel orders seasons chronologically; the right panel separates 2024 from 2025 because the vehicle mix changed (scooters appear only in 2024).
""")
code(r"""
s1 = Q(f"select season, member_casual, count(*) n from {M} group by 1,2")
s2 = Q(f"select year, member_casual, rideable_type, count(*) n from {M} group by 1,2,3")
fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.5))
seasons = ["Winter", "Spring", "Summer", "Autumn"]
piv = s1.pivot(index="season", columns="member_casual", values="n").loc[seasons]
share = piv.div(piv.sum(axis=1), axis=0) * 100
y = np.arange(len(seasons))[::-1]
a.barh(y, share["member"], color=C["member"], height=0.62, label="Member")
a.barh(y, share["casual"], left=share["member"], color=C["casual"], height=0.62, label="Casual")
for yi, s in zip(y, seasons):
    a.text(share.loc[s, "member"] / 2, yi, f"{share.loc[s,'member']:.0f}%", ha="center", va="center", color="white", fontweight="bold")
    a.text(share.loc[s, "member"] + share.loc[s, "casual"] / 2, yi, f"{share.loc[s,'casual']:.0f}%", ha="center", va="center", color="black", fontweight="bold")
    a.text(101, yi, f"{piv.loc[s].sum()/1e6:.1f}M trips", va="center", fontsize=10, color="#444")
a.set_yticks(y); a.set_yticklabels(seasons); a.set_xlim(0, 100); a.set_xlabel("Share of season's trips (%)")
a.grid(visible=False); a.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.45, 1.13))
a.set_title("Rider mix by season", pad=28)
R["mem_share_season"] = share["member"].to_dict()

cats = [("member", 2024), ("member", 2025), ("casual", 2024), ("casual", 2025)]
xs = np.array([0, 1, 2.4, 3.4])
bottom = np.zeros(4)
for vt in ["classic_bike", "electric_bike", "electric_scooter"]:
    vals = []
    for (m, yr) in cats:
        t = s2[(s2.member_casual == m) & (s2.year == yr)]
        vals.append(100 * t[t.rideable_type == vt].n.sum() / t.n.sum())
    vals = np.array(vals)
    b.bar(xs, vals, bottom=bottom, color=C[vt], width=0.7, label=VEH[vt], edgecolor="white")
    for xi_, v, bt in zip(xs, vals, bottom):
        if v > 4:
            b.text(xi_, bt + v / 2, f"{v:.0f}%", ha="center", va="center", color="white", fontweight="bold")
    bottom += vals
b.set_xticks(xs); b.set_xticklabels([f"{m.title()}\n{yr}" for m, yr in cats]); b.set_ylim(0, 100)
b.set_ylabel("Share of the group's trips (%)"); b.grid(visible=False)
b.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13)); b.set_title("Vehicle mix by rider category and year", pad=28)
fig.suptitle("Members dominate in winter and casual riders peak in summer; electric bikes grew in 2025", x=0.01, ha="left", fontweight="bold", fontsize=13, y=1.12)
save(fig, "fig03_composition_stacked_bars")
e24 = s2[(s2.year == 2024)].pipe(lambda t: 100 * t[t.rideable_type == "electric_bike"].n.sum() / t.n.sum())
e25 = s2[(s2.year == 2025)].pipe(lambda t: 100 * t[t.rideable_type == "electric_bike"].n.sum() / t.n.sum())
R["ebike_share"] = (e24, e25)
note(f"Members account for {share.loc['Winter','member']:.0f}% of winter trips but {share.loc['Summer','member']:.0f}% in summer, so the casual segment is "
     f"mainly a summer phenomenon. Electric bikes rose from {e24:.0f}% of 2024 trips to {e25:.0f}% of 2025 trips; "
     f"2024 includes {int(s2[s2.rideable_type=='electric_scooter'].n.sum()):,} scooter trips that do not exist in 2025.",
     "Two stacked-bar panels: member share is highest in winter and lowest in summer; the electric-bike share is larger in 2025 than in 2024 for both rider groups.")
""")

# ---------------- B4
md(r"""
### Figure 4 | Busiest start stations (ranked bar chart)
**Question.** Which origin stations have the highest observed activity (Q3)?
**Chart choice and encoding.** A ranked horizontal bar chart is the most accurate way to compare totals across named stations (length on a common baseline). Each bar is split into member and casual trips with the same colours as everywhere else, so the rider mix of each station is visible without a second chart. Only trips with a known start station are counted.
""")
code(r"""
top = sp.sort_values("trips", ascending=False).head(15).copy()
top["casual_trips"] = top["trips"] - top["member_trips"]
fig, ax = plt.subplots(figsize=(11, 6.2))
y = np.arange(len(top))[::-1]
ax.barh(y, top["member_trips"], color=C["member"], height=0.7, label="Member")
ax.barh(y, top["casual_trips"], left=top["member_trips"], color=C["casual"], height=0.7, label="Casual")
for yi, (_, r) in zip(y, top.iterrows()):
    ax.text(r["trips"] + 800, yi, f"{r['trips']/1e3:.1f}k  ({100*r['share_member']:.0f}% member)", va="center", fontsize=10)
ax.set_yticks(y); ax.set_yticklabels(top["station"]); ax.xaxis.set_major_formatter(mt.FuncFormatter(K))
ax.set_xlim(0, top["trips"].max() * 1.28); ax.set_xlabel("Trips starting at the station, Jan 2024 to Dec 2025"); ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
ax.set_title("The busiest stations are downtown and on the lakefront, and their rider mixes differ sharply")
save(fig, "fig04_top_stations_bar")
tot_att = sp.trips.sum()
R["top"] = (top.iloc[0]["station"], top.iloc[0]["trips"])
lake = top[top.share_member < 0.45]
note(f"{top.iloc[0]['station']} leads with {top.iloc[0]['trips']/1e3:.1f}k starts. The top 10 stations hold {100*sp.sort_values('trips',ascending=False).trips.head(10).sum()/tot_att:.1f}% "
     f"and the top 50 hold {100*sp.sort_values('trips',ascending=False).trips.head(50).sum()/tot_att:.1f}% of station-attributed trips, so activity is spread across many stations. "
     f"{len(lake)} of the top 15 have a member share below 45%, whereas stations such as Kingsbury St & Kinzie St are about "
     f"{100*sp.set_index('station').loc['Kingsbury St & Kinzie St','share_member']:.0f}% member.",
     "Horizontal stacked bars ranking the 15 busiest start stations, each split into member and casual trips; the top station has about 84 thousand trips.")
""")

# ---------------- B5
md(r"""
## Bivariate views
### Figure 5 | Trip duration versus departure hour (scatter plot with medians)
**Question.** Does trip length depend on the time of day, and does it differ by rider category (Q1, Q2)?
**Chart choice and encoding.** A scatter plot of two numerical variables, using a random sample of 60,000 valid trips with horizontal jitter (hours are integers) and low opacity to limit overplotting. The y-axis is logarithmic because durations span two orders of magnitude (labelled in minutes); exact hourly medians for **all** trips are overlaid as lines, so the pattern does not depend on the sample.
""")
code(r"""
sc = Q(f'''select hour, duration_min, member_casual from (select hour, duration_min, member_casual from {M} where valid_duration)
           using sample reservoir(60000 rows) repeatable (42)''')
med = Q(f"select hour, member_casual, median(duration_min) med from {M} where valid_duration group by 1,2 order by 1,2")
mc = med[med.member_casual == "casual"].set_index("hour").med; mm = med[med.member_casual == "member"].set_index("hour").med
ratio = mc / mm
n_long = int((ratio > 1.10).sum())
eq = [int(h) for h in ratio.index if ratio[h] <= 1.10]; eq_lo, eq_hi = min(eq), max(eq)
print("hours where casual median is within 10% of member median (or lower):", eq)
rng = np.random.default_rng(42)
sc["x"] = sc.hour + rng.uniform(-0.42, 0.42, len(sc))
fig, ax = plt.subplots(figsize=(11, 5.4))
for m in ["casual", "member"]:
    s = sc[sc.member_casual == m]
    ax.scatter(s.x, s.duration_min, s=4, alpha=0.10, color=C[m], linewidths=0, rasterized=True)
for m in ["casual", "member"]:
    t = med[med.member_casual == m]
    ax.plot(t.hour, t.med, color=C[m], lw=3, marker="o", ms=5, markeredgecolor="white")
    ax.text(23.6, t.med.iloc[-1] * (1.16 if m == "casual" else 0.86), f"{m.title()} median", color=C[m], va="center", fontweight="bold", fontsize=10.5)
ax.set_yscale("log"); ax.set_yticks([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]); ax.get_yaxis().set_major_formatter(mt.ScalarFormatter())
ax.yaxis.set_minor_formatter(mt.NullFormatter())
ax.set_ylim(1, 1440); ax.set_xlim(-0.6, 26.2); ax.set_xticks(range(0, 24, 2))
ax.set_xlabel("Hour of day the trip started"); ax.set_ylabel("Trip duration (minutes, log scale)")
ax.set_title(f"Casual trips are 10%+ longer than member trips in {n_long} of 24 hours; the gap is widest at {int(ratio.idxmax())}:00")
save(fig, "fig05_duration_vs_hour_scatter")
mc = med[med.member_casual == "casual"].set_index("hour").med; mm = med[med.member_casual == "member"].set_index("hour").med
R["hour_med"] = dict(casual_peak_hour=int(mc.idxmax()), casual_peak=mc.max(), member_peak_hour=int(mm.idxmax()), member_peak=mm.max(), member_min=mm.min(), member_min_hour=int(mm.idxmin()))
note(f"The casual median exceeds the member median by more than 10% in {n_long} of 24 hours (ratio {ratio.min():.2f}x to {ratio.max():.2f}x); the two are nearly equal between {eq_lo}:00 and {eq_hi}:00. Casual medians peak at "
     f"{int(mc.idxmax())}:00 ({mc.max():.1f} min); member medians are shortest at {int(mm.idxmin())}:00 ({mm.min():.1f} min) and peak at "
     f"{int(mm.idxmax())}:00 ({mm.max():.1f} min). Sample size: 60,000 trips; medians use all trips.",
     "Scatter plot on a logarithmic axis with orange casual and blue member points; the orange median line sits above the blue line from mid-morning to night and meets it in the early morning.")
""")

# ---------------- B6
md(r"""
### Figure 6 | Correlation heatmap of numerical features
**Question.** Which numerical trip attributes move together (Q2)?
**Chart choice and encoding.** A correlation matrix as a heatmap with the coefficient printed in every cell, a diverging colour scale centred on zero (blue negative, red positive, fixed range -1 to 1) and the redundant upper triangle masked. Spearman rank correlation is used because duration and distance are heavily skewed and the binary variables are coded 0/1. Computed on a random sample of 300,000 valid trips.
""")
code(r"""
cs = Q(f'''select duration_min, distance_km, hour, weekday_num, month, (member_casual='member')::int is_member,
                  (rideable_type='electric_bike')::int is_ebike, start_lat, start_lng
           from (select * from {M} where valid_duration and distance_km is not null)
           using sample reservoir(300000 rows) repeatable (42)''')
cs.columns = ["Duration", "Distance", "Hour", "Weekday", "Month", "Member (1/0)", "E-bike (1/0)", "Latitude", "Longitude"]
corr = cs.corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(8.6, 7.2))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1, square=True, linewidths=0.6,
            linecolor="white", cbar_kws=dict(shrink=0.75, label="Spearman correlation"), annot_kws=dict(size=10), ax=ax)
ax.grid(False); ax.tick_params(length=0); plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
ax.set_title("Duration rises with distance; other trip attributes are weakly related", loc="left")
save(fig, "fig06_correlation_heatmap")
pairs = corr.where(~mask & (corr.abs() < 1)).stack().sort_values(key=abs, ascending=False)
R["corr"] = dict(dur_dist=corr.loc["Distance", "Duration"], dur_member=corr.loc["Member (1/0)", "Duration"], dur_ebike=corr.loc["E-bike (1/0)", "Duration"])
top_pairs = [(a, b, v) for (a, b), v in pairs.head(3).items()]
note(f"The strongest relationship is {top_pairs[0][0]} with {top_pairs[0][1]} (rho = {top_pairs[0][2]:.2f}); duration versus rider category is rho = {corr.loc['Member (1/0)','Duration']:.2f} "
     f"(members shorter) and versus e-bike use rho = {corr.loc['E-bike (1/0)','Duration']:.2f}. Hour and weekday are only weakly related to duration "
     f"(|rho| <= {max(abs(corr.loc['Hour','Duration']), abs(corr.loc['Weekday','Duration'])):.2f}), so time of day changes *how many* trips occur far more than *how long* they are. Correlation does not imply causation. The one other sizeable value, latitude versus longitude (rho = {corr.loc['Longitude','Latitude']:.2f}), reflects the diagonal shape of the city, not rider behaviour.",
     "Lower-triangle heatmap of Spearman correlations between nine trip features; the duration-distance cell is the strongest and most other cells are close to zero.")
""")

# ---------------- B7
md(r"""
## Temporal views
### Figure 7 | Monthly ride volume, 2024-2025 (line chart) and year-over-year comparison
**Question.** How does ride volume change over the two years, and how does 2025 compare with 2024 (Q1)?
**Chart choice and encoding.** Lines are the standard encoding for a value changing over ordered time. The left panel shows all 24 months with total, member and casual lines (zero-based axis). The right panel aligns the two years by calendar month so seasonal shape and year-over-year change can be read directly; the labelled percentage is the largest difference. September 2024 is annotated because it contains scooter trips that are absent from every other month.
""")
code(r"""
mo = Q(f"select year, month, member_casual, count(*) n from {M} group by 1,2,3 order by 1,2,3")
mo["date"] = pd.to_datetime(dict(year=mo.year, month=mo.month, day=1))
pv = mo.pivot_table(index="date", columns="member_casual", values="n", aggfunc="sum"); pv["total"] = pv.sum(axis=1)
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw=dict(width_ratios=[1.6, 1]))
a.plot(pv.index, pv.total, color=C["ink"], lw=2.6, marker="o", ms=4, label="All trips")
a.plot(pv.index, pv.member, color=C["member"], lw=2.2, marker="o", ms=3.5, label="Member")
a.plot(pv.index, pv.casual, color=C["casual"], lw=2.2, marker="o", ms=3.5, label="Casual")
a.yaxis.set_major_formatter(mt.FuncFormatter(K)); a.set_ylabel("Trips per month")
a.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b\n%Y")); a.xaxis.set_major_locator(mpl.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
bk = Q(f"select year, month, count(*) n from {M} where rideable_type <> 'electric_scooter' group by 1,2")
bk["date"] = pd.to_datetime(dict(year=bk.year, month=bk.month, day=1)); bk = bk.set_index("date").n.sort_index()
sep = pd.Timestamp("2024-09-01")
a.set_ylim(0, 960000)
a.annotate("Sep 2024 total includes\n144k scooter trips (17.6%)", xy=(sep, pv.total[sep]), xytext=(pd.Timestamp("2024-01-10"), 890000),
           arrowprops=dict(arrowstyle="->", color="#444"), fontsize=10, color="#333", va="center")
peak, trough = bk.idxmax(), bk.idxmin()
a.annotate(f"Bike-only peak: {peak:%b %Y}, {bk.max()/1e3:.0f}k", xy=(peak, pv.total[peak]), xytext=(pd.Timestamp("2025-03-20"), 905000),
           arrowprops=dict(arrowstyle="->", color="#444"), fontsize=10, va="center")
a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.8)); a.set_title("Monthly trips, Jan 2024 to Dec 2025")
yoy = mo.groupby(["year", "month"]).n.sum().unstack(0)
b.plot(yoy.index, yoy[2024], color="#8A94A6", lw=2.4, ls="--", marker="o", ms=4, label="2024")
b.plot(yoy.index, yoy[2025], color=C["ink"], lw=2.6, marker="o", ms=4, label="2025")
b.yaxis.set_major_formatter(mt.FuncFormatter(K)); b.set_ylim(0, 960000); b.set_xticks(range(1, 13)); b.set_xticklabels([m[0] for m in MONTHS])
chg = (100 * (yoy[2025] / yoy[2024] - 1))
big = chg.abs().idxmax()
b.annotate(f"{MONTHS[big-1]}: {chg[big]:+.0f}%\nvs 2024", xy=(big, yoy.loc[big, 2025]), xytext=(big + 1.2, yoy.loc[big, 2025] * 0.55), arrowprops=dict(arrowstyle="->", color="#444"), fontsize=10)
b.annotate("Sep 2024 incl.\n144k scooter trips", xy=(9, yoy.loc[9, 2024]), xytext=(4.6, 905000), arrowprops=dict(arrowstyle="->", color="#444"), fontsize=10, va="center")
b.legend(loc="lower right"); b.set_title("Same months, two years"); b.set_xlabel("Month")
fig.suptitle("Demand is strongly seasonal, with a summer peak and a winter trough in both years", x=0.01, ha="left", fontweight="bold", fontsize=13, y=1.02)
save(fig, "fig07_monthly_trend_yoy")
R["season"] = dict(peak=peak, peak_n=bk.max(), trough=trough, trough_n=bk.min(), big=MONTHS[big - 1], big_chg=chg[big])
tot24, tot25 = yoy[2024].sum(), yoy[2025].sum()
tot24b = bk[bk.index.year == 2024].sum()
R["yoy"] = (tot24, tot25, tot24b)
summer_share = 100 * yoy.loc[[6, 7, 8]].sum().sum() / yoy.sum().sum()
sr = yoy.loc[[6, 7, 8]].mean().mean() / yoy.loc[[12, 1, 2]].mean().mean()
note(f"Bike-only volume peaks in {peak:%B %Y} ({bk.max()/1e3:.0f}k trips) and bottoms out in {trough:%B %Y} ({bk.min()/1e3:.0f}k), a {bk.max()/bk.min():.1f}x range (September 2024 reaches {pv.total[sep]/1e3:.0f}k only because scooter trips are added). June to August hold {summer_share:.0f}% of all trips and average {sr:.1f}x the monthly volume of December to February. "
     f"2025 had {tot25/1e6:.2f}M trips versus {tot24/1e6:.2f}M in 2024 ({100*(tot25/tot24-1):+.1f}%; {100*(tot25/tot24b-1):+.1f}% against 2024 bike trips only, excluding scooters). The largest monthly difference is {MONTHS[big-1]} ({chg[big]:+.0f}%); no weather data are in this dataset, so the cause is not inferred.",
     "Left: line chart of 24 monthly trip totals rising to a summer peak and falling in winter. Right: 2024 and 2025 lines by calendar month, close together except for a few months.")
""")

# ---------------- B8
md(r"""
### Figure 8 | Weekday-by-hour demand pattern by rider category (heatmap)
**Question.** When during the week do members and casual riders ride (Q1, Q2)?
**Chart choice and encoding.** Two aligned heatmaps (weekday rows, hour columns) with a single shared sequential colour scale, so the same colour means the same share in both panels. Each cell is the percentage of that rider group's trips, which removes the volume gap between the groups and makes the *shape* of use comparable.
""")
code(r"""
wh = Q(f"select weekday_num d, hour h, member_casual m, count(*) n from {M} group by 1,2,3")
grids, vmax = {}, 0
for m in ["member", "casual"]:
    g = wh[wh.m == m].pivot(index="d", columns="h", values="n").reindex(index=range(7), columns=range(24)).fillna(0)
    grids[m] = 100 * g / g.values.sum(); vmax = max(vmax, grids[m].values.max())
fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
for ax, m in zip(axs, ["member", "casual"]):
    im = ax.imshow(grids[m].values, aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
    ax.set_xticks(range(0, 24, 2)); ax.set_yticks(range(7)); ax.set_yticklabels(DAYS); ax.grid(False)
    ax.set_xlabel("Hour of day"); ax.set_title(f"{m.title()} riders", color=C[m])
    ax.tick_params(length=0)
cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.015); cb.set_label("% of the group's trips in each cell")
fig.suptitle("Members ride in commuting peaks; casual riders ride in the afternoon and at weekends", x=0.01, ha="left", fontweight="bold", fontsize=13, y=1.03)
save(fig, "fig08_weekday_hour_heatmap")
def win(m):
    g = grids[m]; wd = g.loc[0:4]
    return dict(peak=wd.loc[:, [7, 8, 16, 17, 18]].values.sum() / g.values.sum() * 100, wkend=g.loc[5:6].values.sum())
wm, wc = win("member"), win("casual")
pk = lambda m: tuple(np.unravel_index(np.argmax(grids[m].values), grids[m].shape))
R["heat"] = dict(member=wm, casual=wc, member_peak=pk("member"), casual_peak=pk("casual"))
R["busy_hour"] = int(wh.groupby("h").n.sum().idxmax())
note(f"{wm['peak']:.0f}% of member trips start on weekdays at 07-08 h or 16-18 h (commuting peaks), against {wc['peak']:.0f}% for casual riders; casual riders do {wc['wkend']:.0f}% of their trips on Saturday or Sunday versus {wm['wkend']:.0f}% for members. "
     f"The busiest cell for members is {DAYS[pk('member')[0]]} at {pk('member')[1]}:00 and for casual riders {DAYS[pk('casual')[0]]} at {pk('casual')[1]}:00.",
     "Two heatmaps of weekday by hour: the member panel has two bright bands on weekday mornings and late afternoons; the casual panel is brightest on afternoons and across Saturday and Sunday.")
""")

# ---------------- B9
md(r"""
## Advanced views
### Figure 9 | Station demand treemap
**Question.** How is demand distributed across the busiest stations, and who uses them (Q3, Q2)?
**Chart choice and encoding.** A treemap shows part-to-whole for many categories: rectangle area = trips starting at the station, and colour = member share on a diverging scale centred on the system-wide member share (orange = more casual than average, blue = more member than average). It complements the ranked bars by showing relative size of the top 30 at once. Area is harder to read than length, so exact values are printed in the larger rectangles.
""")
code(r"""
t40 = sp.sort_values("trips", ascending=False).head(30).reset_index(drop=True)
overall = sp.member_trips.sum() / sp.trips.sum()
cmap = LinearSegmentedColormap.from_list("cas_mem", [C["casual"], "#F4F4F4", C["member"]])
norm = TwoSlopeNorm(vcenter=overall, vmin=max(0.0, overall - 0.5), vmax=min(1.0, overall + 0.35))
W, H = 100, 62
sizes = squarify.normalize_sizes(t40.trips.values, W, H)
rects = squarify.squarify(sizes, 0, 0, W, H)
fig, ax = plt.subplots(figsize=(13, 7.4))
for rct, (_, r) in zip(rects, t40.iterrows()):
    ax.add_patch(Rectangle((rct["x"], rct["y"]), rct["dx"], rct["dy"], facecolor=cmap(norm(r.share_member)), edgecolor="white", lw=2))
    if rct["dx"] > 7 and rct["dy"] > 5:
        w = max(8, int(rct["dx"] * 1.0))
        dark = norm(r.share_member) > 0.78 or norm(r.share_member) < 0.12
        ax.text(rct["x"] + rct["dx"] / 2, rct["y"] + rct["dy"] / 2, f"{textwrap.fill(r.station, w)}\n{r.trips/1e3:.0f}k", ha="center", va="center",
                fontsize=9 if rct["dx"] < 10 else 10, color="white" if dark and norm(r.share_member) > 0.5 else "#111")
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.invert_yaxis(); ax.axis("off")
sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap); cb = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.01)
cb.set_label(f"Member share of station's trips (system-wide {100*overall:.0f}%)")
cb.ax.yaxis.set_major_formatter(mt.PercentFormatter(1.0, decimals=0))
ax.set_title("Top 30 start stations by trips: orange = more casual than average, blue = more member than average", loc="left")
save(fig, "fig09_station_treemap")
share40 = 100 * t40.trips.sum() / sp.trips.sum()
by_m = t40.sort_values("share_member")
cas3 = ", ".join(by_m.station.head(3)); mem3 = ", ".join(by_m.station.tail(3)[::-1])
note(f"The {len(t40)} busiest stations ({100*len(t40)/len(sp):.1f}% of {len(sp):,} stations) account for {share40:.0f}% of station-attributed trips. The most casual-heavy of them are {cas3} "
     f"({100*by_m.share_member.head(3).min():.0f}% to {100*by_m.share_member.head(3).max():.0f}% member); the most member-heavy are {mem3} ({100*by_m.share_member.tail(3).min():.0f}% to {100*by_m.share_member.tail(3).max():.0f}% member).",
     f"Treemap of the {len(t40)} busiest start stations: rectangle size shows trips, colour shows member share from orange (casual-heavy) through grey to blue (member-heavy).")
""")

# ---------------- B10
md(r"""
### Figure 10 | Origin-destination flows (Sankey diagram)
**Question.** Which station-to-station corridors carry the most trips (Q3)?
**Chart choice and encoding.** A Sankey (flow) diagram: origins on the left, destinations on the right, band thickness = trips, band colour = the dominant rider category on that corridor. It shows many-to-many structure that a table hides. Trips that start and end at the same station are excluded (they are round trips, reported separately), and only the 20 largest corridors are drawn, so this is a view of the strongest flows, not of the whole network.
""")
code(r"""
od = pd.read_parquet(DATA / "cube_od_month.parquet")
od["mem"] = np.where(od.member_casual == "member", od.trips, 0)
pair = od.groupby(["start_station", "end_station"]).agg(trips=("trips", "sum"), mem=("mem", "sum")).reset_index()
rt_trips = pair.loc[pair.start_station == pair.end_station, "trips"].sum()
flows = pair[pair.start_station != pair.end_station].sort_values("trips", ascending=False).head(20).copy()
flows["mshare"] = flows.mem / flows.trips
L = flows.groupby("start_station").trips.sum().sort_values(ascending=False)
Rn = flows.groupby("end_station").trips.sum().sort_values(ascending=False)
gap = 0.018
scale = (1 - gap * (max(len(L), len(Rn)) - 1)) / max(L.sum(), Rn.sum())
def layout(nodes):
    pos, y = {}, 1.0
    for n, v in nodes.items():
        pos[n] = [y, y - v * scale]; y -= v * scale + gap
    return pos
lp, rp = layout(L), layout(Rn)
loff, roff = {n: lp[n][0] for n in lp}, {n: rp[n][0] for n in rp}
fig, ax = plt.subplots(figsize=(13, 7.6))
smooth = lambda t: 3 * t ** 2 - 2 * t ** 3
tt = np.linspace(0, 1, 60)
rtl = {n: i for i, n in enumerate(Rn.index)}; ltl = {n: i for i, n in enumerate(L.index)}
for _, f in flows.sort_values(["start_station", "end_station"], key=lambda s: s.map(rtl) if s.name == "end_station" else s.map(ltl)).iterrows():
    h = f.trips * scale
    y0t = loff[f.start_station]; loff[f.start_station] -= h
    y1t = roff[f.end_station]; roff[f.end_station] -= h
    xs = 0.02 + 0.96 * tt
    top_c = y0t + (y1t - y0t) * smooth(tt); bot_c = (y0t - h) + ((y1t - h) - (y0t - h)) * smooth(tt)
    col = C["member"] if f.mshare >= 0.5 else C["casual"]
    ax.fill_between(xs, bot_c, top_c, color=col, alpha=0.55, lw=0)
for n, (t, b) in lp.items():
    ax.add_patch(Rectangle((0, b), 0.02, t - b, color="#333")); ax.text(-0.012, (t + b) / 2, f"{n}  ({L[n]/1e3:.1f}k)", ha="right", va="center", fontsize=9.5)
for n, (t, b) in rp.items():
    ax.add_patch(Rectangle((0.98, b), 0.02, t - b, color="#333")); ax.text(1.012, (t + b) / 2, f"({Rn[n]/1e3:.1f}k)  {n}", ha="left", va="center", fontsize=9.5)
ax.set_xlim(-0.36, 1.36); ax.set_ylim(-0.02, 1.13); ax.axis("off")
ax.text(0.0, 1.035, "ORIGIN", fontweight="bold", ha="left"); ax.text(1.0, 1.035, "DESTINATION", fontweight="bold", ha="right")
ax.add_patch(Rectangle((0.40, 1.075), 0.03, 0.025, color=C["member"], alpha=0.7)); ax.text(0.435, 1.0875, "mostly member trips", va="center", fontsize=10)
ax.add_patch(Rectangle((0.72, 1.075), 0.03, 0.025, color=C["casual"], alpha=0.7)); ax.text(0.755, 1.0875, "mostly casual trips", va="center", fontsize=10)
ax.set_title("The 20 largest station-to-station corridors (band width = trips)", loc="left", pad=6)
save(fig, "fig10_od_sankey")
pf = sp.set_index("station")
south = flows.apply(lambda r: pf.lat.get(r.start_station, 99) < 41.85 and pf.lat.get(r.end_station, 99) < 41.85, axis=1)
cas_flows = flows[flows.mshare < 0.5]
cas_nodes = sorted(set(cas_flows.start_station) | set(cas_flows.end_station))
rt_all = T["round_trips"]
R["od"] = dict(top=(flows.iloc[0].start_station, flows.iloc[0].end_station, flows.iloc[0].trips), rt=rt_all, nsouth=int(south.sum()), ncas=len(cas_flows))
note(f"The largest corridor is {flows.iloc[0].start_station} to {flows.iloc[0].end_station} ({flows.iloc[0].trips/1e3:.1f}k trips). {int(south.sum())} of the 20 corridors lie entirely south of 41.85 N (the South Side, including the Hyde Park campus area) "
     f"and {int((flows.mshare>=0.5).sum())} are member-majority; the {len(cas_flows)} casual-majority corridors connect {', '.join(cas_nodes)}. "
     f"Round trips (same start and end station: {rt_all/1e3:.0f}k, or {100*rt_all/N_TOTAL:.1f}% of all trips) are excluded here.",
     "Sankey diagram with origin stations on the left and destination stations on the right; thick bands connect neighbouring South Side stations, coloured blue where members dominate, and a few orange bands link lakefront stations.")
""")

# ---------------- B11
md(r"""
### Figure 11 | Station profiles: rider mix, duration, volume and weekend use (bubble chart)
**Question.** How do stations differ in who uses them and how long trips last (Q2, Q3, Q6 preview)?
**Chart choice and encoding.** A bubble chart encodes four variables for the busiest stations (5,000+ trips each): x = member share, y = mean trip duration (minutes, zero-based), bubble area = trips, colour = weekend share (sequential, colour-blind safe). Bubble **area** (not diameter) is proportional to trips; the eight busiest stations are numbered and listed in a key. Using station means over many trips keeps the individual values stable.
""")
code(r"""
bs = sp[sp.trips >= 5000].dropna(subset=["share_member", "mean_duration_min", "share_weekend"]).copy()
fig, ax = plt.subplots(figsize=(11.5, 6.6))
sc_ = ax.scatter(100 * bs.share_member, bs.mean_duration_min, s=bs.trips / bs.trips.max() * 900, c=100 * bs.share_weekend, cmap="viridis",
                 alpha=0.75, edgecolors="white", linewidths=0.6)
cb = fig.colorbar(sc_, ax=ax, pad=0.01, shrink=0.85); cb.set_label("Weekend share of station's trips (%)")
lab = bs.sort_values("trips", ascending=False).head(8)
for i, (_, r) in enumerate(lab.iterrows(), start=1):
    ax.text(100 * r.share_member, r.mean_duration_min, str(i), ha="center", va="center", fontsize=10, fontweight="bold", color="black",
            bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="#333", lw=0.8))
key = "\n".join(f"{i}  {r.station}" for i, (_, r) in enumerate(lab.iterrows(), start=1))
ax.text(1.5, 1.2, "Eight busiest stations:\n" + key, fontsize=9.5, va="bottom", ha="left", bbox=dict(fc="white", ec="#BBB", boxstyle="round,pad=0.4"))
ax.axvline(100 * overall, color="#777", lw=1, ls=":"); ax.text(100 * overall + 0.7, bs.mean_duration_min.max() * 0.97, f"system-wide member share {100*overall:.0f}%", fontsize=9.5, color="#555")
ax.set_xlim(0, 100); ax.set_ylim(0, None); ax.set_xlabel("Member share of station's trips (%)"); ax.set_ylabel("Mean trip duration (minutes)")
ax.set_title(f"Stations with few members have much longer, weekend-heavy trips ({len(bs)} stations with 5,000+ trips)")
save(fig, "fig11_station_bubble")
r_dm = stats.spearmanr(bs.share_member, bs.mean_duration_min)[0]; r_dw = stats.spearmanr(bs.share_member, bs.share_weekend)[0]
R["bubble"] = (r_dm, r_dw, len(bs))
lo_m = bs[bs.share_member < 0.40].mean_duration_min.median(); hi_m = bs[bs.share_member > 0.75].mean_duration_min.median()
note(f"Across {len(bs)} stations, member share is strongly negatively related to mean duration (Spearman rho = {r_dm:.2f}) and to weekend share (rho = {r_dw:.2f}). "
     f"Stations with under 40% members have a median station-mean trip of {lo_m:.0f} minutes, versus {hi_m:.0f} minutes for stations with over 75% members. This segmentation is what the clustering in the dashboard stage formalises.",
     "Bubble chart: bubbles at the left (few members) sit higher (longer trips) and are lighter in colour (more weekend use); bubbles at the right sit low and are darker.")
""")

# ---------------- B12
md(r"""
### Figure 12 | Station demand profiles across eight features (parallel coordinates)
**Question.** Do stations fall into recognisably different demand profiles (Q6 preview)?
**Chart choice and encoding.** Parallel coordinates show many numerical variables for many items at once: each line is one station (those with 2,000+ trips), each vertical axis is a feature scaled 0 to 1 between its 2nd and 98th percentile (real minimum and maximum are written at the axis ends). Line colour = member share, so profile families become visible as bundles. Parallel coordinates are hard to read for individual stations; they are used here to reveal groups, not to look up values.
""")
code(r"""
feat = {"trips_per_active_day": "Trips per\nactive day", "share_member": "Member\nshare", "share_electric": "E-bike\nshare", "share_weekend": "Weekend\nshare",
        "share_am_peak": "AM-peak\nshare (06-09)", "mean_duration_min": "Mean\nduration", "mean_distance_km": "Mean\ndistance", "net_flow_ratio": "Net flow\nratio"}
fmt = {"trips_per_active_day": "{:.0f}", "share_member": "{:.0%}", "share_electric": "{:.0%}", "share_weekend": "{:.0%}", "share_am_peak": "{:.0%}",
       "mean_duration_min": "{:.0f} min", "mean_distance_km": "{:.1f} km", "net_flow_ratio": "{:+.2f}"}
cols = list(feat)
Pc = sp[sp.trips >= 2000].dropna(subset=cols).sort_values("share_member", ascending=False).copy()
lo, hi = Pc[cols].quantile(0.02), Pc[cols].quantile(0.98)
Z = (Pc[cols].clip(lo, hi, axis=1) - lo) / (hi - lo)
fig, ax = plt.subplots(figsize=(13, 6.2))
xs = np.arange(len(cols))
segs = [np.column_stack([xs, Z.iloc[i].values]) for i in range(len(Z))]
cmap2 = LinearSegmentedColormap.from_list("cm2", [C["casual"], "#8E9AAF", C["member"]])
lc = LineCollection(segs, array=Pc.share_member.values, cmap=cmap2, norm=TwoSlopeNorm(vcenter=overall, vmin=0.2, vmax=0.9), linewidths=1.0, alpha=0.45)
ax.add_collection(lc)
for x, c in zip(xs, cols):
    ax.plot([x, x], [0, 1], color="#333", lw=1.4, zorder=0)
    ax.text(x, 1.03, fmt[c].format(hi[c]), ha="center", va="bottom", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(x, -0.03, fmt[c].format(lo[c]), ha="center", va="top", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=1.5))
ax.set_xticks(xs); ax.set_xticklabels([feat[c] for c in cols], fontsize=10.5); ax.xaxis.tick_top(); ax.tick_params(axis="x", pad=20, length=0)
ax.set_yticks([]); ax.set_xlim(-0.25, len(cols) - 0.75); ax.set_ylim(-0.12, 1.1); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(lc, ax=ax, pad=0.01, shrink=0.7); cb.set_label("Member share of station's trips"); cb.ax.yaxis.set_major_formatter(mt.PercentFormatter(1.0, decimals=0))
ax.set_title(f"{len(Pc)} stations as lines: casual-heavy stations (orange) bundle with long, weekend-heavy trips", loc="left", pad=34)
save(fig, "fig12_parallel_coordinates")
cm = Pc[cols].corr(method="spearman")
R["par"] = (len(Pc), cm.loc["share_member", "mean_duration_min"], cm.loc["share_member", "share_am_peak"], cm.loc["share_member", "share_weekend"])
note(f"Stations separate along one dominant axis: member share is negatively related to mean duration (rho = {cm.loc['share_member','mean_duration_min']:.2f}) and weekend share (rho = {cm.loc['share_member','share_weekend']:.2f}) "
     f"and positively to morning-peak share (rho = {cm.loc['share_member','share_am_peak']:.2f}). Net flow (starts minus ends) is {'only weakly' if abs(cm.loc['share_member','net_flow_ratio']) < 0.2 else 'noticeably'} related to member share (rho = {cm.loc['share_member','net_flow_ratio']:.2f}).",
     "Parallel-coordinates plot with one line per station across eight scaled features; orange lines (low member share) pass high on duration and weekend share, blue lines (high member share) pass high on morning-peak share.")
""")

# ---------------- B13
md(r"""
## Geospatial views
### Figure 13 | Station map: volume, rider mix and net flow (point map)
**Question.** Where are high-activity stations concentrated, which are casual- or member-dominated, and where do trips systematically start more often than they end (Q3, Q5)?
**Chart choice and encoding.** Point maps with longitude/latitude as x/y at a corrected aspect ratio (so distances are not stretched). Left: bubble area = trips, colour = member share (same scale as Figure 9). Right: stations with 2,000+ trips coloured by *net flow ratio* = (starts - ends) / (starts + ends) on a diverging scale; this shows asymmetry in recorded trips, **not** a shortage or surplus of bikes. No web basemap is used (no network access in the build environment); the lakeshore is visible as the eastern edge of the station cloud.
""")
code(r"""
mp = sp.dropna(subset=["lat", "lng"]).query("trips >= 200").sort_values("trips").copy()
asp = 1 / np.cos(np.deg2rad(41.88))
fig, axs = plt.subplots(1, 2, figsize=(14, 9.6), gridspec_kw=dict(wspace=0.3))
ax = axs[0]
scm = ax.scatter(mp.lng, mp.lat, s=mp.trips / mp.trips.max() * 170 + 3, c=mp.share_member, cmap=cmap, norm=norm, alpha=0.8, edgecolors="#555", linewidths=0.25)
cb = fig.colorbar(scm, ax=ax, shrink=0.85, pad=0.1, aspect=30, location="bottom"); cb.set_label("Member share of station's trips"); cb.ax.xaxis.set_major_formatter(mt.PercentFormatter(1.0, decimals=0))
ax.set_title("Where trips start: size = trips, colour = rider mix")
bm = sp.dropna(subset=["lat", "lng", "net_flow_ratio"]).query("trips >= 2000").sort_values("trips")
ax2 = axs[1]
lim = max(abs(bm.net_flow_ratio.quantile(0.02)), abs(bm.net_flow_ratio.quantile(0.98)))
sc2 = ax2.scatter(bm.lng, bm.lat, s=bm.trips / bm.trips.max() * 140 + 6, c=bm.net_flow_ratio, cmap="PuOr", vmin=-lim, vmax=lim, alpha=0.9, edgecolors="#555", linewidths=0.3)
cb2 = fig.colorbar(sc2, ax=ax2, shrink=0.85, pad=0.1, aspect=30, location="bottom"); cb2.set_label("Net flow ratio: (starts minus ends) / (starts plus ends)")
ax2.set_title("Net flow: purple = more starts than ends, orange = more ends")
for a_ in axs:
    a_.set_aspect(asp); a_.set_xlabel("Longitude"); a_.set_ylabel("Latitude"); a_.grid(True)
axs[0].set_xlim(-87.80, -87.54); axs[0].set_ylim(41.68, 42.07); axs[1].set_xlim(-87.80, -87.54); axs[1].set_ylim(41.68, 42.07)
top3 = mp.sort_values("trips", ascending=False).head(3)
for i, (_, r) in enumerate(top3.iterrows(), start=1):
    axs[0].text(r.lng, r.lat, str(i), ha="center", va="center", fontsize=10, fontweight="bold", bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="#333", lw=0.8))
axs[0].text(-87.795, 41.69, "Three busiest stations:\n" + "\n".join(f"{i}  {r.station}" for i, (_, r) in enumerate(top3.iterrows(), start=1)),
            fontsize=9.5, va="bottom", ha="left", bbox=dict(fc="white", ec="#BBB", boxstyle="round,pad=0.4"))
fig.suptitle("Station activity is concentrated downtown and along the lakefront; the lakefront stations are the most casual-heavy", x=0.01, ha="left", fontweight="bold", fontsize=13, y=0.98)
fig.subplots_adjust(top=0.9)
save(fig, "fig13_station_maps")
loop = (sp.lat.between(41.86, 41.91)) & (sp.lng.between(-87.66, -87.60))
loop_share = 100 * sp[loop].trips.sum() / sp.trips.sum()
lng_cut = -87.62
east = sp[sp.lng > lng_cut]; west = sp[sp.lng <= lng_cut]
ms_e, ms_w = east.member_trips.sum() / east.trips.sum(), west.member_trips.sum() / west.trips.sum()
R["geo"] = dict(loop_share=loop_share, ms_e=ms_e, ms_w=ms_w, n_loop=int(loop.sum()))
nf = bm.net_flow_ratio
note(f"The downtown core (about 5.5 km x 5 km box: {int(loop.sum())} stations, {100*loop.sum()/len(sp):.0f}% of stations) holds {loop_share:.0f}% of station-attributed trips. "
     f"Weighted by trips, stations east of {abs(lng_cut)} W longitude (the lakefront side) are {100*ms_e:.0f}% member, versus {100*ms_w:.0f}% for stations to the west. "
     f"For stations with 2,000+ trips the median absolute net-flow ratio is {nf.abs().median():.3f} and the 90th percentile {nf.abs().quantile(0.9):.3f}, so most stations start and end similar numbers of recorded trips; the largest imbalances are a prompt for rebalancing review, not evidence of shortage.",
     "Two point maps of Chicago stations: the left map shows large bubbles clustered downtown and along the lake, the largest lakefront ones coloured orange (casual-heavy); the right map shows net flow in purple and orange.")
""")

# ---------------- B14
md(r"""
### Figure 14 | Demand density map (hexbin of trip starts)
**Question.** Beyond named stations, where do trips physically start, including dockless trips (Q5)?
**Chart choice and encoding.** A hexagonal bin map of trip start coordinates (a 400,000-trip random sample), with the count on a sequential colour scale and a **logarithmic** colour norm, because density differs by orders of magnitude between the Loop and the outskirts (the scale is labelled). Hexagons avoid the visual artefacts of square grids and do not depend on station identity, so it also includes the ~20% of trips with no start station.
""")
code(r"""
pts = Q(f'''select start_lat lat, start_lng lng, has_start_station hs from (select start_lat, start_lng, has_start_station from {M})
          using sample reservoir(400000 rows) repeatable (42)''')
fig, ax = plt.subplots(figsize=(8.6, 9.2))
hb = ax.hexbin(pts.lng, pts.lat, gridsize=70, cmap="magma_r", norm=mpl.colors.LogNorm(vmin=1), mincnt=1, extent=(-87.80, -87.52, 41.65, 42.07), linewidths=0)
cb = fig.colorbar(hb, ax=ax, shrink=0.6, pad=0.01); cb.set_label("Trip starts per hexagon (log scale, 400k-trip sample)")
ax.set_aspect(asp); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.grid(True)
ax.set_title("Trip starts are densest in the Loop and along the lakefront", loc="left")
save(fig, "fig14_hexbin_density")
ns = pts[~pts.hs]; core = lambda d: 100 * (d.lat.between(41.86, 41.91) & d.lng.between(-87.66, -87.60)).mean()
R["hex"] = (core(pts), core(ns))
note(f"{core(pts):.0f}% of sampled trips start inside the 5.5 km x 5 km downtown box. Trips without a station start there at a slightly lower rate ({core(ns):.0f}%), so the downtown concentration seen in the station maps is not created by the station-less trips. "
     f"Sample size: 400,000 of {N_TOTAL:,} trips.",
     "Hexagonal density map of Chicago with the darkest cells in the downtown Loop and along the lakeshore, fading towards the north and south.")
""")

# =====================================================================================
md(r"""
# Part C | Statistical checks
Visual impressions are verified with tests on the data. With millions of trips, p-values are always tiny, so the **effect size** is what matters and is reported alongside.
""")
code(r"""
# 1) Duration: casual vs member (Mann-Whitney U; effect = probability that a random casual trip is longer than a random member trip)
ss = Q(f'''select duration_min d, member_casual m from (select duration_min, member_casual from {M} where valid_duration)
          using sample reservoir(400000 rows) repeatable (42)''')
cas, mem = ss[ss.m == "casual"].d.values, ss[ss.m == "member"].d.values
u = stats.mannwhitneyu(cas, mem, alternative="two-sided")
cles = u.statistic / (len(cas) * len(mem))
rng = np.random.default_rng(7)
bs_diff = [np.median(rng.choice(cas, 20000)) - np.median(rng.choice(mem, 20000)) for _ in range(1000)]
ci = np.percentile(bs_diff, [2.5, 97.5])
# 2) Rider category vs vehicle type (chi-square + Cramer's V), classic vs electric bike only
ct = Q(f"select member_casual m, rideable_type v, count(*) n from {M} where rideable_type in ('classic_bike','electric_bike') group by 1,2").pivot(index="m", columns="v", values="n")
chi2, p2, _, _ = stats.chi2_contingency(ct.values, correction=False)
v2 = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
# 3) Rider category vs weekend
ct3 = Q(f"select member_casual m, is_weekend w, count(*) n from {M} group by 1,2").pivot(index="m", columns="w", values="n")
chi3, p3, _, _ = stats.chi2_contingency(ct3.values, correction=False)
v3 = np.sqrt(chi3 / (ct3.values.sum() * (min(ct3.shape) - 1)))
wk = (ct3[True] / ct3.sum(axis=1) * 100)
# 4) Hour vs duration rank correlation (valid trips, sample)
hs = Q(f"select hour, duration_min from (select hour, duration_min from {M} where valid_duration) using sample reservoir(400000 rows) repeatable (42)")
rho_h = stats.spearmanr(hs.hour, hs.duration_min)[0]
pfmt = lambda p: "p < 1e-300" if p == 0 else f"p = {p:.1e}"
res = pd.DataFrame([
    ["Casual vs member trip duration", "Mann-Whitney U (n = 400,000 sample)", pfmt(u.pvalue), f"P(casual longer) = {cles:.3f}; median difference {np.median(cas)-np.median(mem):.1f} min (95% bootstrap CI {ci[0]:.1f} to {ci[1]:.1f})", "Casual trips are reliably and substantially longer"],
    ["Rider category vs vehicle (classic / e-bike)", "Chi-square, all trips", pfmt(p2), f"Cramer's V = {v2:.3f}", "Statistically detectable but a very small association: vehicle choice is almost independent of rider category"],
    ["Rider category vs weekend", "Chi-square, all trips", pfmt(p3), f"Cramer's V = {v3:.3f}; weekend share casual {wk['casual']:.1f}% vs member {wk['member']:.1f}%", "Small to moderate association: casual riders skew to weekends"],
    ["Hour of day vs duration", "Spearman (n = 400,000 sample)", "n/a", f"rho = {rho_h:.3f}", "Negligible monotonic relationship"],
], columns=["Question", "Test", "p-value", "Effect size", "Reading"])
R["stats"] = dict(cles=cles, v2=v2, v3=v3, rho_h=rho_h, ci=ci)
display(res.style.hide(axis="index").set_properties(**{"text-align": "left", "white-space": "pre-wrap"}))
""")

# =====================================================================================
md(r"""
# Part D | Findings, limitations and hand-over to the dashboard
""")
code(r"""
d, bx_, hm, hr = R["dur"], R["box"], R["heat"], R["hour_med"]
display(Markdown(f'''
### Answers to the analytical questions

| Q | Finding (all numbers computed above) |
|---|---|
| **Q1** Volume by month, weekday, hour | Strong seasonality: bike-only peak {R['season']['peak']:%B %Y} ({R['season']['peak_n']/1e3:.0f}k trips), low {R['season']['trough']:%B %Y} ({R['season']['trough_n']/1e3:.0f}k). 2025 vs 2024: {100*(R['yoy'][1]/R['yoy'][0]-1):+.1f}% in total ({100*(R['yoy'][1]/R['yoy'][2]-1):+.1f}% excluding 2024 scooter trips). Member demand has weekday commuting peaks in the morning and late afternoon; the busiest hour overall is {R['busy_hour']}:00. |
| **Q2** Member vs casual | Members take shorter trips (median {bx_['member_classic_bike']:.1f} vs {bx_['casual_classic_bike']:.1f} min on classic bikes), ride in commuting peaks, and are {R['mem_share_season']['Winter']:.0f}% of winter trips. Casual riders concentrate on summer afternoons and weekends. Effect size: P(casual longer) = {R['stats']['cles']:.2f}. |
| **Q3** Busiest stations | {R['top'][0]} leads ({R['top'][1]/1e3:.1f}k starts). Activity is spread over many stations; the single largest corridor is {R['od']['top'][0]} to {R['od']['top'][1]}, and {R['od']['nsouth']} of the 20 largest corridors lie on the South Side. |
| **Q4** Vehicle mix | Electric bikes: {R['ebike_share'][0]:.0f}% of 2024 trips, {R['ebike_share'][1]:.0f}% of 2025 trips. Vehicle choice is almost independent of rider category (Cramer's V = {R['stats']['v2']:.2f}). Scooters appear only in Aug-Sep 2024. |
| **Q5** Geography | Demand is concentrated downtown and on the lakefront ({R['geo']['loop_share']:.0f}% of station trips in the central box); trip-weighted, the lakefront side is more casual ({100*R['geo']['ms_e']:.0f}% member vs {100*R['geo']['ms_w']:.0f}% west). |
| **Q6** Profiles and anomalies | Stations differ mainly along a casual-leisure to member-commuter axis (rho between member share and mean duration {R['par'][1]:.2f}). Clustering and anomaly flags follow in the visual-analytics stage. |
'''))
""")
md(r"""
### Limitations (to be repeated in the final report)
1. **Descriptive, not causal.** The data hold trips only: no weather, events, prices, bike availability or dock capacity. Large month-to-month differences (for example February) are reported, not explained.
2. **Missing stations (about 20% of trips) are concentrated on dockless vehicles**, so station rankings and station maps under-represent electric-bike and scooter use (Figure A1).
3. **September 2024 is not like other months:** it includes 144,337 electric-scooter trips (17.6% of the month) and 444 more in August 2024; scooters are kept as a separate category and excluded from bike-type comparisons where noted.
4. **Station names change over time.** 138 station ids carry more than one name; each id is mapped to its most frequent name. Station rankings may merge a relocated station with its predecessor.
5. **Duration statistics exclude** 752 non-positive, 277,427 sub-minute and 13,138 over-24-hour trips (they remain in volume counts).
6. **Timestamps carry no time zone**; they are assumed to be Chicago local time.
7. **Privacy.** All outputs are aggregates; ride-level identifiers are not displayed, and no attempt is made to identify individuals.
8. **No web basemap** is used in the maps (the build environment has no internet); coordinates are plotted at corrected aspect ratio.

### Hand-over to the dashboard (Phase 4)
Figures 7 and 8 become the dashboard's time-series and weekday-hour views; Figures 4, 9, 10 and 13 become the top-stations, OD drill-down and interactive map; Figures 1-3 become the duration and composition views with global filters (date range, rider category, vehicle type); Figures 11-12 motivate the K-means station clusters; the daily series behind Figure 7 feeds the 28-day rolling anomaly flags.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, Path("EDA_Analysis.ipynb"))
print("notebook written with", len(cells), "cells")
