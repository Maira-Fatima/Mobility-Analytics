# G-14 | Bike-Sharing Mobility Analytics (Divvy 2024-2025)

**Live dashboard:** [https://mobility-analytics-u4ver2jxlueqrr8a5hteuj.streamlit.app/]  
**Team:** [Maira Fatima], [Bilal Shabbir] · DSC327 Data Visualization Techniques, BDS 6, Fall 2026

![Dashboard overview](figures/dashboard/01_overview.png)

**Data source and licence:** Divvy trip data, published by Lyft Bikes and Scooters, LLC for the City of Chicago under the licence published on Divvy's official data page (https://divvybikes.com/system-data). [Paste the exact licence wording from Divvy's official page before submission.]


DSC327 Data Visualization Techniques, Final Lab Project, Fall 2026 (BDS 6).
Primary stack: **Python** (pandas, Plotly, Streamlit, scikit-learn, Seaborn/Matplotlib) with GitHub version control.

This repository converts two years of Divvy (Chicago) trip records into an evidence-based mobility
analytics solution for bike-share operations analysts and urban mobility planners.

## Status of deliverables

| # | Deliverable | Status |
|---|---|---|
| 1 | Project proposal (2 pages) | Provided by the team (`G14_Project_Proposal.pdf`) |
| 2 | Cleaned dataset and data dictionary | **Done** (24 months) |
| 3 | Data preparation and exploratory notebook | **Done** (`EDA_Analysis.ipynb`, 15 figures in `figures/`) |
| 4 | Interactive dashboard (Streamlit) with visual analytics | **Done** (`app.py`, screenshots in `figures/dashboard/`) |
| 5 | Data story (8 to 10 slides) | Planned |
| 6 | Final report (12 to 15 pages) with evaluation and ethics | Planned |
| 7 | Demo video script (5 minutes) | Planned |
| 8 | GitHub repository | This repository |

## Repository layout

```
app.py               Streamlit dashboard (6 tabs): the only file you run to see the product
analytics.py         reusable analysis: anomaly detection, K-means clustering and diagnostics, forecasting backtest;
                     also a command line that writes the clusters, anomaly table and forecast outputs
prepare_data.py      reproducible cleaning and preprocessing pipeline (raw ZIPs to cleaned table and dashboard cubes)
EDA_Analysis.ipynb   exploratory notebook: charts, statistics, correlations, temporal analysis and findings
EDA_Analysis.html    the same notebook, executed, as a single HTML file
scripts/             build_data_docs.py (data dictionary and preparation report), build_eda_notebook.py (regenerates the notebook)
data/raw/            monthly Divvy ZIP files (not committed; see "Get the data")
data/processed/      cleaned table, cubes and station tables created by the pipeline
docs/                data dictionary, cleaning log, quality reports (PDF, XLSX, CSV, JSON), forecast metrics
figures/             static exploratory figures (PNG, 200 dpi) and figures/dashboard/ screenshots
.streamlit/          theme
```

## Get the data

Download the monthly files `YYYYMM-divvy-tripdata.zip` for January 2024 to December 2025 from
https://divvy-tripdata.s3.amazonaws.com/index.html and place them, unchanged, in `data/raw/`.
Do not unzip them. The pipeline reads each monthly archive directly.

Data source: Divvy / Lyft Bikes and Scooters, LLC, published under the Divvy data licence agreement
(quote the licence text from the official page in the final report).

> **Completeness:** all 24 monthly files (January 2024 to December 2025) are included. The September 2024
> file (about 157 MB as CSV) was supplied in four ZIP parts, merged and verified (821,276 rows, unique
> `ride_id`, all trips in 31 August to 30 September 2024) and stored as `202409-divvy-tripdata.zip`.
>
> **Vehicle types:** `electric_scooter` is recorded only in some months (see `docs/cleaning_log.csv`).
> It is kept as a separate category; "electric" in this project always means electric bikes.

## Run

```bash
python -m venv .venv && source .venv/bin/activate        # optional
pip install -r requirements-dev.txt                        # full set; use requirements.txt for the dashboard only
python prepare_data.py --raw data/raw --out data/processed --docs docs   # about 4 to 6 minutes
python scripts/build_data_docs.py --out data/processed --docs docs       # data dictionary and report
python analytics.py                                      # clusters, anomalies and forecast, about 5 minutes
jupyter nbconvert --to notebook --execute --inplace EDA_Analysis.ipynb   # optional: re-run the notebook, about 20 seconds
streamlit run app.py                                     # opens http://localhost:8501
```

`python analytics.py clusters`, `anomalies` or `forecast` runs one part only. The dashboard reads the files in
`data/processed/`, so run `prepare_data.py` and `analytics.py` once before `streamlit run app.py`.

Tested with Python 3.12, pandas 3.0, NumPy 2.5, PyArrow 26. About 3 GB of free memory is enough,
because the pipeline works one month at a time.

## Dashboard (Streamlit)

The app reads only the aggregated files in `data/processed/` (cubes, station tables), never raw trips.

| Requirement | Where |
|---|---|
| 5 KPI cards with previous-period change | top of every tab |
| Global filters: date-range slider, rider type, vehicle type, trend granularity, focus station, reset | sidebar |
| 6+ coordinated views | trend lines, monthly bars, rider donut, vehicle mix, weekday x hour heatmap, duration distribution, top stations, map, OD bars, Sankey, PCA, cluster map, anomaly chart |
| Cross-filtering / linked views | click month bar to set date range; click map, bar, PCA or cluster point to focus a station; click anomaly marker to drill in |
| Drill-down / drill-through | station detail panel, origin-destination drill-down, anomaly day vs reference hours |
| Interactive map | station map (street tiles or offline plain coordinates), switchable colour metric |
| Visual analytics | K-means station clusters with adjustable k, silhouette and seed stability; rolling-baseline anomaly detection with adjustable window, threshold and weekday adjustment |
| Decision support | "Decisions & notes" tab generates actions from the filtered data |
| Accessibility | Okabe-Ito colour-blind-safe palette, shapes plus colour for anomaly flags, tooltips, data-table expanders |

Known limits: the street basemap needs internet access (use "Plain coordinates" offline). Flows follow the date (whole months), rider and vehicle filters, and keep only station pairs with at least 30 trips. The station clusters are weak (average silhouette 0.21, so very weak structure) and fixed to all 24 months; the Segments tab states this and lists the limitations next to the chart.

## What the pipeline does

1. Validates every archive (integrity test, single CSV, identical 13-column schema).
2. Parses mixed timestamp formats and assigns months from the trip start time.
3. Removes cross-file duplicate `ride_id` values.
4. Standardises text, validates categories and coordinates, never imputes locations.
5. Flags (does not delete) invalid or extreme durations, so volume analysis uses every trip while
   duration statistics use only trips of 1 to 1,440 minutes.
6. Builds one canonical name per station and a station profile table.
7. Derives calendar fields, duration, straight-line distance and quality flags.
8. Writes the cleaned master table, dashboard cubes, a 50,000-trip sample, and a cleaning log that
   records every decision with its justification.

See `docs/G14_Data_Preparation_Report.pdf` for the data dictionary, cleaning log and quality tables.

## Academic integrity and AI disclosure

Code and text in this project were produced with assistance from an AI tool (Claude, Anthropic).
The team reviewed and ran the code and must be able to explain every step during the viva.
All data, libraries and AI tools used are cited in the final report.
