#!/usr/bin/env python3
"""
G-14 | Bike-Sharing Mobility Analytics (Divvy 2024-2025)
Builds the data dictionary and the data-preparation documentation (PDF + XLSX + CSV)
from the outputs of 01_prepare_data.py.

Usage:  python scripts/build_data_docs.py --out data/processed --docs docs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY = colors.HexColor("#1F3A5F")
GREY = colors.HexColor("#F2F4F7")
LINE = colors.HexColor("#C9CED6")

# name, dtype, kind, description, values / unit / derivation
DICTIONARY = [
    ("ride_id", "string", "Raw", "Unique trip identifier (primary key).", "16-character hex code, upper-cased and trimmed."),
    ("rideable_type", "category", "Raw", "Type of vehicle used.", "classic_bike | electric_bike | electric_scooter (scooters are recorded only in some months; see cleaning log)"),
    ("member_casual", "category", "Raw", "Rider category.", "member = subscriber; casual = single-ride or day-pass rider."),
    ("started_at", "datetime", "Raw (cleaned)", "Trip start time as recorded (assumed Chicago local time).", "Truncated to whole seconds; time zone not recorded in source."),
    ("ended_at", "datetime", "Raw (cleaned)", "Trip end time as recorded.", "Truncated to whole seconds."),
    ("start_station_id", "string", "Raw (cleaned)", "Operator id of the start station; empty for dockless trips.", "Kept as recorded (formats differ between id families)."),
    ("start_station", "string", "Derived", "Canonical start station name.", "Most frequent name recorded for the station id; empty if no station."),
    ("end_station_id", "string", "Raw (cleaned)", "Operator id of the end station; empty for dockless trips.", "Kept as recorded."),
    ("end_station", "string", "Derived", "Canonical end station name.", "Most frequent name recorded for the station id; empty if no station."),
    ("start_lat", "float32", "Raw (cleaned)", "Latitude of trip start (WGS84).", "Degrees; validated against Greater Chicago box."),
    ("start_lng", "float32", "Raw (cleaned)", "Longitude of trip start (WGS84).", "Degrees; validated against Greater Chicago box."),
    ("end_lat", "float32", "Raw (cleaned)", "Latitude of trip end.", "Degrees; empty if missing or out of area (never imputed)."),
    ("end_lng", "float32", "Raw (cleaned)", "Longitude of trip end.", "Degrees; empty if missing or out of area (never imputed)."),
    ("start_date", "datetime", "Derived", "Calendar day of the trip start.", "started_at floored to midnight."),
    ("year", "int16", "Derived", "Calendar year of the trip start.", "2024 | 2025"),
    ("month", "int8", "Derived", "Calendar month number of the trip start.", "1 to 12"),
    ("year_month", "string", "Derived", "Year and month of the trip start.", "YYYY-MM"),
    ("week_start", "datetime", "Derived", "Monday of the week containing the trip start.", "Used as the weekly key of the station cube."),
    ("weekday_num", "int8", "Derived", "Day of week of the trip start.", "0 = Monday ... 6 = Sunday"),
    ("weekday", "category", "Derived", "Day-of-week name.", "Monday ... Sunday"),
    ("hour", "int8", "Derived", "Hour of day of the trip start.", "0 to 23"),
    ("is_weekend", "boolean", "Derived", "Trip started on Saturday or Sunday.", "True | False"),
    ("season", "category", "Derived", "Meteorological season of the trip start.", "Winter (Dec-Feb), Spring (Mar-May), Summer (Jun-Aug), Autumn (Sep-Nov)"),
    ("day_part", "category", "Derived", "Part of day of the trip start.", "Overnight (00-05), Morning peak (06-09), Midday (10-15), Evening peak (16-19), Night (20-23)"),
    ("duration_min", "float32", "Derived", "Trip duration.", "Minutes = (ended_at - started_at) / 60, rounded to 0.01; may be <= 0 for timestamp errors."),
    ("valid_duration", "boolean", "Flag", "Duration is inside the core analysis range.", "True when 1 <= duration_min <= 1440."),
    ("duration_flag", "category", "Flag", "Reason a duration is excluded from duration statistics.", "valid | non_positive | under_1_min | over_24_h"),
    ("end_coord_status", "category", "Flag", "Quality state of the end coordinates.", "valid | missing | out_of_area_removed"),
    ("distance_km", "float32", "Derived", "Straight-line (haversine) distance between start and end.", "Kilometres; empty if either coordinate is missing; not a route distance."),
    ("has_start_station", "boolean", "Flag", "Start station is known.", "True | False"),
    ("has_end_station", "boolean", "Flag", "End station is known.", "True | False"),
    ("round_trip", "boolean", "Flag", "Trip starts and ends at the same known station.", "True | False"),
    ("source_file", "string", "Lineage", "Monthly archive the trip was read from.", "YYYYMM"),
]

OUTPUT_FILES = [
    ("divvy_trips_clean.parquet", "Cleaned master table; one row per trip.", "trip"),
    ("divvy_trips_sample.csv", "Random sample of the cleaned trips, same columns (CSV, for inspection and submission).", "trip (sample)"),
    ("divvy_trips_sample.parquet", "Same sample in Parquet.", "trip (sample)"),
    ("cube_date_hour.parquet", "Dashboard cube: trips, valid-duration count and sum, distance, missing-station counts.", "date x hour x rider x bike"),
    ("cube_duration_bins.parquet", "Dashboard cube for duration distributions.", "date x rider x bike x duration band"),
    ("cube_station_week.parquet", "Dashboard cube for station rankings and map; start and end roles.", "week x role x station x rider x bike"),
    ("cube_od_month.parquet", "Origin-destination flows for pairs with at least 30 trips.", "start station x end station x month x rider"),
    ("station_profile.csv", "Station dimension: coordinates, volumes, shares, durations, net flow.", "station"),
    ("station_hour_matrix.csv", "Hourly start counts per station (input to demand-profile clustering).", "station x hour"),
]


def para(text, style):
    return Paragraph(str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), style)


def make_table(rows, col_widths, header=True, font=7):
    st = ParagraphStyle("c", fontName="Helvetica", fontSize=font, leading=font + 1.6)
    sh = ParagraphStyle("h", parent=st, fontName="Helvetica-Bold", textColor=colors.white)
    data = []
    for i, r in enumerate(rows):
        data.append([para(c, sh if (header and i == 0) else st) for c in r])
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.3, LINE),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
             ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), GREY))
    t.setStyle(TableStyle(style))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--docs", default="docs")
    a = ap.parse_args()
    out, docs = Path(a.out), Path(a.docs)

    summ = json.loads((docs / "data_quality_summary.json").read_text())
    cs = json.loads((docs / "column_stats.json").read_text())
    log = pd.read_csv(docs / "cleaning_log.csv")
    monthly = pd.read_csv(docs / "monthly_quality_report.csv")
    inv = pd.read_csv(docs / "file_inventory.csv")
    N = cs["rows"]

    # ---------------- dictionary with completeness and observed range ----------------
    rows = []
    for name, dtype, kind, desc, vals in DICTIONARY:
        nulls = cs["nulls"].get(name, 0)
        rng = cs["minmax"].get(name)
        cats = cs["categories"].get(name)
        if cats:
            observed = "; ".join(f"{k} ({v:,})" for k, v in sorted(cats.items(), key=lambda x: -x[1])[:7])
        elif rng:
            observed = f"{rng[0][:19]} to {rng[1][:19]}"
        else:
            observed = ""
        rows.append(dict(column=name, data_type=dtype, kind=kind, description=desc, allowed_values_or_derivation=vals,
                         missing_count=int(nulls), completeness_pct=round(100 * (1 - nulls / N), 2),
                         observed_range_or_categories=observed))
    dd = pd.DataFrame(rows)
    dd.to_csv(docs / "data_dictionary.csv", index=False)

    # output inventory with row counts and sizes
    inv_rows = []
    for fname, desc, grain in OUTPUT_FILES:
        p = out / fname
        if not p.exists():
            continue
        if p.suffix == ".parquet":
            nrows = pq.ParquetFile(p).metadata.num_rows
        else:
            nrows = sum(1 for _ in open(p, "rb")) - 1
        inv_rows.append(dict(file=f"data/processed/{fname}", description=desc, grain=grain, rows=nrows,
                             size_mb=round(p.stat().st_size / 1e6, 2)))
    outputs = pd.DataFrame(inv_rows)
    outputs.to_csv(docs / "output_files_inventory.csv", index=False)

    # ---------------- XLSX ----------------
    with pd.ExcelWriter(docs / "G14_Data_Dictionary_and_Cleaning_Log.xlsx", engine="openpyxl") as xw:
        dd.to_excel(xw, "Data dictionary", index=False)
        log.to_excel(xw, "Cleaning log", index=False)
        monthly.to_excel(xw, "Monthly quality", index=False)
        inv.drop(columns=["zip_corrupt_member"], errors="ignore").to_excel(xw, "Source files", index=False)
        outputs.to_excel(xw, "Output files", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = min(60, max(10, max(len(str(c.value)) if c.value is not None else 0 for c in col[:60]) + 2))
                ws.column_dimensions[col[0].column_letter].width = width

    # ---------------- PDF ----------------
    base = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=15, textColor=NAVY, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11, textColor=NAVY, spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("b", parent=base["BodyText"], fontName="Helvetica", fontSize=8.5, leading=11.5)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=10, textColor=colors.HexColor("#444444"))

    pdf_path = docs / "G14_Data_Preparation_Report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=12 * mm, bottomMargin=12 * mm,
                            title="G-14 Data Dictionary and Data Preparation Report", author="G-14 project team")
    W = landscape(A4)[0] - 24 * mm
    s = []
    s.append(Paragraph("G-14 | Bike-Sharing Mobility Analytics: Data Dictionary and Data Preparation Report", h1))
    s.append(Paragraph("DSC327 Data Visualization Techniques, Final Lab Project, Fall 2026 | Divvy trip data, January 2024 to December 2025", body))
    s.append(Spacer(1, 4))

    s.append(Paragraph("1. Dataset provenance and summary", h2))
    facts = [
        ["Item", "Value"],
        ["Source", "Divvy (Chicago) public trip-history files, https://divvy-tripdata.s3.amazonaws.com/index.html"],
        ["Licence", "Divvy data licence agreement (see the operator's website); data used for academic coursework only. The exact licence text must be quoted from the official page in the final report."],
        ["Collection method", "System-generated trip records exported by the operator, one CSV per month, published as monthly ZIP files; one row per trip; no rider identity is included."],
        ["Files received", f"{summ['files']} monthly archives; no corrupt archive members. Months absent or incomplete: {', '.join(summ['absent_months']) or 'none'}."],
        ["Rows read", f"{summ['rows_read']:,}"],
        ["Duplicate trips removed", f"{summ['duplicate_rows_removed']:,} (same ride_id present in two consecutive files)"],
        ["Rows in cleaned table", f"{summ['rows_clean']:,} rows x {len(DICTIONARY)} columns"],
        ["Period covered", f"{summ['first_trip'][:19]} to {summ['last_trip'][:19]} (trip start times)"],
        ["Canonical stations", f"{summ['stations_canonical']:,} station names (from {summ['raw_station_spellings']:,} raw name spellings)"],
        ["Attribute types", "Categorical (bike type, rider type, station, season), numerical (duration, distance, coordinates), temporal (start/end time and derived calendar fields), geospatial (latitude/longitude, station), hierarchical (year > season > month > week > day > hour; city > station)."],
        ["Core duration set", f"{summ['valid_duration_trips']:,} trips with 1 to 1,440 minutes; {summ['nonpositive_duration']:,} non-positive, {summ['under_1_min']:,} under one minute, {summ['over_24h']:,} over 24 hours are excluded from duration statistics only."],
    ]
    s.append(make_table(facts, [40 * mm, W - 40 * mm], font=8))

    s.append(Spacer(1, 4))
    s.append(Paragraph("2. Data dictionary (cleaned trip table)", h2))
    s.append(Paragraph("Completeness is computed over all cleaned rows. 'Observed' shows the data range or the most frequent categories with counts.", small))
    s.append(Spacer(1, 3))
    drows = [["Column", "Type", "Kind", "Description", "Allowed values / derivation", "Missing", "Complete %", "Observed"]]
    for r in rows:
        drows.append([r["column"], r["data_type"], r["kind"], r["description"], r["allowed_values_or_derivation"],
                      f"{r['missing_count']:,}", f"{r['completeness_pct']:.2f}", r["observed_range_or_categories"]])
    s.append(make_table(drows, [28 * mm, 15 * mm, 17 * mm, 52 * mm, 56 * mm, 17 * mm, 15 * mm, W - 200 * mm], font=6.6))

    s.append(PageBreak())
    s.append(Paragraph("3. Cleaning log (every decision and its justification)", h2))
    lrows = [["#", "Phase", "Field(s)", "Issue found", "Rows", "% of rows", "Action taken", "Justification"]]
    for _, r in log.iterrows():
        lrows.append([r["step"], r["phase"], r["field"], r["issue_found"], f"{int(r['rows_affected']):,}",
                      f"{r['pct_of_rows']:.3f}", r["action_taken"], r["justification"]])
    s.append(make_table(lrows, [7 * mm, 20 * mm, 27 * mm, 62 * mm, 17 * mm, 14 * mm, 62 * mm, W - 209 * mm], font=6.4))

    s.append(PageBreak())
    s.append(Paragraph("4. Monthly data-quality report (months assigned by trip start time)", h2))
    mrows = [["Month", "Trips", "% member", "% electric bike", "% scooter", "% missing start station", "Valid-duration trips",
              "Non-positive", "Under 1 min", "Over 24 h", "End coord. missing", "End coord. removed", "Coverage"]]
    for _, r in monthly.iterrows():
        mrows.append([r["year_month"], f"{int(r['trips']):,}", f"{r['pct_member']:.1f}" if pd.notna(r["pct_member"]) else "-",
                      f"{r['pct_electric']:.1f}" if pd.notna(r["pct_electric"]) else "-",
                      f"{r['pct_scooter']:.1f}" if pd.notna(r["pct_scooter"]) else "-",
                      f"{r['pct_missing_start_station']:.1f}" if pd.notna(r["pct_missing_start_station"]) else "-",
                      f"{int(r['valid_duration_trips']):,}", f"{int(r['nonpositive_duration']):,}", f"{int(r['under_1_min']):,}",
                      f"{int(r['over_24h']):,}", f"{int(r['end_coord_missing']):,}", f"{int(r['end_coord_out_of_area']):,}",
                      r["coverage_status"]])
    s.append(make_table(mrows, [16 * mm, 20 * mm, 16 * mm, 16 * mm, 16 * mm, 26 * mm, 26 * mm, 20 * mm, 20 * mm, 18 * mm, 22 * mm, 22 * mm, W - 238 * mm], font=7))

    s.append(Spacer(1, 6))
    s.append(Paragraph("5. Source files", h2))
    frows = [["File", "Rows read", "First trip start", "Last trip start", "Rows whose start month differs", "Fractional-second rows", "Duplicates dropped"]]
    for _, r in inv.iterrows():
        frows.append([r["file"], f"{int(r['rows_read']):,}", str(r["first_start"])[:19], str(r["last_start"])[:19],
                      f"{int(r['start_month_differs_from_file']):,}", f"{int(r['fractional_second_rows']):,}",
                      f"{int(r.get('duplicates_dropped', 0)):,}"])
    s.append(make_table(frows, [48 * mm, 22 * mm, 38 * mm, 38 * mm, 40 * mm, 34 * mm, W - 220 * mm], font=7))

    s.append(PageBreak())
    s.append(Paragraph("6. Prepared outputs", h2))
    orows = [["File", "Description", "Grain (one row per)", "Rows", "Size (MB)"]]
    for _, r in outputs.iterrows():
        orows.append([r["file"], r["description"], r["grain"], f"{int(r['rows']):,}", f"{r['size_mb']:.2f}"])
    s.append(make_table(orows, [58 * mm, 110 * mm, 60 * mm, 22 * mm, W - 250 * mm], font=7.5))
    s.append(Spacer(1, 6))
    s.append(Paragraph("Reproducibility: run <b>python prepare_data.py</b> then <b>python scripts/build_data_docs.py</b>. "
                       "All thresholds (duration limits, coordinate box, origin-destination minimum, sample size, random seed) "
                       "are constants at the top of the first script. Raw files are never modified.", body))
    s.append(Spacer(1, 4))
    s.append(Paragraph("Disclosure: the preparation pipeline was written with the assistance of an AI tool (Claude, Anthropic); "
                       "the team reviewed, ran and is able to explain every step.", small))

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(12 * mm, 6 * mm, "G-14 Divvy Mobility Analytics | DSC327 Final Lab Project | Data preparation report")
        canvas.drawRightString(landscape(A4)[0] - 12 * mm, 6 * mm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print("wrote", pdf_path, "and", docs / "G14_Data_Dictionary_and_Cleaning_Log.xlsx")


if __name__ == "__main__":
    main()
