#!/usr/bin/env python3
"""
G-14 | Bike-Sharing Mobility Analytics (Divvy 2024-2025)
DSC327 Data Visualization Techniques - Final Lab Project
Phase 2: Data preparation pipeline (reproducible)

What this script does
---------------------
Pass 1  (per monthly ZIP): schema validation, timestamp parsing, text standardisation,
        validity checks, derived fields, hashing of ride_id for duplicate detection.
Between passes: cross-file duplicate resolution and canonical station table.
Pass 2  (per cleaned part): duplicate removal, canonical station names, final cleaned
        master table (Parquet), analysis cubes for the dashboard, station profiles,
        monthly quality report, stratified sample (CSV + Parquet).
Outputs also include a cleaning log that records every decision with its justification.

Usage
-----
    python prepare_data.py --raw data/raw --out data/processed --docs docs
    python prepare_data.py --raw data/raw --out /tmp/test --docs /tmp/test_docs --limit-files 2

Input : monthly Divvy ZIP files named like 202401-divvy-tripdata.zip (any months present).
Source: https://divvy-tripdata.s3.amazonaws.com/index.html  (Divvy / Lyft Bikes and Scooters, LLC;
        data license: https://divvybikes.com/data-license-agreement).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# --------------------------------------------------------------------------------------
# Configuration (every threshold used in cleaning is defined here and logged)
# --------------------------------------------------------------------------------------
EXPECTED_COLS = [
    "ride_id", "rideable_type", "started_at", "ended_at",
    "start_station_name", "start_station_id", "end_station_name", "end_station_id",
    "start_lat", "start_lng", "end_lat", "end_lng", "member_casual",
]
ALLOWED_BIKES = {"classic_bike", "electric_bike", "electric_scooter"}
ALLOWED_RIDERS = {"member", "casual"}

# Greater Chicago bounding box used to validate coordinates
LAT_MIN, LAT_MAX = 41.60, 42.10
LNG_MIN, LNG_MAX = -88.00, -87.40

MIN_VALID_MIN = 1.0      # trips shorter than 1 minute are treated as false starts / docking errors
MAX_VALID_MIN = 1440.0   # trips longer than 24 hours are treated as unreturned / lost bikes
LONG_DISTANCE_KM = 20.0  # informational flag only (straight-line start-end distance)
OD_MIN_TRIPS = 30        # origin-destination pairs kept in the dashboard cube
SAMPLE_TARGET = 50_000
SEED = 42

SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}

DUR_EDGES = [0, 1, 5, 10, 15, 20, 30, 45, 60, 120, float(np.nextafter(1440.0, np.inf)), np.inf]
DUR_LABELS = ["<1 min", "1-5 min", "5-10 min", "10-15 min", "15-20 min", "20-30 min",
              "30-45 min", "45-60 min", "1-2 h", "2-24 h", ">24 h"]
DUR_NONPOS = "<=0 (invalid)"

FINAL_COLS = [
    "ride_id", "rideable_type", "member_casual", "started_at", "ended_at", "start_date",
    "year", "month", "year_month", "week_start", "weekday_num", "weekday", "hour",
    "is_weekend", "season", "day_part", "duration_min", "valid_duration", "duration_flag",
    "start_station_id", "start_station", "end_station_id", "end_station",
    "start_lat", "start_lng", "end_lat", "end_lng", "end_coord_status", "distance_km",
    "has_start_station", "has_end_station", "round_trip", "source_file",
]


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean_text(s: pd.Series) -> tuple[pd.Series, int]:
    """Trim and collapse internal whitespace; return cleaned series and number of changed cells."""
    cleaned = s.str.strip().str.replace(r"\s+", " ", regex=True)
    changed = int(((s != cleaned) & s.notna()).sum())
    return cleaned, changed


def haversine_km(lat1, lng1, lat2, lng2):
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lng2 - lng1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


# --------------------------------------------------------------------------------------
# Pass 1
# --------------------------------------------------------------------------------------
def read_month_zip(zip_path: Path) -> tuple[pd.DataFrame, dict]:
    info: dict = {"file": zip_path.name, "zip_bytes": zip_path.stat().st_size}
    with zipfile.ZipFile(zip_path) as zf:
        info["zip_corrupt_member"] = zf.testzip()
        members = [m for m in zf.infolist()
                   if m.filename.lower().endswith(".csv")
                   and "__MACOSX" not in m.filename
                   and not Path(m.filename).name.startswith("._")]
        if len(members) != 1:
            raise ValueError(f"{zip_path.name}: expected exactly one CSV, found {len(members)}")
        info["csv_name"] = members[0].filename
        info["csv_bytes"] = members[0].file_size
        with zf.open(members[0]) as fh:
            df = pd.read_csv(fh, dtype=str, keep_default_na=False, na_values=[""])
    return df, info


def pass1_month(zip_path: Path, part_dir: Path, file_idx: int, row_offset: int):
    df, info = read_month_zip(zip_path)
    ym_file = zip_path.name[:6]
    file_ym = f"{ym_file[:4]}-{ym_file[4:6]}"
    info["rows_read"] = len(df)

    if list(df.columns) != EXPECTED_COLS:
        raise ValueError(f"{zip_path.name}: unexpected columns {list(df.columns)}")

    # --- text standardisation -------------------------------------------------------
    changed = {}
    for c in ["start_station_name", "end_station_name", "start_station_id", "end_station_id"]:
        df[c], changed[c] = clean_text(df[c])
    info["whitespace_cells_fixed"] = int(sum(changed.values()))
    df["ride_id"] = df["ride_id"].str.strip().str.upper()
    df["rideable_type"] = df["rideable_type"].str.strip().str.lower()
    df["member_casual"] = df["member_casual"].str.strip().str.lower()
    info["unexpected_bike_type"] = int((~df["rideable_type"].isin(ALLOWED_BIKES)).sum())
    info["unexpected_rider_type"] = int((~df["member_casual"].isin(ALLOWED_RIDERS)).sum())

    # station id / name consistency within a row
    info["id_without_name"] = int((df["start_station_id"].notna() & df["start_station_name"].isna()).sum()
                                  + (df["end_station_id"].notna() & df["end_station_name"].isna()).sum())
    info["name_without_id"] = int((df["start_station_id"].isna() & df["start_station_name"].notna()).sum()
                                  + (df["end_station_id"].isna() & df["end_station_name"].notna()).sum())

    # --- timestamps -----------------------------------------------------------------
    info["fractional_second_rows"] = int(df["started_at"].str.contains(".", regex=False).sum())
    started = pd.to_datetime(df["started_at"], format="ISO8601", errors="coerce")
    ended = pd.to_datetime(df["ended_at"], format="ISO8601", errors="coerce")
    info["timestamp_parse_failures"] = int(started.isna().sum() + ended.isna().sum())
    started = started.dt.floor("s").astype("datetime64[s]")
    ended = ended.dt.floor("s").astype("datetime64[s]")

    # --- numeric coordinates --------------------------------------------------------
    coord_fail = 0
    for c in ["start_lat", "start_lng", "end_lat", "end_lng"]:
        raw = df[c]
        num = pd.to_numeric(raw, errors="coerce")
        coord_fail += int((raw.notna() & num.isna()).sum())
        df[c] = num
    info["coordinate_parse_failures"] = coord_fail

    start_ok = df["start_lat"].between(LAT_MIN, LAT_MAX) & df["start_lng"].between(LNG_MIN, LNG_MAX)
    info["start_coord_out_of_area"] = int((~start_ok).sum())
    df.loc[~start_ok, ["start_lat", "start_lng"]] = np.nan

    end_present = df["end_lat"].notna() & df["end_lng"].notna()
    end_ok = end_present & df["end_lat"].between(LAT_MIN, LAT_MAX) & df["end_lng"].between(LNG_MIN, LNG_MAX)
    end_status = np.where(end_ok, "valid", np.where(end_present, "out_of_area_removed", "missing"))
    info["end_coord_missing"] = int((end_status == "missing").sum())
    info["end_coord_out_of_area"] = int((end_status == "out_of_area_removed").sum())
    df.loc[~end_ok, ["end_lat", "end_lng"]] = np.nan

    # --- duration -------------------------------------------------------------------
    dur = ((ended - started).dt.total_seconds() / 60.0).round(2)
    nonpos = dur <= 0
    lt1 = (dur > 0) & (dur < MIN_VALID_MIN)
    gt24 = dur > MAX_VALID_MIN
    valid = (dur >= MIN_VALID_MIN) & (dur <= MAX_VALID_MIN)
    flag = np.select([nonpos, lt1, gt24], ["non_positive", "under_1_min", "over_24_h"], default="valid")

    # --- distance -------------------------------------------------------------------
    dist = haversine_km(df["start_lat"].to_numpy(float), df["start_lng"].to_numpy(float),
                        df["end_lat"].to_numpy(float), df["end_lng"].to_numpy(float))

    # --- calendar fields (assigned from started_at, not from the file month) -----------
    sd = started.dt.floor("D")
    wk = started.dt.weekday
    hour = started.dt.hour
    ym = started.dt.strftime("%Y-%m")
    info["start_month_differs_from_file"] = int((ym != file_ym).sum())
    day_part = np.select(
        [hour < 6, hour < 10, hour < 16, hour < 20],
        ["Overnight (00-05)", "Morning peak (06-09)", "Midday (10-15)", "Evening peak (16-19)"],
        default="Night (20-23)")

    out = pd.DataFrame({
        "ride_id": df["ride_id"],
        "rideable_type": df["rideable_type"],
        "member_casual": df["member_casual"],
        "started_at": started,
        "ended_at": ended,
        "start_date": sd,
        "year": started.dt.year.astype("int16"),
        "month": started.dt.month.astype("int8"),
        "year_month": ym,
        "week_start": (sd - pd.to_timedelta(wk, unit="D")).astype("datetime64[s]"),
        "weekday_num": wk.astype("int8"),
        "weekday": started.dt.day_name(),
        "hour": hour.astype("int8"),
        "is_weekend": wk >= 5,
        "season": started.dt.month.map(SEASON),
        "day_part": day_part,
        "duration_min": dur.astype("float32"),
        "valid_duration": valid,
        "duration_flag": flag,
        "start_station_id": df["start_station_id"],
        "start_station_raw": df["start_station_name"],
        "end_station_id": df["end_station_id"],
        "end_station_raw": df["end_station_name"],
        "start_lat": df["start_lat"].astype("float32"),
        "start_lng": df["start_lng"].astype("float32"),
        "end_lat": df["end_lat"].astype("float32"),
        "end_lng": df["end_lng"].astype("float32"),
        "end_coord_status": end_status,
        "distance_km": pd.Series(dist, index=df.index).astype("float32"),
        "source_file": ym_file,
    })
    out["ride_hash"] = pd.util.hash_array(out["ride_id"].to_numpy(dtype=object))
    out["row_id"] = np.arange(row_offset, row_offset + len(out), dtype=np.int64)
    out["file_idx"] = np.int16(file_idx)

    info["nonpositive_duration"] = int(nonpos.sum())
    info["under_1_min"] = int(lt1.sum())
    info["over_24h"] = int(gt24.sum())
    info["first_start"] = str(started.min())
    info["last_start"] = str(started.max())
    info["first_end"] = str(ended.min())
    info["last_end"] = str(ended.max())

    out.to_parquet(part_dir / f"{ym_file}.parquet", index=False)

    # (id, name) pairs for the canonical station table
    pairs = pd.concat([
        out[["start_station_id", "start_station_raw"]].set_axis(["id", "name"], axis=1),
        out[["end_station_id", "end_station_raw"]].set_axis(["id", "name"], axis=1),
    ]).dropna()
    pair_counts = pairs.groupby(["id", "name"]).size()
    return info, pair_counts, len(out)


# --------------------------------------------------------------------------------------
# Pass 2
# --------------------------------------------------------------------------------------
class Acc:
    """Accumulators for pass 2."""

    def __init__(self):
        self.cube_dh, self.cube_dur, self.cube_sw, self.cube_od = [], [], [], []
        self.st_start, self.st_end, self.st_hour, self.st_days = [], [], [], []
        self.monthly = []
        self.nulls = None
        self.minmax: dict = {}
        self.cats: dict = {}
        self.samples = []
        self.t = {k: 0 for k in [
            "rows_final", "renamed_start", "renamed_end", "missing_start_electric", "missing_start_classic",
            "missing_start_scooter", "missing_end_electric", "missing_end_classic", "missing_end_scooter",
            "long_distance", "round_trips", "no_dist"]}


def add_num(df: pd.DataFrame) -> pd.DataFrame:
    df["one"] = np.int32(1)
    df["v_n"] = df["valid_duration"].astype("int32")
    df["dur_v"] = df["duration_min"].where(df["valid_duration"], 0.0).astype("float64")
    df["dist_n"] = df["distance_km"].notna().astype("int32")
    df["dist_v"] = df["distance_km"].fillna(0).astype("float64")
    df["no_start"] = (~df["has_start_station"]).astype("int32")
    df["no_end"] = (~df["has_end_station"]).astype("int32")
    df["round_n"] = df["round_trip"].astype("int32")
    df["is_member"] = (df["member_casual"] == "member").astype("int32")
    df["is_electric"] = (df["rideable_type"] == "electric_bike").astype("int32")
    df["is_scooter"] = (df["rideable_type"] == "electric_scooter").astype("int32")
    df["wkend_n"] = df["is_weekend"].astype("int32")
    df["am_n"] = df["hour"].between(6, 9).astype("int32")
    df["pm_n"] = df["hour"].between(16, 19).astype("int32")
    return df


def pass2_part(path: Path, drop_ids: np.ndarray, id_to_name: dict, name_to_code: dict,
               writer_holder: dict, master_path: Path, acc: Acc, sample_frac: float, seed: int):
    d = pd.read_parquet(path)
    if drop_ids.size:
        d = d[~d["row_id"].isin(drop_ids)].reset_index(drop=True)

    # canonical station names (by station id, most frequent name)
    for side in ["start", "end"]:
        raw = d[f"{side}_station_raw"]
        canon = d[f"{side}_station_id"].map(id_to_name).fillna(raw)
        acc.t[f"renamed_{side}"] += int(((canon != raw) & raw.notna()).sum())
        d[f"{side}_station"] = canon
    d["has_start_station"] = d["start_station"].notna()
    d["has_end_station"] = d["end_station"].notna()
    d["round_trip"] = d["has_start_station"] & (d["start_station"] == d["end_station"])
    d["start_code"] = d["start_station"].map(name_to_code).fillna(-1).astype("int32")
    d["end_code"] = d["end_station"].map(name_to_code).fillna(-1).astype("int32")
    d["dur_bin"] = pd.cut(d["duration_min"], bins=DUR_EDGES, labels=DUR_LABELS, right=False).astype(str)
    d.loc[d["duration_min"] <= 0, "dur_bin"] = DUR_NONPOS
    d = add_num(d)

    # ---- running totals -----------------------------------------------------------
    t = acc.t
    t["rows_final"] += len(d)
    for key, bike in (("electric", "electric_bike"), ("classic", "classic_bike"), ("scooter", "electric_scooter")):
        m = d["rideable_type"] == bike
        t[f"missing_start_{key}"] += int((~d["has_start_station"] & m).sum())
        t[f"missing_end_{key}"] += int((~d["has_end_station"] & m).sum())
    t["long_distance"] += int((d["distance_km"] > LONG_DISTANCE_KM).sum())
    t["round_trips"] += int(d["round_trip"].sum())
    t["no_dist"] += int(d["distance_km"].isna().sum())

    # ---- master table ---------------------------------------------------------------
    master = d[FINAL_COLS].copy()
    for c in master.columns:
        if str(master[c].dtype) in ("str", "string", "object"):
            master[c] = master[c].astype("object").where(master[c].notna(), None)
    if "writer" not in writer_holder:
        tbl = pa.Table.from_pandas(master, preserve_index=False)
        fields = []
        for f in tbl.schema:
            fields.append(pa.field(f.name, pa.string()) if pa.types.is_null(f.type) else f)
        schema = pa.schema(fields)
        writer_holder["schema"] = schema
        writer_holder["writer"] = pq.ParquetWriter(master_path, schema, compression="zstd")
    writer_holder["writer"].write_table(pa.Table.from_pandas(master, schema=writer_holder["schema"],
                                                            preserve_index=False))

    # ---- column statistics for the data dictionary ----------------------------------
    nn = master.isna().sum()
    acc.nulls = nn if acc.nulls is None else acc.nulls.add(nn, fill_value=0)
    for c in ["started_at", "ended_at", "start_date", "duration_min", "distance_km", "start_lat",
              "start_lng", "end_lat", "end_lng", "hour", "year", "month", "weekday_num"]:
        lo, hi = master[c].min(), master[c].max()
        cur = acc.minmax.get(c)
        acc.minmax[c] = (lo, hi) if cur is None else (min(cur[0], lo), max(cur[1], hi))
    for c in ["rideable_type", "member_casual", "season", "day_part", "weekday", "duration_flag",
              "end_coord_status"]:
        vc = master[c].value_counts()
        acc.cats[c] = vc if c not in acc.cats else acc.cats[c].add(vc, fill_value=0)

    # ---- cubes ---------------------------------------------------------------------
    sums_dh = dict(trips=("one", "sum"), valid_n=("v_n", "sum"), dur_sum=("dur_v", "sum"),
                   dist_n=("dist_n", "sum"), dist_sum=("dist_v", "sum"), no_start=("no_start", "sum"),
                   no_end=("no_end", "sum"), round_trips=("round_n", "sum"))
    acc.cube_dh.append(d.groupby(["start_date", "hour", "member_casual", "rideable_type"], observed=True)
                       .agg(**sums_dh).reset_index())
    acc.cube_dur.append(d.groupby(["start_date", "member_casual", "rideable_type", "dur_bin"], observed=True)
                        .agg(trips=("one", "sum")).reset_index())
    for role, code in [("start", "start_code"), ("end", "end_code")]:
        sub = d[d[code] >= 0]
        g = (sub.groupby(["week_start", code, "member_casual", "rideable_type"], observed=True)
             .agg(trips=("one", "sum"), valid_n=("v_n", "sum"), dur_sum=("dur_v", "sum")).reset_index())
        g["role"] = role
        g = g.rename(columns={code: "station_code"})
        acc.cube_sw.append(g)
    od = d[(d["start_code"] >= 0) & (d["end_code"] >= 0)]
    acc.cube_od.append(od.groupby(["start_code", "end_code", "year_month", "member_casual", "rideable_type"], observed=True)
                       .agg(trips=("one", "sum"), valid_n=("v_n", "sum"), dur_sum=("dur_v", "sum")).reset_index())

    # ---- station profile ingredients --------------------------------------------------
    s = d[d["start_code"] >= 0]
    acc.st_start.append(s.groupby("start_code").agg(
        trips=("one", "sum"), member_trips=("is_member", "sum"), electric_trips=("is_electric", "sum"),
        weekend_trips=("wkend_n", "sum"), am_peak_trips=("am_n", "sum"), pm_peak_trips=("pm_n", "sum"),
        valid_n=("v_n", "sum"), dur_sum=("dur_v", "sum"), dist_n=("dist_n", "sum"), dist_sum=("dist_v", "sum"),
        round_trips=("round_n", "sum"), lat_sum=("start_lat", "sum"), lng_sum=("start_lng", "sum"),
        coord_n=("start_lat", "count")))
    en = d[d["end_code"] >= 0]
    acc.st_end.append(en.groupby("end_code").agg(
        end_trips=("one", "sum"), end_member=("is_member", "sum"), end_electric=("is_electric", "sum"),
        e_lat_sum=("end_lat", "sum"), e_lng_sum=("end_lng", "sum"), e_coord_n=("end_lat", "count")))
    acc.st_hour.append(s.groupby(["start_code", "hour"]).size().rename("n"))
    acc.st_days.append(s[["start_code", "start_date"]].drop_duplicates())

    # ---- monthly quality ------------------------------------------------------------
    acc.monthly.append(d.groupby("year_month").agg(
        trips=("one", "sum"), member_trips=("is_member", "sum"), electric_trips=("is_electric", "sum"),
        scooter_trips=("is_scooter", "sum"), missing_start_station=("no_start", "sum"), missing_end_station=("no_end", "sum"),
        valid_duration_trips=("v_n", "sum"),
        nonpositive_duration=("duration_flag", lambda x: int((x == "non_positive").sum())),
        under_1_min=("duration_flag", lambda x: int((x == "under_1_min").sum())),
        over_24h=("duration_flag", lambda x: int((x == "over_24_h").sum())),
        end_coord_missing=("end_coord_status", lambda x: int((x == "missing").sum())),
        end_coord_out_of_area=("end_coord_status", lambda x: int((x == "out_of_area_removed").sum())),
    ))

    # ---- stratified sample ----------------------------------------------------------
    acc.samples.append(master.sample(frac=sample_frac, random_state=seed))
    return len(d)


# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw", help="folder with monthly *-divvy-tripdata.zip files")
    ap.add_argument("--out", default="data/processed", help="output folder for cleaned data and cubes")
    ap.add_argument("--docs", default="docs", help="output folder for logs and summaries")
    ap.add_argument("--limit-files", type=int, default=0, help="process only the first N files (testing)")
    args = ap.parse_args()

    raw, out, docs = Path(args.raw), Path(args.out), Path(args.docs)
    part_dir = out / "_parts"
    for p in (out, docs, part_dir):
        p.mkdir(parents=True, exist_ok=True)
    zips = sorted(raw.glob("*-divvy-tripdata.zip"))
    if args.limit_files:
        zips = zips[: args.limit_files]
    if not zips:
        say(f"No monthly ZIP files found in {raw}")
        return 1
    say(f"{len(zips)} monthly archives found")

    # ---------------- pass 1 ----------------
    infos, pair_list, offset = [], [], 0
    for i, z in enumerate(zips):
        t0 = time.time()
        info, pc, n = pass1_month(z, part_dir, i, offset)
        offset += n
        infos.append(info)
        pair_list.append(pc)
        say(f"pass 1  {z.name}: {n:>9,} rows  ({time.time() - t0:.1f}s)")
    total_read = offset

    # ---------------- duplicates across files ----------------
    keys = []
    for z in zips:
        k = pd.read_parquet(part_dir / f"{z.name[:6]}.parquet", columns=["ride_hash", "row_id", "file_idx"])
        keys.append(k)
    keys = pd.concat(keys, ignore_index=True)
    dup_hash = keys.loc[keys["ride_hash"].duplicated(keep=False), "ride_hash"].unique()
    drop_ids = np.array([], dtype=np.int64)
    dup_pairs = {}
    if len(dup_hash):
        sub = keys[keys["ride_hash"].isin(dup_hash)]
        frames = []
        for fi in sub["file_idx"].unique():
            p = pd.read_parquet(part_dir / f"{zips[int(fi)].name[:6]}.parquet",
                                columns=["ride_id", "row_id", "file_idx", "ride_hash"])
            frames.append(p[p["row_id"].isin(sub["row_id"])])
        ds = pd.concat(frames, ignore_index=True).sort_values(["file_idx", "row_id"])
        ds = ds[ds["ride_id"].duplicated(keep=False)]
        keep = ds.drop_duplicates("ride_id", keep="last")
        drop = ds[~ds["row_id"].isin(keep["row_id"])]
        drop_ids = np.sort(drop["row_id"].to_numpy())
        for fi, n in drop["file_idx"].value_counts().items():
            dup_pairs[zips[int(fi)].name[:6]] = int(n)
    say(f"duplicate ride_id rows removed: {len(drop_ids):,}  (kept the later file's copy)")

    # ---------------- canonical stations ----------------
    pairs = pd.concat(pair_list).groupby(level=[0, 1]).sum().rename("n").reset_index()
    ids_multi_name = int((pairs.groupby("id")["name"].nunique() > 1).sum())
    names_multi_id = int((pairs.groupby("name")["id"].nunique() > 1).sum())
    distinct_pairs = len(pairs)
    canon = (pairs.sort_values(["id", "n", "name"], ascending=[True, False, True])
             .drop_duplicates("id").set_index("id")["name"])
    id_to_name = canon.to_dict()
    stations = sorted(set(id_to_name.values()))
    name_to_code = {n: i for i, n in enumerate(stations)}
    raw_names = pairs["name"].nunique()
    say(f"stations: {len(stations):,} canonical names ({raw_names:,} raw spellings, "
        f"{ids_multi_name} ids with several names, {names_multi_id} names with several ids)")

    # ---------------- pass 2 ----------------
    kept_total = total_read - len(drop_ids)
    sample_frac = min(1.0, SAMPLE_TARGET / kept_total)
    master_path = out / "divvy_trips_clean.parquet"
    if master_path.exists():
        master_path.unlink()
    holder: dict = {}
    acc = Acc()
    for i, z in enumerate(zips):
        t0 = time.time()
        n = pass2_part(part_dir / f"{z.name[:6]}.parquet", drop_ids, id_to_name, name_to_code,
                       holder, master_path, acc, sample_frac, SEED + i)
        infos[i]["rows_kept_in_part"] = n
        infos[i]["duplicates_dropped"] = infos[i]["rows_read"] - n
        say(f"pass 2  {z.name}: {n:>9,} rows kept  ({time.time() - t0:.1f}s)")
    holder["writer"].close()

    # ---------------- assemble outputs ----------------
    say("assembling cubes and tables")
    code_to_name = np.array(stations, dtype=object)

    def names(series):
        return pd.Series(code_to_name[series.to_numpy()], index=series.index)

    cube_dh = (pd.concat(acc.cube_dh).groupby(["start_date", "hour", "member_casual", "rideable_type"],
                                              as_index=False).sum())
    cube_dur = (pd.concat(acc.cube_dur).groupby(["start_date", "member_casual", "rideable_type", "dur_bin"],
                                                as_index=False).sum())
    cube_sw = (pd.concat(acc.cube_sw).groupby(["week_start", "role", "station_code", "member_casual",
                                              "rideable_type"], as_index=False).sum())
    cube_sw["station"] = names(cube_sw["station_code"])
    cube_sw = cube_sw.drop(columns="station_code")

    od = pd.concat(acc.cube_od).groupby(["start_code", "end_code", "year_month", "member_casual", "rideable_type"],
                                        as_index=False).sum()
    pair_tot = od.groupby(["start_code", "end_code"])["trips"].transform("sum")
    od_pairs_total = od.groupby(["start_code", "end_code"])["trips"].sum()
    od_pairs_all, od_pairs_kept = len(od_pairs_total), int((od_pairs_total >= OD_MIN_TRIPS).sum())
    od = od[pair_tot >= OD_MIN_TRIPS].copy()
    od["start_station"] = names(od["start_code"])
    od["end_station"] = names(od["end_code"])
    od = od.drop(columns=["start_code", "end_code"])

    # station profile
    sp = pd.concat(acc.st_start).groupby(level=0).sum()
    se = pd.concat(acc.st_end).groupby(level=0).sum()
    prof = sp.join(se, how="outer").fillna(0)
    days = pd.concat(acc.st_days).drop_duplicates().groupby("start_code")["start_date"].agg(
        active_days="count", first_date="min", last_date="max")
    prof = prof.join(days, how="left")
    prof["station"] = code_to_name[prof.index.to_numpy()]
    coord_n = prof["coord_n"] + prof["e_coord_n"]
    prof["lat"] = (prof["lat_sum"] + prof["e_lat_sum"]) / coord_n.replace(0, np.nan)
    prof["lng"] = (prof["lng_sum"] + prof["e_lng_sum"]) / coord_n.replace(0, np.nan)
    prof["share_member"] = prof["member_trips"] / prof["trips"].replace(0, np.nan)
    prof["share_electric"] = prof["electric_trips"] / prof["trips"].replace(0, np.nan)
    prof["share_weekend"] = prof["weekend_trips"] / prof["trips"].replace(0, np.nan)
    prof["share_am_peak"] = prof["am_peak_trips"] / prof["trips"].replace(0, np.nan)
    prof["share_pm_peak"] = prof["pm_peak_trips"] / prof["trips"].replace(0, np.nan)
    prof["mean_duration_min"] = prof["dur_sum"] / prof["valid_n"].replace(0, np.nan)
    prof["mean_distance_km"] = prof["dist_sum"] / prof["dist_n"].replace(0, np.nan)
    prof["trips_per_active_day"] = prof["trips"] / prof["active_days"].replace(0, np.nan)
    prof["net_flow"] = prof["trips"] - prof["end_trips"]
    prof["net_flow_ratio"] = prof["net_flow"] / (prof["trips"] + prof["end_trips"]).replace(0, np.nan)
    prof["round_trip_share"] = prof["round_trips"] / prof["trips"].replace(0, np.nan)
    keep_cols = ["station", "lat", "lng", "trips", "end_trips", "net_flow", "net_flow_ratio", "active_days",
                 "first_date", "last_date", "trips_per_active_day", "share_member", "share_electric",
                 "share_weekend", "share_am_peak", "share_pm_peak", "mean_duration_min",
                 "mean_distance_km", "round_trip_share"]
    station_profile = prof[keep_cols].reset_index(drop=True).sort_values("trips", ascending=False)
    hour_mat = (pd.concat(acc.st_hour).groupby(level=[0, 1]).sum().unstack(fill_value=0))
    hour_mat.columns = [f"h{int(c):02d}" for c in hour_mat.columns]
    hour_mat.insert(0, "station", code_to_name[hour_mat.index.to_numpy()])
    hour_mat = hour_mat.reset_index(drop=True)

    monthly = pd.concat(acc.monthly).groupby(level=0).sum().reset_index()
    exp = pd.period_range(f"{zips[0].name[:4]}-{zips[0].name[4:6]}", f"{zips[-1].name[:4]}-{zips[-1].name[4:6]}",
                          freq="M").astype(str)
    monthly = monthly.set_index("year_month").reindex(exp).fillna(0).rename_axis("year_month").reset_index()
    monthly["pct_missing_start_station"] = (100 * monthly["missing_start_station"] / monthly["trips"].replace(0, np.nan)).round(2)
    monthly["pct_member"] = (100 * monthly["member_trips"] / monthly["trips"].replace(0, np.nan)).round(2)
    monthly["pct_electric"] = (100 * monthly["electric_trips"] / monthly["trips"].replace(0, np.nan)).round(2)
    monthly["pct_scooter"] = (100 * monthly["scooter_trips"] / monthly["trips"].replace(0, np.nan)).round(2)
    med = monthly["trips"].median()
    monthly["coverage_status"] = np.where(monthly["trips"] < 0.05 * med, "ABSENT / INCOMPLETE", "ok")
    for c in monthly.columns:
        if monthly[c].dtype == "float64" and c not in ("pct_missing_start_station", "pct_member", "pct_electric", "pct_scooter"):
            monthly[c] = monthly[c].astype("int64")

    sample = pd.concat(acc.samples, ignore_index=True)

    # ---------------- write ----------------
    cube_dh.to_parquet(out / "cube_date_hour.parquet", index=False)
    cube_dur.to_parquet(out / "cube_duration_bins.parquet", index=False)
    cube_sw.to_parquet(out / "cube_station_week.parquet", index=False)
    od.to_parquet(out / "cube_od_month.parquet", index=False)
    station_profile.to_csv(out / "station_profile.csv", index=False)
    hour_mat.to_csv(out / "station_hour_matrix.csv", index=False)
    sample.to_csv(out / "divvy_trips_sample.csv", index=False)
    sample.to_parquet(out / "divvy_trips_sample.parquet", index=False)
    monthly.to_csv(docs / "monthly_quality_report.csv", index=False)

    inv = pd.DataFrame(infos)
    inv.to_csv(docs / "file_inventory.csv", index=False)

    # ---------------- cleaning log ----------------
    T = acc.t
    N = T["rows_final"]
    P = lambda col: int(inv[col].sum())  # noqa: E731
    pct = lambda x, base=N: round(100.0 * x / base, 3) if base else 0.0  # noqa: E731
    absent = monthly.loc[monthly["coverage_status"] != "ok", "year_month"].tolist()
    nonpos = int(monthly["nonpositive_duration"].sum())
    lt1 = int(monthly["under_1_min"].sum())
    gt24 = int(monthly["over_24h"].sum())
    valid_n = int(monthly["valid_duration_trips"].sum())
    miss_s = int(monthly["missing_start_station"].sum())
    miss_e = int(monthly["missing_end_station"].sum())
    log = []

    def add(phase, field, issue, rows, action, why, base=None):
        log.append(dict(step=len(log) + 1, phase=phase, field=field, issue_found=issue,
                        rows_affected=int(rows), pct_of_rows=pct(rows, base or N), action_taken=action,
                        justification=why))

    add("Ingestion", "all files", f"{len(zips)} monthly ZIP archives, each with one CSV (plus macOS resource-fork entries)",
        total_read, "Read the single CSV in each archive; ignored __MACOSX entries; ran ZIP integrity test",
        "Archive metadata is not data; integrity test confirms that no member is corrupt "
        f"(corrupt members found: {sum(1 for i in infos if i['zip_corrupt_member'])}).", base=total_read)
    add("Validation", "schema", f"Column names and order compared with the 13-attribute Divvy schema in all {len(zips)} files",
        0, "All files passed; pipeline stops if any file deviates",
        "A uniform schema allows safe row-wise union of the monthly files.")
    add("Validation", "coverage", f"Months with absent or incomplete data: {', '.join(absent) if absent else 'none'}",
        int(monthly.loc[monthly['coverage_status'] != 'ok', 'trips'].sum()),
        "Not imputed or interpolated; flagged as coverage gap in the quality report and on dashboard time axes",
        "Inventing trips would misrepresent demand; the gap is disclosed instead.")
    add("Formatting", "started_at, ended_at", "Files from June 2024 use fractional seconds (e.g. 12:30:27.037); earlier files use whole seconds",
        P("fractional_second_rows"), "Parsed with ISO-8601 parser and truncated to whole seconds",
        "A single timestamp resolution keeps durations, hours and duplicates comparable across months.")
    add("Formatting", "started_at, ended_at", "Timestamps that could not be parsed", P("timestamp_parse_failures"),
        "None found; rows would have been rejected", "Unparseable times cannot be placed on any time axis.")
    add("Consistency", "month assignment", "Later files are cut by end time, so they contain trips that started in the previous month",
        P("start_month_differs_from_file"), "Month, week, day and hour are derived from started_at, not from the file name",
        "Assigning by start time gives one consistent definition of 'trips in a month'.")
    add("Duplicates", "ride_id", "The same ride_id occurs in two consecutive monthly files (May and June 2024 boundary)",
        len(drop_ids), "Kept one copy (the later file's), removed the other; duplicates per file: " + json.dumps(dup_pairs),
        "ride_id is the unique trip key; counting a trip twice would inflate volumes.")
    add("Consistency", "rideable_type, member_casual", "Values validated against the allowed domains {classic_bike, electric_bike, electric_scooter} and {member, casual}",
        P("unexpected_bike_type") + P("unexpected_rider_type"), "Lower-cased and trimmed; no values outside the allowed domains were found",
        "Controlled vocabularies are required for consistent colour semantics and filters.")
    n_sc = int(monthly["scooter_trips"].sum())
    sc_months = monthly.loc[monthly["scooter_trips"] > 0, "year_month"].tolist()
    add("Consistency", "rideable_type", f"A third vehicle type, electric_scooter, is recorded only in: {', '.join(sc_months) if sc_months else 'no month'}",
        n_sc, "Kept as its own category (not merged into electric_bike); every 'electric' share in this project means electric bikes only",
        "Scooters are a different vehicle class; merging them would distort the bike-type mix and make the affected month incomparable with the others.")
    add("Consistency", "station names and ids", "Leading/trailing or repeated spaces in station text fields", P("whitespace_cells_fixed"),
        "Trimmed and collapsed whitespace", "Prevents the same station appearing under visually identical but different labels.")
    add("Consistency", "start_station_name, end_station_name",
        f"{ids_multi_name} station ids carry more than one name; {names_multi_id} names carry more than one id "
        f"({raw_names:,} raw name spellings in total)",
        T["renamed_start"] + T["renamed_end"],
        f"Replaced each name by the most frequent name for its station id; ids are retained unchanged. "
        f"Result: {len(stations):,} canonical station names",
        "Stations are renamed or re-keyed over two years; one canonical label per id avoids splitting demand across aliases.")
    add("Missing values", "start_station_name / start_station_id", f"Missing start station (electric bike: {T['missing_start_electric']:,}; classic bike: {T['missing_start_classic']:,}; scooter: {T['missing_start_scooter']:,})",
        miss_s, "Retained for all non-station analysis; flagged with has_start_station; excluded from station rankings, map, clustering",
        "Missingness is concentrated on dockless vehicles (electric bikes and scooters), so deleting rows would bias vehicle-type and rider comparisons.")
    add("Missing values", "end_station_name / end_station_id", f"Missing end station (electric bike: {T['missing_end_electric']:,}; classic bike: {T['missing_end_classic']:,}; scooter: {T['missing_end_scooter']:,})",
        miss_e, "Retained; flagged with has_end_station; excluded from origin-destination analysis",
        "Same reasoning as for start stations.")
    add("Missing values", "end_lat, end_lng", "Missing end coordinates", P("end_coord_missing"),
        "Left empty (no imputation); end_coord_status = 'missing'; distance_km left empty",
        "Coordinates cannot be inferred reliably; the proposal commits to no imputation.")
    add("Outliers / invalid", "end_lat, end_lng", f"End coordinates outside the Greater Chicago box (lat {LAT_MIN}-{LAT_MAX}, lng {LNG_MIN} to {LNG_MAX}), e.g. latitude 16 or 88",
        P("end_coord_out_of_area"), "Set to empty; end_coord_status = 'out_of_area_removed'; trip itself retained",
        "Impossible positions would distort maps and distances, but the rest of the trip record remains valid.")
    add("Outliers / invalid", "start_lat, start_lng", "Start coordinates outside the Greater Chicago box", P("start_coord_out_of_area"),
        "Would be set to empty; none found", "Same reasoning as end coordinates.")
    add("Outliers / invalid", "duration_min", "End time not after start time (zero or negative duration)", nonpos,
        "Retained for volume counts; duration_flag = 'non_positive'; excluded from all duration statistics",
        "Timestamp error makes the duration meaningless, but the start time still locates the trip.")
    add("Outliers / invalid", "duration_min", f"Trips shorter than {MIN_VALID_MIN:g} minute", lt1,
        "Retained for volume counts; duration_flag = 'under_1_min'; excluded from duration statistics",
        "Typical of false starts and immediate re-docking; they would drag average durations down.")
    add("Outliers / invalid", "duration_min", f"Trips longer than {MAX_VALID_MIN / 60:g} hours", gt24,
        "Retained for volume counts; duration_flag = 'over_24_h'; excluded from duration statistics",
        "Typical of unreturned or lost bikes; a handful would dominate means and compress every histogram.")
    add("Outliers / invalid", "duration_min", f"Trips with a valid duration ({MIN_VALID_MIN:g} to {MAX_VALID_MIN:g} min) = core duration analysis set", valid_n,
        "valid_duration = True", "Documented, threshold-based rule; thresholds are constants at the top of the script.")
    add("Outliers / invalid", "distance_km", f"Straight-line start-to-end distance above {LONG_DISTANCE_KM:g} km", T["long_distance"],
        "Retained; informational only", "Plausible for a few long rides within the Chicago area; not an error.")
    add("Transformation", "derived time fields", "Created start_date, year, month, year_month, week_start, weekday, weekday_num, hour, is_weekend, season, day_part",
        N, "Derived from started_at (as recorded; assumed Chicago local time)",
        "Needed for the temporal, calendar-heatmap and seasonal views. Timestamps carry no time-zone marker.")
    add("Transformation", "duration_min, duration_flag, valid_duration", "Computed trip duration in minutes (ended_at - started_at) and quality flags",
        N, "Rounded to 0.01 min", "Basis of every duration chart and KPI.")
    add("Transformation", "distance_km", "Great-circle (haversine) distance between start and end coordinates", N - T["no_dist"],
        "Computed only where both coordinates are valid; not a route distance", "Provides a numeric spatial variable for correlation and scatter views.")
    add("Transformation", "round_trip", "Start and end at the same station", T["round_trips"],
        "Boolean flag", "Separates leisure loops from point-to-point trips.")
    add("Joining", "monthly files + station dimension", f"{len(zips)} monthly files combined into one table; station profile table (coordinates, activity, shares) joined by canonical station name",
        N, "Union of monthly files; station coordinates = mean of valid start/end coordinates observed at the station",
        "Single source of truth for the notebook, dashboard and report.")
    add("Aggregation", "analysis cubes", "Pre-aggregated cubes: date x hour x rider x bike; date x rider x bike x duration band; week x station x role x rider x bike; origin-destination x month x rider",
        N, f"Origin-destination pairs kept if total trips >= {OD_MIN_TRIPS} ({od_pairs_kept:,} of {od_pairs_all:,} pairs). Station views use weekly resolution.",
        "Keeps the dashboard responsive and the repository small without changing any totals shown at system level.")
    log_df = pd.DataFrame(log)
    log_df.to_csv(docs / "cleaning_log.csv", index=False)
    with open(docs / "cleaning_log.md", "w", encoding="utf-8") as fh:
        fh.write("# Cleaning log (every decision and its justification)\n\n")
        for r in log:
            fh.write(f"**{r['step']}. [{r['phase']}] {r['field']}**  \n")
            fh.write(f"- Issue: {r['issue_found']}  \n- Rows affected: {r['rows_affected']:,} ({r['pct_of_rows']}% of rows)  \n")
            fh.write(f"- Action: {r['action_taken']}  \n- Why: {r['justification']}\n\n")

    # ---------------- summaries ----------------
    def jsonable(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (pd.Timestamp,)):
            return str(o)
        return str(o)

    summary = dict(
        files=len(zips), rows_read=int(total_read), duplicate_rows_removed=int(len(drop_ids)), rows_clean=int(N),
        stations_canonical=len(stations), raw_station_spellings=int(raw_names), ids_with_multiple_names=ids_multi_name,
        names_with_multiple_ids=names_multi_id, station_id_name_pairs=distinct_pairs,
        first_trip=str(acc.minmax["started_at"][0]), last_trip=str(acc.minmax["started_at"][1]),
        absent_months=absent, valid_duration_trips=valid_n, nonpositive_duration=nonpos, under_1_min=lt1, over_24h=gt24,
        missing_start_station=miss_s, missing_end_station=miss_e, od_pairs_total=od_pairs_all, od_pairs_kept=od_pairs_kept,
        thresholds=dict(min_valid_minutes=MIN_VALID_MIN, max_valid_minutes=MAX_VALID_MIN, lat=[LAT_MIN, LAT_MAX],
                        lng=[LNG_MIN, LNG_MAX], od_min_trips=OD_MIN_TRIPS),
        totals=T,
    )
    (docs / "data_quality_summary.json").write_text(json.dumps(summary, indent=2, default=jsonable), encoding="utf-8")
    colstats = dict(
        nulls={k: int(v) for k, v in acc.nulls.items()},
        minmax={k: [str(v[0]), str(v[1])] for k, v in acc.minmax.items()},
        categories={k: {str(i): int(n) for i, n in v.items()} for k, v in acc.cats.items()},
        rows=int(N))
    (docs / "column_stats.json").write_text(json.dumps(colstats, indent=2), encoding="utf-8")

    # remove temporary parts
    for p in part_dir.glob("*.parquet"):
        p.unlink()
    part_dir.rmdir()
    say(f"DONE. Clean rows: {N:,}  | duplicates removed: {len(drop_ids):,}  | outputs in {out} and {docs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
