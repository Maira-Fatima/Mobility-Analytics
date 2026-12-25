# Cleaning log (every decision and its justification)

**1. [Ingestion] all files**  
- Issue: 24 monthly ZIP archives, each with one CSV (plus macOS resource-fork entries)  
- Rows affected: 11,413,562 (100.0% of rows)  
- Action: Read the single CSV in each archive; ignored __MACOSX entries; ran ZIP integrity test  
- Why: Archive metadata is not data; integrity test confirms that no member is corrupt (corrupt members found: 0).

**2. [Validation] schema**  
- Issue: Column names and order compared with the 13-attribute Divvy schema in all 24 files  
- Rows affected: 0 (0.0% of rows)  
- Action: All files passed; pipeline stops if any file deviates  
- Why: A uniform schema allows safe row-wise union of the monthly files.

**3. [Validation] coverage**  
- Issue: Months with absent or incomplete data: none  
- Rows affected: 0 (0.0% of rows)  
- Action: Not imputed or interpolated; flagged as coverage gap in the quality report and on dashboard time axes  
- Why: Inventing trips would misrepresent demand; the gap is disclosed instead.

**4. [Formatting] started_at, ended_at**  
- Issue: Files from June 2024 use fractional seconds (e.g. 12:30:27.037); earlier files use whole seconds  
- Rows affected: 9,719,320 (85.157% of rows)  
- Action: Parsed with ISO-8601 parser and truncated to whole seconds  
- Why: A single timestamp resolution keeps durations, hours and duplicates comparable across months.

**5. [Formatting] started_at, ended_at**  
- Issue: Timestamps that could not be parsed  
- Rows affected: 0 (0.0% of rows)  
- Action: None found; rows would have been rejected  
- Why: Unparseable times cannot be placed on any time axis.

**6. [Consistency] month assignment**  
- Issue: Later files are cut by end time, so they contain trips that started in the previous month  
- Rows affected: 2,340 (0.021% of rows)  
- Action: Month, week, day and hour are derived from started_at, not from the file name  
- Why: Assigning by start time gives one consistent definition of 'trips in a month'.

**7. [Duplicates] ride_id**  
- Issue: The same ride_id occurs in two consecutive monthly files (May and June 2024 boundary)  
- Rows affected: 211 (0.002% of rows)  
- Action: Kept one copy (the later file's), removed the other; duplicates per file: {"202405": 211}  
- Why: ride_id is the unique trip key; counting a trip twice would inflate volumes.

**8. [Consistency] rideable_type, member_casual**  
- Issue: Values validated against the allowed domains {classic_bike, electric_bike, electric_scooter} and {member, casual}  
- Rows affected: 0 (0.0% of rows)  
- Action: Lower-cased and trimmed; no values outside the allowed domains were found  
- Why: Controlled vocabularies are required for consistent colour semantics and filters.

**9. [Consistency] rideable_type**  
- Issue: A third vehicle type, electric_scooter, is recorded only in: 2024-08, 2024-09  
- Rows affected: 144,337 (1.265% of rows)  
- Action: Kept as its own category (not merged into electric_bike); every 'electric' share in this project means electric bikes only  
- Why: Scooters are a different vehicle class; merging them would distort the bike-type mix and make the affected month incomparable with the others.

**10. [Consistency] station names and ids**  
- Issue: Leading/trailing or repeated spaces in station text fields  
- Rows affected: 47,398 (0.415% of rows)  
- Action: Trimmed and collapsed whitespace  
- Why: Prevents the same station appearing under visually identical but different labels.

**11. [Consistency] start_station_name, end_station_name**  
- Issue: 138 station ids carry more than one name; 1668 names carry more than one id (2,033 raw name spellings in total)  
- Rows affected: 91,668 (0.803% of rows)  
- Action: Replaced each name by the most frequent name for its station id; ids are retained unchanged. Result: 1,966 canonical station names  
- Why: Stations are renamed or re-keyed over two years; one canonical label per id avoids splitting demand across aliases.

**12. [Missing values] start_station_name / start_station_id**  
- Issue: Missing start station (electric bike: 2,190,952; classic bike: 0; scooter: 67,649)  
- Rows affected: 2,258,601 (19.789% of rows)  
- Action: Retained for all non-station analysis; flagged with has_start_station; excluded from station rankings, map, clustering  
- Why: Missingness is concentrated on dockless vehicles (electric bikes and scooters), so deleting rows would bias vehicle-type and rider comparisons.

**13. [Missing values] end_station_name / end_station_id**  
- Issue: Missing end station (electric bike: 2,264,459; classic bike: 13,079; scooter: 70,340)  
- Rows affected: 2,347,878 (20.571% of rows)  
- Action: Retained; flagged with has_end_station; excluded from origin-destination analysis  
- Why: Same reasoning as for start stations.

**14. [Missing values] end_lat, end_lng**  
- Issue: Missing end coordinates  
- Rows affected: 12,767 (0.112% of rows)  
- Action: Left empty (no imputation); end_coord_status = 'missing'; distance_km left empty  
- Why: Coordinates cannot be inferred reliably; the proposal commits to no imputation.

**15. [Outliers / invalid] end_lat, end_lng**  
- Issue: End coordinates outside the Greater Chicago box (lat 41.6-42.1, lng -88.0 to -87.4), e.g. latitude 16 or 88  
- Rows affected: 122 (0.001% of rows)  
- Action: Set to empty; end_coord_status = 'out_of_area_removed'; trip itself retained  
- Why: Impossible positions would distort maps and distances, but the rest of the trip record remains valid.

**16. [Outliers / invalid] start_lat, start_lng**  
- Issue: Start coordinates outside the Greater Chicago box  
- Rows affected: 0 (0.0% of rows)  
- Action: Would be set to empty; none found  
- Why: Same reasoning as end coordinates.

**17. [Outliers / invalid] duration_min**  
- Issue: End time not after start time (zero or negative duration)  
- Rows affected: 752 (0.007% of rows)  
- Action: Retained for volume counts; duration_flag = 'non_positive'; excluded from all duration statistics  
- Why: Timestamp error makes the duration meaningless, but the start time still locates the trip.

**18. [Outliers / invalid] duration_min**  
- Issue: Trips shorter than 1 minute  
- Rows affected: 277,427 (2.431% of rows)  
- Action: Retained for volume counts; duration_flag = 'under_1_min'; excluded from duration statistics  
- Why: Typical of false starts and immediate re-docking; they would drag average durations down.

**19. [Outliers / invalid] duration_min**  
- Issue: Trips longer than 24 hours  
- Rows affected: 13,138 (0.115% of rows)  
- Action: Retained for volume counts; duration_flag = 'over_24_h'; excluded from duration statistics  
- Why: Typical of unreturned or lost bikes; a handful would dominate means and compress every histogram.

**20. [Outliers / invalid] duration_min**  
- Issue: Trips with a valid duration (1 to 1440 min) = core duration analysis set  
- Rows affected: 11,122,034 (97.448% of rows)  
- Action: valid_duration = True  
- Why: Documented, threshold-based rule; thresholds are constants at the top of the script.

**21. [Outliers / invalid] distance_km**  
- Issue: Straight-line start-to-end distance above 20 km  
- Rows affected: 1,464 (0.013% of rows)  
- Action: Retained; informational only  
- Why: Plausible for a few long rides within the Chicago area; not an error.

**22. [Transformation] derived time fields**  
- Issue: Created start_date, year, month, year_month, week_start, weekday, weekday_num, hour, is_weekend, season, day_part  
- Rows affected: 11,413,351 (100.0% of rows)  
- Action: Derived from started_at (as recorded; assumed Chicago local time)  
- Why: Needed for the temporal, calendar-heatmap and seasonal views. Timestamps carry no time-zone marker.

**23. [Transformation] duration_min, duration_flag, valid_duration**  
- Issue: Computed trip duration in minutes (ended_at - started_at) and quality flags  
- Rows affected: 11,413,351 (100.0% of rows)  
- Action: Rounded to 0.01 min  
- Why: Basis of every duration chart and KPI.

**24. [Transformation] distance_km**  
- Issue: Great-circle (haversine) distance between start and end coordinates  
- Rows affected: 11,400,502 (99.887% of rows)  
- Action: Computed only where both coordinates are valid; not a route distance  
- Why: Provides a numeric spatial variable for correlation and scatter views.

**25. [Transformation] round_trip**  
- Issue: Start and end at the same station  
- Rows affected: 419,548 (3.676% of rows)  
- Action: Boolean flag  
- Why: Separates leisure loops from point-to-point trips.

**26. [Joining] monthly files + station dimension**  
- Issue: 24 monthly files combined into one table; station profile table (coordinates, activity, shares) joined by canonical station name  
- Rows affected: 11,413,351 (100.0% of rows)  
- Action: Union of monthly files; station coordinates = mean of valid start/end coordinates observed at the station  
- Why: Single source of truth for the notebook, dashboard and report.

**27. [Aggregation] analysis cubes**  
- Issue: Pre-aggregated cubes: date x hour x rider x bike; date x rider x bike x duration band; week x station x role x rider x bike; origin-destination x month x rider  
- Rows affected: 11,413,351 (100.0% of rows)  
- Action: Origin-destination pairs kept if total trips >= 30 (45,276 of 264,280 pairs). Station views use weekly resolution.  
- Why: Keeps the dashboard responsive and the repository small without changing any totals shown at system level.

