-- Query 1: Total rows and date range
SELECT
    COUNT(*) AS total_rows,
    MIN(date) AS earliest_date,
    MAX(date) AS latest_date
FROM weather_raw;

-- Query 2: Find rows with missing weather values
SELECT COUNT(*) AS rows_with_missing_weather
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;

   -- Query 1 Results:
-- Total rows: 367
-- Earliest date: 2023-01-01
-- Latest date: 2026-12-02

-- Query 2 Results:
-- Rows with missing weather values: 0


-- Final verification:
-- The SQL results match the Python verification results.
-- The total row count is 367, including 365 weather records
-- from 2023 and 2 additional warmup test records.
-- The latest date is 2026-12-02 because of the warmup
-- test data.
-- There are 0 rows with missing weather values.