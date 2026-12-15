-- Query 1: Verify raw weather data

SELECT
    COUNT(*) AS total_rows,
    MAX(loaded_at) AS most_recent_loaded_at
FROM weather_raw;

-- Result:
-- total_rows: 367
-- most_recent_loaded_at: 2026-12-02 13:39:04.341862+00

-- Query 2: Verify enriched weather data

SELECT
    COUNT(*) AS total_rows,
    MAX(enriched_at) AS most_recent_enriched_at,
    ROUND(
        (
            SELECT COUNT(*)
            FROM weather_enriched
            WHERE good_for_running = TRUE
        ) * 100.0 / NULLIF(COUNT(*), 0),
        1
    ) AS good_running_percentage
FROM weather_enriched;

-- Result:
-- total_rows: 367
-- most_recent_enriched_at: 2026-12-13 21:34:36.287776+00
-- good_running_percentage: 44.4


-- Final Reflection:
--
-- The latest loaded_at time is December 2, 2026, and the latest enriched_at time is December 13, 2026.
-- These times did not change when I ran the pipeline on December 14 because the records were already in the tables.
-- The pipeline found that all 365 weather dates were already enriched, so it skipped them instead of processing them again.
-- This shows that incremental processing is working correctly and helps avoid doing the same work again.
-- The results show that 44.4% of the days were good for running.
-- This is based on the 2023 weather data for Morrisville,North Carolina, and the predictions made by my weather model.