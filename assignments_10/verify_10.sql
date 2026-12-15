
-- Week 10: Verification Queries

-- Query 1: Find weather dates that have not been enriched.
SELECT
    wr.date
FROM weather_raw AS wr
LEFT JOIN weather_enriched AS we
    ON wr.date = we.date
WHERE we.date IS NULL
ORDER BY wr.date;

-- Before result:
-- weather_raw: 367 rows
-- First date: 2023-01-01
-- Last date: 2026-12-02

-- After result:
-- Success. No rows returned-


-- Query 2: Count good and not-good running days.
SELECT
    good_for_running,
    COUNT(*) AS day_count
FROM weather_enriched
GROUP BY good_for_running
ORDER BY good_for_running;

---Results:
-- After:
-- good_for_running | days
-- false            | 204
-- true             | 163




--How did the result of Query 1 change between the two runs? What does that tell you about the incremental processing in Step 1?

-- Query 1 initially returned 367 dates because none of the raw weather
-- records had matching records in weather_enriched.
-- After running the transformation pipeline, Query 1 returned 0 rows.
-- This shows that all 367 records were successfully enriched and that
-- incremental processing can identify records that still need processing.
--
-- Query 2 returned 204 false days and 163 true days.
-- The total is 367 days.
-- The good-day count of 163 matches the count printed by the Python
-- code in Step 5, so the results are consistent.

-- Strong vs. weak llm_summary evaluation:
-- A strong llm_summary is specific to the day's weather conditions
-- and gives a clear, practical running recommendation.
-- A weak llm_summary is vague, does not mention relevant weather
-- conditions, or does not provide useful guidance.