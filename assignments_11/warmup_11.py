
# Part 1: Prefect Concepts

# Question 1:
# @flow defines the overall workflow and coordinates the tasks that need to run in a specific order.

# @task defines an individual unit of work within a flow. Tasks provide features such as logging, retries, and tracking execution status.

# A simple Celsius-to-Fahrenheit conversion helper does not need the @task decorator because it is a pure in-memory
# calculation with no external operations or side effects.
# It can remain a regular Python function.



# Question 2:
# Configure the task to retry up to 3 times, waiting 30 seconds between retry attempts.

#@task(retries=3, retry_delay_seconds=30)


# Question 3:

# I would open the Prefect UI and go to the Flow Runs page.
# I would select the failed flow run and inspect its task run details and logs.
# I would check the error message and traceback for the Transform task to understand why it failed. 
# I would also verify that Extract and Load_raw completed successfully.
# Load_enriched did not run because the Transform task failed and the workflow could not continue to that downstream task.

#Production Patterns

# Part 2: Production Patterns

# Question 1:
# raise_for_status() checks whether an API request was successful.
# If the API returns an error such as HTTP 500, it raises an exception and stops the task from continuing normally.
# This prevents the next tasks from using bad or missing data.
# If we only print an error message, the program may continue running even though the API request failed. This could cause problems in the tasks that run afterward.


# Question 2:
# I would use upsert with on_conflict="date" because it checks whether a record for that date already exists.
# If it exists, the existing record is updated. If it does not exist, a new record is added.
# This is helpful if the pipeline stops halfway through and I need to run it again. It prevents duplicate records.
# With a regular insert, the pipeline could create duplicates or fail because the date already exists.


# Question 3:
#
# from prefect import task, get_run_logger
#
# @task
# def load_enriched(enrichment_records: list[dict]) -> None:
#     logger = get_run_logger()
#     logger.info(
#         f"Successfully upserted {len(enrichment_records)} enrichment records."
#     )

# This task uses the Prefect logger to report how many enrichment records were upserted. This helps me monitor the pipeline and see what happened during the run.


# Question 4:
# Incremental processing checks which records still need to be processed, instead of processing everything again.
# If I remove this check, the ML model and LLM will process all 365 records every time I run the pipeline.
# This would take more time and could increase API usage and costs.
# It could also replace existing summaries with new results.
# Incremental processing helps the pipeline run faster, avoid unnecessary work, and keep the data consistent.
