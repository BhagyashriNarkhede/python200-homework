# --- Supabase Connection ---

# Q1
# supabase-py needs two pieces of information:
# 1. Supabase Project URL
# 2. Supabase API key.

# We can find them in the Supabase dashboard under Project Settings -> API.

# We should never hardcode these credentials because they are sensitive information.
# If we upload them to GitHub, other people might access our database.
# Instead, we store them in a .env file and load them using environment variables.


# Q2
import os
from dotenv import load_dotenv
from supabase import create_client


def get_client():
    # Load the existing .env file from the repository root
    load_dotenv("../.env")

    # Get credentials from environment variables
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")

    # Check if credentials are missing
    if not supabase_url or not supabase_key:
        raise ValueError("Missing Supabase URL or API key!")

    # Create Supabase client
    supabase = create_client(supabase_url, supabase_key)

    return supabase

#testQ2

    # Q3
# RLS stands for Row Level Security.
# It is a security feature in Supabase that controls
# which rows users can read, insert, update, or delete.

# We disabled RLS on our tables for this course to make it easier to practice inserting and reading data.

# In a real-world application, we should keep RLS enabled when working with private user information, such as customer records or personal account information.
# This helps prevent users from accessing data
# that does not belong to them.


# --- supabase-py CRUD ---

# Q1
from datetime import date


def insert_test_record(supabase):
    today = date.today().isoformat()

    record = {
        "date": today,
        "temperature_2m_max": 18.5,
        "temperature_2m_min": 7.2,
        "precipitation_sum": 2.4,
        "wind_speed_10m_max": 15.0
    }

    response = supabase.table("weather_raw").insert(record).execute()

    print("Test record inserted successfully!")
    print(response.data)


# If we run this function twice on the same day,
# it will cause a duplicate key error because date
# is the primary key in our table.
#
# To make it safe to run multiple times, we can use
# upsert() instead of insert(). Upsert updates the
# existing row if the date already exists.


# Q2
def get_records_by_date_range(supabase, start, end):
    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .execute()
    )

    return response.data

if __name__ == "__main__":
    # Connect to Supabase
    supabase = get_client()

    # Test Q1
    # insert_test_record(supabase)

    # Test Q2
    records = get_records_by_date_range(
        supabase,
        "2026-12-01",
        "2026-12-01"
    )

    print("Records found:")
    print(records)


    # Q3
# Insert adds a new row to the table.
# If a row with the same primary key already exists,insert causes an error.

# Upsert adds a new row if it does not exist.
# If a row with the same primary key exists, upsert updates the existing row.

# Example:
# I use insert when adding a completely new weather record.
# I use upsert when loading daily weather data because the same date might already exist in the database.


def safe_upsert(supabase, records):
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    print(f"Rows affected: {len(response.data)}")

# Test Q3 - Safe upsert
test_records = [
    {
        "date": "2026-12-02",
        "temperature_2m_max": 20.5,
        "temperature_2m_min": 10.2,
        "precipitation_sum": 1.5,
        "wind_speed_10m_max": 12.0
    }
]

safe_upsert(supabase, test_records)

# --- Idempotency ---

# Q1
# Idempotency means running the same operation multiple times produces the same result as running it once.

# It is important in a data pipeline because scripts can fail and need to be restarted.

# For example, if a pipeline inserts 100 weather records and crashes after inserting 50 records, running it again might create duplicate records.
# Using upsert instead of insert helps prevent duplicates because existing records are updated instead of creating duplicate rows.