
#video link:-
#  https://youtu.be/FJTr_WoSJnE



import os
import requests

from dotenv import load_dotenv
from supabase import create_client


# --- Configuration ---

# Load existing .env file from repository root
load_dotenv("../.env")

# Morrisville, North Carolina
LATITUDE = 35.8235
LONGITUDE = -78.8256

# Open-Meteo historical weather API
API_URL = "https://archive-api.open-meteo.com/v1/archive"

START_DATE = "2023-01-01"
END_DATE = "2023-12-31"

WEATHER_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max"
]


# --- Step 1: Extract ---

def extract_weather_data():
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(WEATHER_VARIABLES),
        "timezone": "America/New_York"
    }

    response = requests.get(API_URL, params=params)

    # Check for API errors
    response.raise_for_status()

    # Convert response to Python dictionary
    data = response.json()

    # Print response summary
    print("Weather data extracted successfully!")
    print("Location:", data["latitude"], data["longitude"])
    print("Daily variables:", list(data["daily"].keys()))
    print("Number of dates:", len(data["daily"]["time"]))

    return data




# --- Step 2: Transform ---

def transform_weather_data(data):
    daily = data["daily"]

    records = []

    for i in range(len(daily["time"])):
        record = {
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i]
        }

        records.append(record)

    # Print first and last records
    print("First record:")
    print(records[0])

    print("Last record:")
    print(records[-1])

    # A full year of 2023 has 365 days.
    # We expect 365 records.
    # If the number differs, some dates may be missing
    # from the API response.

    print("Total records transformed:", len(records))

    return records


# --- Supabase Connection ---

def get_supabase_client():
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")

    if not supabase_url or not supabase_key:
        raise ValueError("Supabase credentials are missing!")

    return create_client(supabase_url, supabase_key)


# --- Step 3: Load ---

# Idempotency check:
# I ran the pipeline a second time and the total row count
# remained 367. This confirms that upsert prevents duplicate
# records when the pipeline runs multiple times.

def load_weather_data(supabase, records):
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    rows_upserted = len(response.data)

    print(f"Successfully upserted {rows_upserted} weather records.")

    return rows_upserted

# --- Step 4: Verify ---

def verify_weather_data(supabase):
    # Check total number of rows
    count_response = (
        supabase.table("weather_raw")
        .select("date", count="exact")
        .execute()
    )
    print("Total rows:", count_response.count)

    # Check earliest date
    earliest = (
        supabase.table("weather_raw")
        .select("date")
        .order("date")
        .limit(1)
        .execute()
    )

    # Check latest date
    latest = (
        supabase.table("weather_raw")
        .select("date")
        .order("date", desc=True)
        .limit(1)
        .execute()
    )

    print("Earliest date:", earliest.data[0]["date"])
    print("Latest date:", latest.data[0]["date"])

    # Check July 4, 2023
    july_fourth = (
        supabase.table("weather_raw")
        .select("*")
        .eq("date", "2023-07-04")
        .execute()
    )

    print("July 4, 2023 record:", july_fourth.data)

# --- Step 4: Verify ---

def verify_weather_data(supabase):
    # Check total number of rows
    count_response = (
        supabase.table("weather_raw")
        .select("date", count="exact")
        .execute()
    )
    print("Total rows:", count_response.count)

    # Check earliest date
    earliest = (
        supabase.table("weather_raw")
        .select("date")
        .order("date")
        .limit(1)
        .execute()
    )

    # Check latest date
    latest = (
        supabase.table("weather_raw")
        .select("date")
        .order("date", desc=True)
        .limit(1)
        .execute()
    )

    print("Earliest date:", earliest.data[0]["date"])
    print("Latest date:", latest.data[0]["date"])

    # Check July 4, 2023
    july_fourth = (
        supabase.table("weather_raw")
        .select("*")
        .eq("date", "2023-07-04")
        .execute()
    )

    print("July 4, 2023 record:", july_fourth.data)

if __name__ == "__main__":
    # Extract
    weather_data = extract_weather_data()

    # Transform

    records = transform_weather_data(weather_data)

    # Connect to Supabase
    supabase = get_supabase_client()

    # Load
    load_weather_data(supabase, records)

    verify_weather_data(supabase)

