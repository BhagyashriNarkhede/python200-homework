
# Week 11: Cloud ETL Capstone
# Video link: https://youtu.be/8-yG4B7N9v0

import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from prefect import task, flow

from weather_model import WeatherClassifier


# Load environment variables from the repository root .env file.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env")


# API and database configuration.
API_URL = "https://archive-api.open-meteo.com/v1/archive"

#Morrisville, North Carolina
LATITUDE = 35.8235
LONGITUDE = -78.8256

START_DATE = "2023-01-01"
END_DATE = "2023-12-31"

WEATHER_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

# Location of the trained Week 4 classifier.
MODEL_PATH = BASE_DIR / "models" / "weather_classifier.pkl"


# Step 1: Extract weather data from Open-Meteo

@task(retries=2, retry_delay_seconds=10)
def extract():
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(WEATHER_VARIABLES),
        "timezone": "America/New_York",
    }

    response = requests.get(API_URL, params=params, timeout=30)

    # Raise an exception if the API request fails.
    response.raise_for_status()

    data = response.json()
    daily = data["daily"]

    # Convert the column-based response into row dictionaries.
    records = []

    for i in range(len(daily["time"])):
        record = {
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i],
        }

        records.append(record)

    print(f"Successfully extracted {len(records)} weather records.")

    return records


# Step 2: Load raw weather data into Supabase

@task(retries=2, retry_delay_seconds=5)
def load_raw(records):
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")

    if not supabase_url or not supabase_key:
        raise ValueError("Supabase credentials are missing!")

    supabase = create_client(supabase_url, supabase_key)

    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    rows_upserted = len(response.data)

    print(f"Successfully upserted {rows_upserted} raw weather records.")

    return rows_upserted


# Step 3: Transform raw records using ML and OpenAI

@task
def transform(records):
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")

    if not supabase_url or not supabase_key:
        raise ValueError("Supabase credentials are missing!")

    supabase = create_client(supabase_url, supabase_key)

    # Find dates that have already been enriched.
    existing_response = (
        supabase.table("weather_enriched")
        .select("date")
        .execute()
    )

    existing_dates = {
        row["date"] for row in existing_response.data
    }

    # Process only records that have not been enriched.
    new_records = [
        record for record in records
        if record["date"] not in existing_dates
    ]

    print(f"Total raw records: {len(records)}")
    print(f"Already enriched: {len(existing_dates)}")
    print(f"New records to process: {len(new_records)}")

    if not new_records:
        print("No new records require enrichment.")
        return []

    # Load the trained Week 4 classifier.
    classifier = WeatherClassifier(str(MODEL_PATH))

    predictions = classifier.predict(new_records)

    # Connect to OpenAI.
    openai_client = None

    try:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing!")

        openai_client = OpenAI(api_key=api_key)

    except Exception as error:
        print(f"OpenAI connection unavailable: {error}")

    enrichment_records = []

    for index, (record, prediction) in enumerate(
        zip(new_records, predictions), start=1
    ):
        good_for_running = prediction.label == "good"

        # Generate a one-sentence weather recommendation.
        try:
            if openai_client is None:
                raise ValueError("OpenAI client is unavailable.")

            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful weather assistant. "
                            "Write exactly one practical sentence "
                            "recommending whether the weather is "
                            "suitable for running. Use the supplied "
                            "weather conditions and classification."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Date: {record['date']}. "
                            f"Maximum temperature: "
                            f"{record['temperature_2m_max']}°C. "
                            f"Minimum temperature: "
                            f"{record['temperature_2m_min']}°C. "
                            f"Precipitation: "
                            f"{record['precipitation_sum']} mm. "
                            f"Maximum wind speed: "
                            f"{record['wind_speed_10m_max']} km/h. "
                            f"Classifier says good for running: "
                            f"{good_for_running}."
                        ),
                    },
                ],
            )

            llm_summary = response.choices[0].message.content.strip()

            if not llm_summary:
                llm_summary = "Weather summary unavailable."

        except Exception as error:
            print(f"LLM unavailable for {record['date']}: {error}")
            llm_summary = "Weather summary unavailable."

        enrichment_records.append(
            {
                "date": record["date"],
                "good_for_running": good_for_running,
                "confidence": round(prediction.probability, 4),
                "llm_summary": llm_summary,
            }
        )

        # Display progress every 50 records.
        if index % 50 == 0:
            print(
                f"Processed {index} of {len(new_records)} records."
            )

    print(
        f"Transformation completed: "
        f"{len(enrichment_records)} records enriched."
    )

    return enrichment_records

# Step 4: Load enriched records into Supabase

@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records):
    # Do not try to load an empty list
    if not enrichment_records:
        print("No enrichment records to load.")
        return 0

    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")

    if not supabase_url or not supabase_key:
        raise ValueError("Supabase credentials are missing!")

    supabase = create_client(supabase_url, supabase_key)

    response = (
        supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )

    rows_upserted = len(response.data)

    print(
        f"Successfully upserted {rows_upserted} "
        "enriched weather records."
    )

    return rows_upserted

# Step 5: Create the main ETL flow

@flow(log_prints=True)
def weather_etl_pipeline():

    print("Starting Weather ETL Pipeline...")

    # Step 1: Extract weather data
    raw_records = extract()

    # Step 2: Load raw weather data
    load_raw(raw_records)

    # Step 3: Transform and enrich weather data
    enrichment_records = transform(raw_records)

    # Step 4: Load enriched weather data
    load_enriched(enrichment_records)

    print("Weather ETL Pipeline completed successfully!")


if __name__ == "__main__":
    weather_etl_pipeline()