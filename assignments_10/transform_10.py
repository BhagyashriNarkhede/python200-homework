

## video link: https://youtu.be/onKfcKS9l4o
    
import os
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client
from weather_model import WeatherClassifier
from openai import OpenAI
from prefect import task, flow

# Step 1: Incremental Read
load_dotenv()
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

response = supabase.table("weather_raw").select("*").execute()
raw_rows = response.data

@task
def read_records():
    return raw_rows
    #enriched_response = supabase.table("weather_enriched").select("date").execute()
    #already_done = {row["date"] for row in enriched_response.data}
    #return [row for row in raw_rows if row["date"] not in already_done]
    #to_classify = [row for row in raw_rows if row["date"] not in already_done]

#print(f"Total raw records: {len(raw_rows)}")
##print(f"Already enriched: {len(already_done)}")
#print(f"Will process this run: {len(to_classify)}")

# Step 2: ML Transform

model_folder = Path(__file__).parent / "models"
model_path = model_folder / "weather_classifier.pkl"

classifier = WeatherClassifier(model_path)
""" predictions = classifier.predict(to_classify)

# Build enrichment records
enrichment_records = []

for row, prediction in zip(to_classify, predictions):
    enrichment_records.append({
        "date":             row["date"],
        "good_for_running": prediction.label == "good",
        "confidence":       round(prediction.probability, 4),
        # llm_summary will be added in the next lesson
}) """

@task
def classify(records):
    predictions = classifier.predict(records)
    return [
        {
            "date":             row["date"],
            "good_for_running": pred.label == "good",
            "confidence":       round(pred.probability, 4),
            "llm_summary":      None,
        }
        for row, pred in zip(records, predictions)
    ]

# Print prediction summary
""" good_days = sum(
    1 for p in predictions
    if p.label is True or str(p.label).lower() == "true"
)

if predictions:
    confidences = [p.probability for p in predictions]
    min_confidence = min(confidences)
    max_confidence = max(confidences)

    print(f"\nPredictions generated: {len(predictions)}")
    print(f"Days classified as good for running: {good_days}")
    print(
        f"Confidence range: {min_confidence:.2%} - {max_confidence:.2%}"
    )
else:
    print("\nNo records required processing.")
 """
 
 
# Step 3: LLM Transform
SYSTEM_PROMPT = (
    "You are writing a one-sentence running recommendation for a daily weather summary app. "
    "You will receive weather conditions for a single day and a machine learning prediction "
    "about whether the day is good for running. "
    "Write exactly one sentence — direct, practical, and specific to the conditions. "
    "Do not use bullet points, headers, or phrases like 'Based on the data'."
)

@task
def enrich(enrichment_records, raw_records):
    by_date = {r["date"]: r for r in raw_records}
    for record in enrichment_records:
        raw = by_date[record["date"]]
        prediction_text = "good for running" if record["good_for_running"] else "not ideal for running"
        user_message = (
            f"Date: {raw['date']}\n"
            f"High: {raw['temperature_2m_max']}°C, Low: {raw['temperature_2m_min']}°C\n"
            f"Precipitation: {raw['precipitation_sum']} mm\n"
            f"Max wind speed: {raw['wind_speed_10m_max']} km/h\n"
            f"Model prediction: {prediction_text} (confidence: {record['confidence']:.0%})"
        )
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=100,
            )
            record["llm_summary"] = response.choices[0].message.content.strip() or "Recommendation unavailable."
        except Exception as e:
            print(f"API error on {record['date']}: {e}")
            record["llm_summary"] = "Recommendation unavailable."
    return enrichment_records

""" def make_user_message(row, good_for_running, confidence):
    prediction_text = "good for running" if good_for_running else "not ideal for running"
    return (
        f"Date: {row['date']}\n"
        f"High: {row['temperature_2m_max']}°C, Low: {row['temperature_2m_min']}°C\n"
        f"Precipitation: {row['precipitation_sum']} mm\n"
        f"Max wind speed: {row['wind_speed_10m_max']} km/h\n"
        f"Model prediction: {prediction_text} (confidence: {confidence:.0%})"
    )
    
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# raw_rows is the original list of dicts from weather_raw
# enrichment_records is the list from the ML step, indexed in the same order

for i, record in enumerate(enrichment_records):
    raw_row = to_classify[i]
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": make_user_message(
                    raw_row, record["good_for_running"], record["confidence"]
                )},
            ],
            max_tokens=100,
        )
        summary = response.choices[0].message.content.strip()
        record["llm_summary"] = summary or "Recommendation unavailable."
    except Exception as e:
        print(f"  API error on {record['date']}: {e}")
        record["llm_summary"] = "Recommendation unavailable."
    
    if (i + 1) % 50 == 0:
        print(f"\nEnriched {i + 1} / {len(enrichment_records)} records...")
        
print(f"\nCompleted LLM enrichment for {len(enrichment_records)} records.") """

# Step 4: Load
@task
def load(enrichment_records):
    result = supabase.table("weather_enriched").upsert(enrichment_records, on_conflict="date").execute()
    return len(result.data)

""" db_response = (
    supabase.table("weather_enriched").upsert(enrichment_records, on_conflict="date").execute()
)
print(f"\nUpserted {len(db_response.data)} rows into weather_enriched") """

# Step 5: Verify
check = supabase.table("weather_enriched").select("*").limit(5).execute()
print(f"\nTotal enriched rows: {len(check.data)}")
print("Sample rows:")
for row in check.data:
    print(f"{row['date']} | good={row['good_for_running']} | conf={row['confidence']:.2f}")
    print(f"  {row['llm_summary']}")
    print()

# Count how many were classified as good
good_count = (
    supabase.table("weather_enriched")
    .select("date", count="exact")
    .eq("good_for_running", True)
    .execute()
)
print(f"Good-for-running days in weather_enriched: {good_count.count}")

# Step 7: Orchestrate with Prefect
@flow(log_prints=True)
def double_transform_flow():
    records = read_records()
    if not records:
        print("Nothing to do — all records already enriched.")
        return

    print(f"Processing {len(records)} new records")
    enrichment_records = classify(records)
    enrichment_records = enrich(enrichment_records, records)
    count = load(enrichment_records)
    print(f"Loaded {count} enriched records")


if __name__ == "__main__":
    double_transform_flow()



# Step 8: Reflection
# My ML classifier was trained using weather data from Morrisville, NC.
# If I use weather data from a different city, I do not expect the predictions
# to be equally accurate because different cities can have different weather
# patterns, so the model may need to be trained with data from that city.

# The LLM recommendations are additive because they use the classifier's
# prediction and weather features to explain the results; the LLM does not
# change or override the classifier's prediction.

# If I processed 50,000 records, my main concerns would be API cost and
# processing time. I would address this by processing records in batches,
# limiting unnecessary API requests, and monitoring usage and costs.
