
# Part 1: ML vs. LLM in Pipelines
# ML/LLM Question 1

# The ML classifier produces a binary prediction of "good" or "skip" based on weather features. It uses patterns learned from previously labeled weather data.
# The LLM produces a one-sentence recommendation in natural language based on the weather information and ML prediction.Each tool has a different purpose. The ML model is designed to make consistent predictions, while the LLM understands context and generates human-readable explanations.
# If we swapped them, the LLM might produce inconsistent predictions, and the ML model would not be able to generate meaningful natural-language recommendations because it was trained to predict specific labels, not write sentences.

#Question 2
# 1. Converting a date string like "2023-07-04" to day-of-week:. I would use Python code because Python can easily find the day of the week from a date.

# 2. Classifying a job posting as entry-level, mid-level, or senior based on freeform text: I would use an LLM because it can read the job description and understand the meaning of the words.

# 3. Predicting customer churn using 15 numeric features
# and a labeled training dataset: I would use a trained ML model because it can learn from old customer data and make predictions.

# 4. Changing different city names like "NYC" and "New York City" to one common name:
# I would use Python code with a dictionary because I can save the correct city names and their short forms.

# 5. Adding all the numbers in a revenue column:
# I would use Python code because Python can easily add numbers together.

# ------------------------------------------------------------
# Question 3
# ------------------------------------------------------------

# Incremental processing means processing only new records
# instead of processing all records again.
# It is important because we do not need to process the same weather data many times.
# If we process all 365 records every time, it will take more time and use more LLM API calls.
# This will also increase the cost.
# It may also update records that were already processed.
# Incremental processing saves time and money and helps us keep our data correct.

#--Prmpt Design---
#Q1
# Alternative system prompt:
# This prompt asks the LLM to write exactly two sentences.

TWO_SENTENCE_SYSTEM_PROMPT = """
You are a helpful weather recommendation assistant.

Read the weather information and write exactly two sentences.

The first sentence should say if the day is good for running
or if running should be skipped.

The second sentence should explain why, using the weather
information.
"""
# Validation change:
# Update the validation logic to expect exactly two sentences instead of one.
# Verify that sentence 1 contains a valid prediction label (GOOD or SKIP)
# and that sentence 2 contains a non-empty explanation/reasoning.

# Question 2

import time


def call_with_retry(client, messages, max_retries=3):
    """
    Call the OpenAI API.
    If the call fails, try again up to 3 times.
    Wait 2 seconds between attempts.
    """

    for attempt in range(max_retries + 1):

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages
            )

            return response

        except Exception as error:
            print(f"API call failed: {error}")

            if attempt < max_retries:
                print("Trying again in 2 seconds...")
                time.sleep(2)
            else:
                print("Sorry, all attempts failed.")

    return None


# When would I use this in a production pipeline?
#
# I would use this function when my program calls an
# outside service like the OpenAI API.
#
# Sometimes the API may fail because of internet problems
# or too many requests.
# This function tries again instead of stopping immediately.
#
# If all attempts fail, it returns None.
# This helps the program handle the problem safely.
