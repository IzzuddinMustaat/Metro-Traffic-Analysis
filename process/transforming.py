
# ============================================================
# CSC4600 PAIR ASSIGNMENT
# TASK 2.2: DATA TRANSFORMATION
# Metro Interstate Traffic Volume
# ============================================================

#the data save at metro_traffic_transformed.csv


import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler

# ------------------------------------------------------------
# 1. LOAD CLEANED DATASET
# ------------------------------------------------------------

INPUT_PATH = "outputs/metro_traffic_cleaned.csv"#use the cleaned data that have been saved in metro_traffic_cleaned.csv
OUTPUT_PATH = "outputs/metro_traffic_transformed.csv"#new file to save the transformed dataset

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(
        "Cleaned dataset not found. Run data_cleaning.py first."
    )

df = pd.read_csv(INPUT_PATH)

print("========== ORIGINAL CLEANED DATA ==========")
print("Dataset shape:", df.shape)
print(df.head())

# ------------------------------------------------------------
# 2. CONVERT DATA TYPES
# ------------------------------------------------------------

print("\n========== DATA TYPE CONVERSION ==========")

df["date_time"] = pd.to_datetime(df["date_time"])

print("date_time converted to:", df["date_time"].dtype)

# ------------------------------------------------------------
# 3. CREATE DERIVED ATTRIBUTES
# ------------------------------------------------------------

print("\n========== CREATING DERIVED ATTRIBUTES ==========")

# Extract hour from date_time
df["hour"] = df["date_time"].dt.hour

# Extract day of the week
# Monday = 0, Sunday = 6
df["day_of_week"] = df["date_time"].dt.dayofweek

# Extract month
df["month"] = df["date_time"].dt.month

# Create weekend indicator
# 1 = Weekend, 0 = Weekday
df["is_weekend"] = (
    df["day_of_week"].isin([5, 6]).astype(int)
)

print("Created attributes:")
print("- hour")
print("- day_of_week")
print("- month")
print("- is_weekend")

# ------------------------------------------------------------
# 4. ENCODE CATEGORICAL ATTRIBUTES
# ------------------------------------------------------------

print("\n========== CATEGORICAL ENCODING ==========")

categorical_columns = ["holiday", "weather_main"]

# Convert categorical values into one-hot encoded columns
df = pd.get_dummies(
    df,
    columns=categorical_columns,
    prefix=categorical_columns,
    dtype=int
)

print("One-hot encoding completed.")
print("Encoded columns:", categorical_columns)

# weather_description is retained as a readable text
# attribute because it provides detailed descriptions
# that overlap with weather_main.

# ------------------------------------------------------------
# 5. SCALE NUMERICAL ATTRIBUTES
# ------------------------------------------------------------

print("\n========== NUMERICAL SCALING ==========")

numeric_columns = [
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "traffic_volume"
]

# Create scaled versions without overwriting original values
scaler = MinMaxScaler()

scaled_values = scaler.fit_transform(df[numeric_columns])

for index, column in enumerate(numeric_columns):
    df[column + "_scaled"] = scaled_values[:, index]

print("Min-Max scaling completed.")

for column in numeric_columns:
    print(f"{column} -> {column}_scaled")

# ------------------------------------------------------------
# 6. DISCRETISATION / BINNING
# ------------------------------------------------------------

print("\n========== TRAFFIC VOLUME DISCRETISATION ==========")

# Divide traffic volume into three groups
df["traffic_level"] = pd.qcut(
    df["traffic_volume"],
    q=3,
    labels=["Low", "Medium", "High"],
    duplicates="drop"
)

print("Traffic volume divided into categories:")
print(df["traffic_level"].value_counts().sort_index())

# ------------------------------------------------------------
# 7. DISPLAY TRANSFORMED DATASET
# ------------------------------------------------------------

print("\n========== TRANSFORMED DATASET ==========")

print("Original cleaned dataset attributes:", 
      pd.read_csv(INPUT_PATH).shape[1])

print("Transformed dataset attributes:", df.shape[1])

print("\nTransformed dataset preview:")
print(df.head())

print("\nUpdated data types:")
print(df.dtypes)

# ------------------------------------------------------------
# 8. SAVE TRANSFORMED DATASET
# ------------------------------------------------------------

os.makedirs("outputs", exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)

print("\n========================================")
print("TASK 2.2 COMPLETED")
print("Transformed dataset saved successfully!")
print("Location:", OUTPUT_PATH)
print("========================================")
