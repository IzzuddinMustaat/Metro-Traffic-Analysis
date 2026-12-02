import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# ============================================================
# TASK 2.1: DATA CLEANING
# ============================================================


DATA_PATH = "dataset/Metro_Interstate_Traffic_Volume.csv"
df = pd.read_csv(DATA_PATH)

print("\n========================================")
print("TASK 2.1: DATA CLEANING")
print("========================================")

# Keep a copy of the original dataset for comparison
raw_df = df.copy()

print("\nOriginal dataset shape:", raw_df.shape)

# ------------------------------------------------------------
# 1. HANDLE MISSING VALUES
# ------------------------------------------------------------

print("\n========== MISSING VALUES BEFORE CLEANING ==========")
print(df.isnull().sum())

# Convert holiday missing values to "None".
# A missing holiday value means that no holiday is recorded.
if "holiday" in df.columns:
    df["holiday"] = df["holiday"].fillna("None")

# Fill missing numerical values using the median.
# The median is less affected by extreme values than the mean.
numeric_columns = [
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "traffic_volume"
]

for column in numeric_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

        if df[column].isnull().sum() > 0:
            median_value = df[column].median()
            df[column] = df[column].fillna(median_value)
            print(f"{column}: Missing values filled with median ({median_value})")

# Fill missing weather categories using the mode.
categorical_columns = ["weather_main", "weather_description"]

for column in categorical_columns:
    if column in df.columns:
        if df[column].isnull().sum() > 0:
            mode_values = df[column].mode()

            if len(mode_values) > 0:
                df[column] = df[column].fillna(mode_values[0])
                print(f"{column}: Missing values filled with mode ({mode_values[0]})")
            else:
                df[column] = df[column].fillna("Unknown")

# Convert date_time into datetime format
if "date_time" in df.columns:
    df["date_time"] = pd.to_datetime(
        df["date_time"],
        errors="coerce"
    )

    # Rows without a valid date cannot be used for time analysis.
    invalid_dates = df["date_time"].isnull().sum()

    if invalid_dates > 0:
        print("Rows removed due to invalid/missing dates:", invalid_dates)
        df = df.dropna(subset=["date_time"])


# ------------------------------------------------------------
# 2. REMOVE DUPLICATE RECORDS
# ------------------------------------------------------------
print("\n========== DUPLICATE RECORDS ==========")

duplicates_before = df.duplicated().sum()

print("Duplicate records found:", duplicates_before)

df = df.drop_duplicates()

print("Duplicate records removed:", duplicates_before - df.duplicated().sum())

# ------------------------------------------------------------
# 3. FIX INCONSISTENT FORMATS
# ------------------------------------------------------------

print("\n========== FIXING DATA FORMATS ==========")

# Remove unnecessary spaces from categorical values
for column in categorical_columns + ["holiday"]:
    if column in df.columns:
        df[column] = df[column].astype("string").str.strip()

# Standardise empty categorical values
for column in categorical_columns + ["holiday"]:
    if column in df.columns:
        df[column] = df[column].replace("", "Unknown")

# Ensure numerical columns have numeric data types
for column in numeric_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

print("Date format:", df["date_time"].dtype)
print("\nUpdated data types:")
print(df.dtypes)

# ------------------------------------------------------------
# 4. CHECK FOR IMPOSSIBLE VALUES
# ------------------------------------------------------------

print("\n========== CHECKING INVALID VALUES ==========")

# Temperature is measured in Kelvin in this dataset.
# Negative Kelvin values are physically impossible.
if "temp" in df.columns:
    invalid_temp = (df["temp"] < 0).sum()
    print("Invalid temperature values:", invalid_temp)
    df = df[df["temp"] >= 0]

# Rainfall and snowfall cannot be negative.
for column in ["rain_1h", "snow_1h"]:
    if column in df.columns:
        invalid_count = (df[column] < 0).sum()
        print(f"Invalid negative {column} values:", invalid_count)
        df = df[df[column] >= 0]

# Cloud coverage should be between 0 and 100 percent.
if "clouds_all" in df.columns:
    invalid_clouds = (
        (df["clouds_all"] < 0) |
        (df["clouds_all"] > 100)
    ).sum()

    print("Invalid cloud coverage values:", invalid_clouds)

    df = df[
        (df["clouds_all"] >= 0) &
        (df["clouds_all"] <= 100)
    ]

# Traffic volume cannot be negative.
if "traffic_volume" in df.columns:
    invalid_traffic = (df["traffic_volume"] < 0).sum()
    print("Invalid traffic volume values:", invalid_traffic)
    df = df[df["traffic_volume"] >= 0]

# ------------------------------------------------------------
# 5. DETECT OUTLIERS USING THE 1.5 x IQR RULE
# ------------------------------------------------------------

print("\n========== OUTLIER DETECTION (IQR METHOD) ==========")

outlier_results = []

for column in numeric_columns:
    if column in df.columns:

        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - (1.5 * IQR)
        upper_bound = Q3 + (1.5 * IQR)

        outliers = df[
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ]

        outlier_count = len(outliers)

        outlier_results.append({
            "Attribute": column,
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "Lower Bound": lower_bound,
            "Upper Bound": upper_bound,
            "Outlier Count": outlier_count
        })

        print(f"\nAttribute: {column}")
        print("Q1:", Q1)
        print("Q3:", Q3)
        print("IQR:", IQR)
        print("Lower Bound:", lower_bound)
        print("Upper Bound:", upper_bound)
        print("Number of outliers:", outlier_count)

# Display outlier summary
outlier_df = pd.DataFrame(outlier_results)

print("\n========== OUTLIER SUMMARY TABLE ==========")
print(outlier_df)

# IMPORTANT:
# IQR identifies statistical extremes, not necessarily errors.
# We retain these values because extreme traffic and weather
# measurements can represent genuine real-world conditions.

print("\nIQR outliers detected but retained for further analysis.")

# ------------------------------------------------------------
# 6. FINAL CLEANING SUMMARY
# ------------------------------------------------------------

print("\n========== CLEANING SUMMARY ==========")

print("Original records:", len(raw_df))
print("Records after cleaning:", len(df))
print("Records removed:", len(raw_df) - len(df))

print("Original attributes:", raw_df.shape[1])
print("Attributes after cleaning:", df.shape[1])

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nDuplicate records after cleaning:", df.duplicated().sum())

# ------------------------------------------------------------
# 7. SAVE CLEANED DATASET
# ------------------------------------------------------------

os.makedirs("outputs", exist_ok=True)

df.to_csv("outputs/metro_traffic_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
print("File location: outputs/metro_traffic_cleaned.csv")

print("\n========== TASK 2.1 COMPLETED ==========")
