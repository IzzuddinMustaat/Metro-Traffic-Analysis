
# ============================================================
# CSC4600 PAIR ASSIGNMENT
# TASK 2.3: DATA REDUCTION AND ATTRIBUTE SELECTION
# Metro Interstate Traffic Volume
# ============================================================

import pandas as pd
import numpy as np
import os

# ------------------------------------------------------------
# 1. LOAD TRANSFORMED DATASET
# ------------------------------------------------------------

INPUT_PATH = "outputs/metro_traffic_transformed.csv"
OUTPUT_PATH = "outputs/metro_traffic_reduced.csv"#save the data at this file location
REPORT_PATH = "outputs/data_reduction_report.csv"

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(
        "Transformed dataset not found. Run data_transformation.py first."
    )

df = pd.read_csv(INPUT_PATH)

original_df = df.copy()

print("========== ORIGINAL TRANSFORMED DATA ==========")
print("Rows:", len(df))
print("Attributes:", len(df.columns))

removed_items = []

# Helper function to record removals
def record_removal(stage, item, count, reason):
    removed_items.append({
        "Stage": stage,
        "Removed Item": item,
        "Count": count,
        "Reason": reason
    })


# ------------------------------------------------------------
# 2. ROW FILTERING
# ------------------------------------------------------------

print("\n========== ROW FILTERING ==========")

# Convert date_time to datetime
df["date_time"] = pd.to_datetime(
    df["date_time"], errors="coerce"
)

# Rule 1: Remove records with invalid or missing dates
before = len(df)
df = df.dropna(subset=["date_time"])
removed = before - len(df)

record_removal(
    "Row filtering",
    "Invalid/missing date_time records",
    removed,
    "A valid date is required for time-based traffic analysis."
)

# Rule 2: Keep records within the dataset's study period
# Standard Metro Interstate Traffic Volume study period:
# 2 October 2012 to 30 September 2018.
before = len(df)

start_date = pd.Timestamp("2012-10-02")
end_date = pd.Timestamp("2018-09-30 23:59:59")

df = df[
    (df["date_time"] >= start_date) &
    (df["date_time"] <= end_date)
]

removed = before - len(df)

record_removal(
    "Row filtering",
    "Records outside study period",
    removed,
    "Only records from 2012-10-02 to 2018-09-30 are included."
)

# Rule 3: Remove physically invalid numerical values
invalid_conditions = {
    "Negative temperature": ("temp", lambda s: s < 0),
    "Negative rainfall": ("rain_1h", lambda s: s < 0),
    "Negative snowfall": ("snow_1h", lambda s: s < 0),
    "Negative traffic volume": ("traffic_volume", lambda s: s < 0),
    "Cloud coverage outside 0-100": (
        "clouds_all",
        lambda s: (s < 0) | (s > 100)
    )
}

for reason, (column, condition) in invalid_conditions.items():
    if column in df.columns:
        before = len(df)
        invalid_mask = condition(df[column])
        df = df[~invalid_mask]
        removed = before - len(df)

        record_removal(
            "Row filtering",
            reason,
            removed,
            f"Invalid values in {column} are excluded."
        )

print("Rows remaining after filtering:", len(df))


# ------------------------------------------------------------
# 3. ATTRIBUTE FILTERING
# ------------------------------------------------------------

print("\n========== ATTRIBUTE FILTERING ==========")

columns_to_remove = []

# Rule 1: Remove identifier attributes
# The Metro dataset does not normally contain a unique ID.
identifier_columns = [
    column for column in df.columns
    if column.lower() in [
        "id", "record_id", "index", "unnamed: 0"
    ]
]

for column in identifier_columns:
    columns_to_remove.append(column)

    record_removal(
        "Attribute filtering",
        column,
        1,
        "Identifier column is not useful for traffic analysis."
    )


# Rule 2: Remove attributes with more than 40% missing values
missing_threshold = 0.40

missing_percentages = df.isnull().mean()

high_missing_columns = [
    column for column in df.columns
    if missing_percentages[column] > missing_threshold
    and column not in columns_to_remove
    and column != "traffic_volume"
]

for column in high_missing_columns:
    columns_to_remove.append(column)

    record_removal(
        "Attribute filtering",
        column,
        1,
        "More than 40% of the attribute values are missing."
    )


# Rule 3: Remove constant and near-constant attributes
# Near-constant = at least 95% of values are identical.
near_constant_threshold = 0.95

for column in df.columns:

    if column in columns_to_remove:
        continue

    if column == "traffic_volume":
        continue

    if column == "date_time":
        continue

    non_missing = df[column].dropna()

    if len(non_missing) == 0:
        continue

    unique_count = non_missing.nunique()

    # Constant attribute
    if unique_count <= 1:
        columns_to_remove.append(column)

        record_removal(
            "Attribute filtering",
            column,
            1,
            "Constant attribute with only one unique value."
        )

    # Near-constant attribute
    else:
        most_frequent_percentage = (
            non_missing.value_counts(normalize=True).iloc[0]
        )

        if most_frequent_percentage >= near_constant_threshold:
            columns_to_remove.append(column)

            record_removal(
                "Attribute filtering",
                column,
                1,
                "Near-constant attribute: at least 95% of values are identical."
            )


# Remove selected attributes before correlation analysis
df = df.drop(columns=columns_to_remove, errors="ignore")


# ------------------------------------------------------------
# 4. REMOVE HIGHLY CORRELATED ATTRIBUTES
# ------------------------------------------------------------

print("\n========== CORRELATION FILTERING ==========")

# Use numerical columns only.
# Exclude the target traffic_volume from removal.
numeric_df = df.select_dtypes(include=[np.number])

correlation_matrix = numeric_df.corr().abs()

correlation_threshold = 0.90

correlation_columns_to_remove = set()

numeric_columns = list(correlation_matrix.columns)

for i in range(len(numeric_columns)):
    for j in range(i + 1, len(numeric_columns)):

        column_a = numeric_columns[i]
        column_b = numeric_columns[j]

        correlation_value = correlation_matrix.loc[
            column_a, column_b
        ]

        if correlation_value > correlation_threshold:

            # Always retain the target variable
            if column_a == "traffic_volume":
                column_to_remove = column_b

            elif column_b == "traffic_volume":
                column_to_remove = column_a

            # Prefer original measurements over scaled copies
            elif column_a.endswith("_scaled") and (
                column_a[:-7] == column_b
            ):
                column_to_remove = column_a

            elif column_b.endswith("_scaled") and (
                column_b[:-7] == column_a
            ):
                column_to_remove = column_b

            # Otherwise remove the second attribute in the pair
            else:
                column_to_remove = column_b

            correlation_columns_to_remove.add(column_to_remove)

            record_removal(
                "Correlation filtering",
                column_to_remove,
                1,
                f"Highly correlated with another attribute "
                f"(|r| = {correlation_value:.4f} > 0.90). "
                f"Pair: {column_a} and {column_b}."
            )

# Drop highly correlated attributes
df = df.drop(
    columns=list(correlation_columns_to_remove),
    errors="ignore"
)


# ------------------------------------------------------------
# 5. FINAL REDUCED DATASET
# ------------------------------------------------------------

print("\n========== DATA REDUCTION SUMMARY ==========")

print("Original rows:", original_df.shape[0])
print("Remaining rows:", df.shape[0])

print("Original attributes:", original_df.shape[1])
print("Remaining attributes:", df.shape[1])

print("\nRemaining attributes:")
print(df.columns.tolist())


# ------------------------------------------------------------
# 6. CREATE REMOVAL REPORT
# ------------------------------------------------------------

report_df = pd.DataFrame(
    removed_items,
    columns=["Stage", "Removed Item", "Count", "Reason"]
)

print("\n========== REMOVAL REPORT ==========")

if report_df.empty:
    print("No rows or attributes were removed.")
else:
    print(report_df.to_string(index=False))


# ------------------------------------------------------------
# 7. SAVE OUTPUT FILES
# ------------------------------------------------------------

os.makedirs("outputs", exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)

report_df.to_csv(REPORT_PATH, index=False)

print("\n========== TASK 2.3 COMPLETED ==========")

print("Reduced dataset saved:", OUTPUT_PATH)
print("Removal report saved:", REPORT_PATH)
