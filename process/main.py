#check if the data can be read or not

# 1. Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 2. Load dataset
DATA_PATH = "dataset/Metro_Interstate_Traffic_Volume.csv"
df = pd.read_csv(DATA_PATH)

# 3. Display first five records

print("\n========== FIRST FIVE RECORDS ==========")
print(df.head())

# 4. Dataset dimensions

print("\n========== DATASET SHAPE ==========")
print("Number of records:", df.shape[0])
print("Number of attributes:", df.shape[1])

# 5. Dataset information

print("\n========== DATASET INFORMATION ==========")
df.info()

# 6. Check data types

print("\n========== DATA TYPES ==========")
print(df.dtypes)

# 7. Check missing values

print("\n========== MISSING VALUES ==========")

missing_values = pd.DataFrame({
    "Missing Count": df.isnull().sum(),
    "Missing Percentage": (df.isnull().sum() / len(df)) * 100
})

print(missing_values)

# 8. Check duplicate records

print("\n========== DUPLICATE RECORDS ==========")
print("Total duplicates:", df.duplicated().sum())

# 9. Summary statistics

print("\n========== NUMERICAL SUMMARY ==========")
print(df.describe())

# 10. Check categorical attributes

print("\n========== CATEGORICAL SUMMARY ==========")
print(df.describe(include="object"))

print("\n========== TASK 1 INITIAL INSPECTION COMPLETED ==========")

