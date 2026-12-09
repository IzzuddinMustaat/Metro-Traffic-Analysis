
# ============================================================
# CSC4600 PAIR ASSIGNMENT
# TASK 2.4: PRINCIPAL COMPONENT ANALYSIS (PCA)
# Metro Interstate Traffic Volume
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

#last step in cleaning the data
#the data is save at the 

# ------------------------------------------------------------
# 1. LOAD REDUCED DATASET
# ------------------------------------------------------------

INPUT_PATH = "outputs/metro_traffic_reduced.csv"

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(
        "Reduced dataset not found. Run data_reduction.py first."
    )

df = pd.read_csv(INPUT_PATH)

print("========== ORIGINAL REDUCED DATASET ==========")
print("Rows:", df.shape[0])
print("Attributes:", df.shape[1])

# Create output folder
os.makedirs("outputs", exist_ok=True)

# ------------------------------------------------------------
# 2. SELECT NUMERICAL ATTRIBUTES
# ------------------------------------------------------------

print("\n========== SELECTING NUMERICAL ATTRIBUTES ==========")

# Select numerical attributes only.
# Text columns such as weather_description are not used as
# PCA inputs, but can be used later to colour the scatter plot.

numeric_df = df.select_dtypes(include=[np.number]).copy()

# Remove columns with no variation
constant_columns = [
    column for column in numeric_df.columns
    if numeric_df[column].nunique(dropna=True) <= 1
]

if constant_columns:
    numeric_df = numeric_df.drop(columns=constant_columns)
    print("Constant columns excluded:", constant_columns)

# Fill any remaining missing numerical values using median
numeric_df = numeric_df.fillna(numeric_df.median())

# Check that there are enough numerical attributes
if numeric_df.shape[1] < 2:
    raise ValueError(
        "PCA requires at least two numerical attributes."
    )

print("Numerical attributes selected:")
print(numeric_df.columns.tolist())

print("Number of numerical attributes:", numeric_df.shape[1])

# ------------------------------------------------------------
# 3. STANDARDIZE NUMERICAL ATTRIBUTES
# ------------------------------------------------------------

print("\n========== STANDARDIZATION ==========")

scaler = StandardScaler()

standardized_data = scaler.fit_transform(numeric_df)

standardized_df = pd.DataFrame(
    standardized_data,
    columns=numeric_df.columns
)

print("Standardization completed.")
print("\nStandardized data preview:")
print(standardized_df.head())

# ------------------------------------------------------------
# 4. FIT PCA
# ------------------------------------------------------------

print("\n========== FITTING PCA ==========")

# Initially calculate all possible components
pca = PCA()

pca_result = pca.fit_transform(standardized_data)

explained_variance = pca.explained_variance_ratio_

cumulative_variance = np.cumsum(explained_variance)

print("PCA completed.")

# Create explained variance table
variance_df = pd.DataFrame({
    "Principal Component": [
        f"PC{i+1}" for i in range(len(explained_variance))
    ],
    "Explained Variance": explained_variance,
    "Explained Variance (%)": explained_variance * 100,
    "Cumulative Variance (%)": cumulative_variance * 100
})

print("\n========== EXPLAINED VARIANCE ==========")
print(variance_df.to_string(index=False))

variance_df.to_csv(
    "outputs/pca_explained_variance.csv",
    index=False
)

# ------------------------------------------------------------
# 5. SELECT NUMBER OF COMPONENTS
# ------------------------------------------------------------

print("\n========== COMPONENT SELECTION ==========")

# Select enough components to explain at least 80% variance
target_variance = 0.80

number_of_components = np.argmax(
    cumulative_variance >= target_variance
) + 1

# If 80% cannot be reached due to numerical issues,
# retain all available components.
number_of_components = min(
    number_of_components,
    len(explained_variance)
)

print("Target cumulative variance:", target_variance * 100, "%")
print("Selected components:", number_of_components)

print(
    "Cumulative variance explained:",
    round(cumulative_variance[number_of_components - 1] * 100, 2),
    "%"
)

# Fit PCA again using selected components
selected_pca = PCA(n_components=number_of_components)

selected_scores = selected_pca.fit_transform(
    standardized_data
)

# ------------------------------------------------------------
# 6. SCREE PLOT
# ------------------------------------------------------------

print("\n========== GENERATING SCREE PLOT ==========")

plt.figure(figsize=(10, 6))

component_numbers = np.arange(1, len(explained_variance) + 1)

plt.plot(
    component_numbers,
    explained_variance * 100,
    marker="o"
)

plt.title("PCA Scree Plot")
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance (%)")
plt.xticks(component_numbers)
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/pca_scree_plot.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 7. CUMULATIVE EXPLAINED VARIANCE PLOT
# ------------------------------------------------------------

print("\n========== GENERATING CUMULATIVE VARIANCE PLOT ==========")

plt.figure(figsize=(10, 6))

plt.plot(
    component_numbers,
    cumulative_variance * 100,
    marker="o"
)

plt.axhline(
    y=80,
    linestyle="--",
    label="80% variance threshold"
)

plt.axvline(
    x=number_of_components,
    linestyle="--",
    label=f"Selected components: {number_of_components}"
)

plt.title("Cumulative Explained Variance")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance (%)")
plt.xticks(component_numbers)
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/pca_cumulative_variance.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 8. PCA LOADINGS
# ------------------------------------------------------------

print("\n========== PCA LOADINGS ==========")

# Loadings show how strongly each original attribute
# contributes to each principal component.

loadings = pd.DataFrame(
    selected_pca.components_.T,
    index=numeric_df.columns,
    columns=[
        f"PC{i+1}" for i in range(number_of_components)
    ]
)

print("\nPC1 and PC2 loadings:")

if number_of_components >= 2:
    print(
        loadings[["PC1", "PC2"]]
        .sort_values(
            by="PC1",
            key=lambda values: values.abs(),
            ascending=False
        )
        .to_string()
    )
else:
    print(loadings.to_string())

loadings.to_csv("outputs/pca_loadings.csv")

# Display the top five attributes for PC1 and PC2
for component in ["PC1", "PC2"]:

    if component in loadings.columns:

        print(f"\nTop attributes contributing to {component}:")

        top_attributes = (
            loadings[component]
            .abs()
            .sort_values(ascending=False)
            .head(5)
        )

        for attribute in top_attributes.index:
            print(
                attribute,
                ":",
                round(loadings.loc[attribute, component], 4)
            )

# ------------------------------------------------------------
# 9. PC1 VS PC2 SCATTER PLOT
# ------------------------------------------------------------

print("\n========== PCA SCATTER PLOT ==========")

if number_of_components >= 2:

    # Use weather description as the categorical variable.
    if "weather_description" in df.columns:
        categories = (
            df["weather_description"]
            .fillna("Unknown")
            .astype(str)
        )

        # Show the eight most frequent categories.
        top_categories = categories.value_counts().head(8).index

        categories = categories.where(
            categories.isin(top_categories),
            "Other"
        )

        colour_title = "Weather Description"

    elif "holiday" in df.columns:
        categories = (
            df["holiday"]
            .fillna("Unknown")
            .astype(str)
        )

        colour_title = "Holiday"

    else:
        categories = pd.Series(
            ["All records"] * len(df),
            index=df.index
        )

        colour_title = "Category"

    # Limit scatter plot to 10,000 records for readability
    plot_data = pd.DataFrame({
        "PC1": selected_scores[:, 0],
        "PC2": selected_scores[:, 1],
        "Category": categories.values
    })

    if len(plot_data) > 10000:
        plot_data = plot_data.sample(
            n=10000,
            random_state=42
        )

    plt.figure(figsize=(12, 8))

    for category in plot_data["Category"].unique():

        category_data = plot_data[
            plot_data["Category"] == category
        ]

        plt.scatter(
            category_data["PC1"],
            category_data["PC2"],
            label=category,
            alpha=0.5,
            s=15
        )

    plt.title("PCA: PC1 vs PC2")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(
        title=colour_title,
        bbox_to_anchor=(1.05, 1),
        loc="upper left"
    )

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "outputs/pca_scatter_plot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

else:
    print(
        "Only one component was selected. "
        "PC1 vs PC2 scatter plot cannot be generated."
    )

# ------------------------------------------------------------
# 10. SAVE PCA SCORES
# ------------------------------------------------------------

print("\n========== SAVING PCA SCORES ==========")

pca_output = pd.DataFrame(
    selected_scores,
    columns=[
        f"PC{i+1}" for i in range(number_of_components)
    ]
)

# Retain useful descriptive information
if "date_time" in df.columns:
    pca_output.insert(
        0,
        "date_time",
        df["date_time"].values
    )

if "weather_description" in df.columns:
    pca_output["weather_description"] = (
        df["weather_description"].values
    )

if "traffic_volume" in df.columns:
    pca_output["traffic_volume"] = (
        df["traffic_volume"].values
    )

pca_output.to_csv(
    "outputs/metro_traffic_pca.csv",
    index=False
)

# ------------------------------------------------------------
# 11. FINAL SUMMARY
# ------------------------------------------------------------

print("\n========== PCA SUMMARY ==========")

print("Original numerical attributes:", numeric_df.shape[1])
print("Selected principal components:", number_of_components)

print(
    "Variance retained:",
    round(cumulative_variance[number_of_components - 1] * 100, 2),
    "%"
)

print("\nGenerated files:")
print("- pca_scree_plot.png")
print("- pca_cumulative_variance.png")
print("- pca_loadings.csv")
print("- pca_explained_variance.csv")
print("- pca_scatter_plot.png (if at least two PCs)")
print("- metro_traffic_pca.csv")

print("\n========== TASK 2.4 COMPLETED ==========")
