#--------------------------------------------------------------------------------
# TASK 3: DESCRIPTIVE ANALYTIC
#--------------------------------------------------------------------------------

#the numerical features are 
#temp, rain_1h, clouds_all, traffic_volume

#categorical features are
#weather_main, is_weekend, traffic_level

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line if you want plt.show() instead
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ----------------------------------------------------------------------------
# 0. SETUP
# ----------------------------------------------------------------------------
input_data = "outputs/3.metro_traffic_reduced.csv"   # <-- point this at your CSV
OUT_DIR = "charts"                       # <-- where PNGs are saved
os.makedirs(OUT_DIR, exist_ok=True)

GREY = "#8a8a8a"
ACCENT = "#2f6fed"
GRID = "#e6e6e6"
PALETTE = ["#2f6fed", "#f2994a", "#27ae60", "#9b51e0"]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
})

df = pd.read_csv(input_data)
df["date_time"] = pd.to_datetime(df["date_time"])

# derived helper columns ------------------------------------------------------
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
df["day_name"] = pd.Categorical(df["date_time"].dt.day_name(), categories=day_order, ordered=True)

month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
df["month_name"] = pd.Categorical(df["month"].apply(lambda m: month_names[m-1]),
                                   categories=month_names, ordered=True)

def _weather_main(row):
    for w in ["Clear", "Clouds", "Mist", "Rain", "Snow"]:
        if row[f"weather_main_{w}"] == 1:
            return w
    return "Other"
df["weather_main"] = df.apply(_weather_main, axis=1)

print("Shape:", df.shape)

# ==============================================================================
# 1. UNIVARIATE ANALYSIS
# ==============================================================================

# --- five-number summary + skewness for numeric attributes ---
num_cols = ["temp", "rain_1h", "clouds_all", "traffic_volume"]
summary = df[num_cols].describe(percentiles=[.25, .5, .75]).T
summary["skew"] = df[num_cols].skew()
print("\nFive-number summary + skew:\n", summary)
summary.to_csv(f"{OUT_DIR}/summary_stats.csv")

# --- categorical frequencies ---
print("\ntraffic_level frequencies:\n", df["traffic_level"].value_counts())
print("\nweather_main frequencies:\n", df["weather_main"].value_counts())
print("\nweekday/weekend frequencies:\n", df["is_weekend"].value_counts())


# --- Figure 1: histograms ---
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
specs = [
    ("traffic_volume", "Traffic volume (vehicles/hour)", axes[0, 0]),
    ("temp", "Temperature (Kelvin)", axes[0, 1]),
    ("clouds_all", "Cloud cover (%)", axes[1, 0]),
    ("rain_1h", "Rainfall in past hour (mm)", axes[1, 1]),
]
for col, title, ax in specs:
    data = df[col]
    if col == "rain_1h":
        data = data[data < 20]  # clip the single extreme outlier (9831.3mm) for readability
        ax.set_title(f"{title}\n(clipped at 20mm; 1 extreme outlier omitted)", fontsize=10)
    else:
        ax.set_title(title)
    ax.hist(data, bins=40, color=ACCENT, alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.set_ylabel("Count of hourly records")
fig.suptitle("Figure 1. Distribution of numeric attributes (histograms)", fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig1_histograms.png", dpi=150, bbox_inches="tight")
plt.close(fig)



# --- Figure 2: box plots (traffic volume, temp, cloud cover) ---
fig, axes = plt.subplots(1, 3, figsize=(12, 5))
box_specs = [("traffic_volume", "Traffic volume", axes[0]),
             ("temp", "Temperature (K)", axes[1]),
             ("clouds_all", "Cloud cover (%)", axes[2])]
for col, title, ax in box_specs:
    ax.boxplot(df[col], patch_artist=True, widths=0.5,
               boxprops=dict(facecolor="#dce8fd", color="#444"),
               medianprops=dict(color=ACCENT, linewidth=2),
               flierprops=dict(marker="o", markersize=3, markerfacecolor=GREY,
                                markeredgecolor="none", alpha=0.4))
    ax.set_title(title)
    ax.set_xticks([])
fig.suptitle("Figure 2. Box plots of numeric attributes (outliers = dots)", fontsize=14, fontweight="bold", y=1.03)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig2_boxplots.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- Figure 2b: rainfall box plot on its own (its scale dwarfs the others) ---
fig, ax = plt.subplots(figsize=(4, 5))
ax.boxplot(df["rain_1h"], patch_artist=True, widths=0.5,
           boxprops=dict(facecolor="#dce8fd", color="#444"),
           medianprops=dict(color=ACCENT, linewidth=2),
           flierprops=dict(marker="o", markersize=3, markerfacecolor=GREY, markeredgecolor="none", alpha=0.4))
ax.set_title("Rainfall in past hour (mm)\nincl. the extreme 9,831.3mm outlier")
ax.set_xticks([])
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig2b_boxplot_rain.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- Figure 3: categorical frequency bar charts ---
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

tl = df["traffic_level"].value_counts().reindex(["Low", "Medium", "High"])
axes[0].bar(tl.index, tl.values, color=ACCENT)
axes[0].set_title("Traffic level"); axes[0].set_ylabel("Count")
for i, v in enumerate(tl.values):
    axes[0].text(i, v + 200, f"{v:,}", ha="center", fontsize=9)

wm = df["weather_main"].value_counts()
axes[1].bar(wm.index, wm.values, color=ACCENT)
axes[1].set_title("Weather condition"); axes[1].tick_params(axis="x", rotation=30)
for i, v in enumerate(wm.values):
    axes[1].text(i, v + 200, f"{v:,}", ha="center", fontsize=9)

wk = df["is_weekend"].map({0: "Weekday", 1: "Weekend"}).value_counts()
axes[2].bar(wk.index, wk.values, color=ACCENT)
axes[2].set_title("Weekday vs weekend")
for i, v in enumerate(wk.values):
    axes[2].text(i, v + 200, f"{v:,}", ha="center", fontsize=9)

fig.suptitle("Figure 3. Frequency of categorical attributes", fontsize=14, fontweight="bold", y=1.03)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig3_categorical_bars.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# 2. BIVARIATE AND MULTIVARIATE ANALYSIS
# ==============================================================================

# --- cross-tabulations (column percentages) ---
ct_weekend = pd.crosstab(df["traffic_level"], df["is_weekend"].map({0: "Weekday", 1: "Weekend"}),
                          normalize="columns").reindex(["Low", "Medium", "High"]) * 100
print("\nCross-tab: traffic_level x weekday/weekend (col %):\n", ct_weekend.round(1))
ct_weekend.to_csv(f"{OUT_DIR}/crosstab_level_weekend.csv")

ct_weather = pd.crosstab(df["traffic_level"], df["weather_main"],
                          normalize="columns").reindex(["Low", "Medium", "High"]) * 100
print("\nCross-tab: traffic_level x weather_main (col %):\n", ct_weather.round(1))
ct_weather.to_csv(f"{OUT_DIR}/crosstab_level_weather.csv")

# --- group comparisons: mean traffic volume by day / weather ---
by_day = df.groupby("day_name", observed=True)["traffic_volume"].mean().reindex(day_order)
by_weather = df.groupby("weather_main")["traffic_volume"].mean().sort_values(ascending=False)
print("\nMean traffic volume by day:\n", by_day)
print("\nMean traffic volume by weather:\n", by_weather)

# --- Figure 4: group comparison bar charts ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].bar(by_day.index, by_day.values,
            color=[ACCENT if d not in ("Saturday", "Sunday") else GREY for d in by_day.index])
axes[0].set_title("Mean traffic volume by day of week"); axes[0].set_ylabel("Mean vehicles/hour")
axes[0].tick_params(axis="x", rotation=30)

axes[1].bar(by_weather.index, by_weather.values, color=ACCENT)
axes[1].set_title("Mean traffic volume by weather condition"); axes[1].tick_params(axis="x", rotation=20)

fig.suptitle("Figure 4. Group comparisons: mean traffic volume", fontsize=14, fontweight="bold", y=1.03)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig4_group_comparisons.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- correlation matrix + Figure 5: heatmap ---
corr_cols = ["temp", "rain_1h", "clouds_all", "hour", "is_weekend", "traffic_volume"]
corr = df[corr_cols].corr()
print("\nCorrelation matrix:\n", corr.round(2))
corr.to_csv(f"{OUT_DIR}/correlation_matrix.csv")

fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_cols))); ax.set_xticklabels(corr_cols, rotation=40, ha="right")
ax.set_yticks(range(len(corr_cols))); ax.set_yticklabels(corr_cols)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        v = corr.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                color="white" if abs(v) > 0.5 else "#333", fontsize=9)
ax.set_title("Figure 5. Correlation heatmap (numeric attributes)")
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig5_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- Figure 6: scatter plots (sampled for readability) ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sample = df.sample(4000, random_state=42)

axes[0].scatter(sample["temp"], sample["traffic_volume"], s=6, alpha=0.3, color=ACCENT)
axes[0].set_xlabel("Temperature (K)"); axes[0].set_ylabel("Traffic volume")
axes[0].set_title(f"Temperature vs traffic volume (r={corr.loc['temp','traffic_volume']:.2f})")

axes[1].scatter(sample["clouds_all"], sample["traffic_volume"], s=6, alpha=0.3, color=ACCENT)
axes[1].set_xlabel("Cloud cover (%)"); axes[1].set_ylabel("Traffic volume")
axes[1].set_title(f"Cloud cover vs traffic volume (r={corr.loc['clouds_all','traffic_volume']:.2f})")

fig.suptitle("Figure 6. Scatter plots (4,000-row sample)", fontsize=14, fontweight="bold", y=1.03)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig6_scatter.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# 3. TREND ANALYSIS
# ==============================================================================

by_hour = df.groupby("hour")["traffic_volume"].mean()
by_month = df.groupby("month_name", observed=True)["traffic_volume"].mean()

# --- Figure 7: hourly (daily) pattern ---
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(by_hour.index, by_hour.values, color=ACCENT, linewidth=2.2, marker="o", markersize=3)
ax.fill_between(by_hour.index, by_hour.values, color=ACCENT, alpha=0.08)
peak_h = by_hour.idxmax()
ax.annotate(f"peak: {peak_h}:00\n{by_hour.max():,.0f} veh/h", xy=(peak_h, by_hour.max()),
            xytext=(peak_h - 6, by_hour.max() - 600), fontsize=9,
            arrowprops=dict(arrowstyle="->", color=GREY))
ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean traffic volume")
ax.set_title("Figure 7. Average daily traffic pattern (hourly)")
ax.set_xticks(range(0, 24, 2))
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig7_hourly_trend.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- Figure 8: monthly / seasonal pattern ---
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(by_month.index.astype(str), by_month.values, color=ACCENT)
ax.set_title("Figure 8. Average traffic volume by month (seasonal pattern)")
ax.set_ylabel("Mean traffic volume")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig8_monthly_trend.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# --- Figure 9: long-run daily average over the full date range ---
daily = df.set_index("date_time")["traffic_volume"].resample("D").mean()
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(daily.index, daily.values, color=ACCENT, linewidth=0.7)
ax.set_title("Figure 9. Daily average traffic volume over the full date range")
ax.set_ylabel("Mean daily traffic volume")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig9_longrun_trend.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("\nPeak hour:", peak_h, "->", round(by_hour.max()), "veh/h")
print("Lowest hour:", by_hour.idxmin(), "->", round(by_hour.min()), "veh/h")
print("Weekday mean:", round(df[df.is_weekend == 0]["traffic_volume"].mean()))
print("Weekend mean:", round(df[df.is_weekend == 1]["traffic_volume"].mean()))

# ==============================================================================
# 4. OPTIONAL BONUS: K-MEANS CLUSTERING (descriptive mining)
# ==============================================================================

feat_cols = ["hour", "is_weekend", "temp", "clouds_all", "traffic_volume"]
X = df[feat_cols].copy()
Xs = StandardScaler().fit_transform(X)

# quick elbow check to help choose k
inertias = []
for k in range(2, 7):
    km_k = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
    inertias.append(km_k.inertia_)
print("\nInertia by k (elbow check):", list(zip(range(2, 7), inertias)))

K = 4  # chosen from the elbow above
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Xs)
df["cluster"] = km.labels_

profile = df.groupby("cluster")[feat_cols].mean().round(1)
profile["n"] = df["cluster"].value_counts().sort_index()
profile["pct"] = (profile["n"] / len(df) * 100).round(1)
print("\nCluster profile:\n", profile)
profile.to_csv(f"{OUT_DIR}/cluster_profile.csv")

# --- Figure 10: cluster scatter (hour vs traffic volume, colored by cluster) ---
fig, ax = plt.subplots(figsize=(8, 5.5))
sample = df.sample(6000, random_state=1)
for c in sorted(sample["cluster"].unique()):
    sub = sample[sample["cluster"] == c]
    ax.scatter(sub["hour"] + np.random.uniform(-0.3, 0.3, len(sub)), sub["traffic_volume"],
               s=8, alpha=0.35, color=PALETTE[c % len(PALETTE)],
               label=f"Cluster {c} (n={(df['cluster']==c).sum():,})")
ax.set_xlabel("Hour of day"); ax.set_ylabel("Traffic volume")
ax.set_title(f"Figure 10. K-means clusters (k={K}) of hour, weekend flag,\ntemperature, cloud cover and traffic volume")
ax.legend(markerscale=3, fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig10_clusters.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("\nAll done. Charts and CSV summaries saved to:", os.path.abspath(OUT_DIR))