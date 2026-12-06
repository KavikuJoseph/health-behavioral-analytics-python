
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Locate project folder
folder = Path(__file__).resolve().parent.parent

# Load cleaned dataset
df = pd.read_csv(folder / "data" / "cleaned_health_data.csv")
df["date"] = pd.to_datetime(df["date"])

# Set graph appearance
sns.set_theme(style="whitegrid")

# GRAPH 1: Screen time
plt.figure(figsize=(12, 6))
plt.plot(df["date"], df["screen"], marker="o")
plt.title("Daily Screen Time")
plt.xlabel("Date")
plt.ylabel("Hours")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(folder / "visualizations" / "screen_time.png", dpi=300)

# GRAPH 2: Irritation
plt.figure(figsize=(12, 6))
plt.plot(df["date"], df["irr"], marker="o", color="red")
plt.title("Daily Irritation")
plt.xlabel("Date")
plt.ylabel("Irritation Hours")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(folder / "visualizations" / "irritation.png", dpi=300)

# GRAPH 3: Sleep distribution
plt.figure(figsize=(9, 6))
sns.histplot(df["sleep"], bins=10, kde=True)
plt.title("Sleep Distribution")
plt.xlabel("Sleep Hours")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(folder / "visualizations" / "sleep_distribution.png", dpi=300)

# GRAPH 4: Sleep versus irritation
plt.figure(figsize=(9, 6))
sns.regplot(data=df, x="sleep", y="irr")
plt.title("Sleep versus Irritation")
plt.xlabel("Sleep Hours")
plt.ylabel("Irritation Hours")
plt.tight_layout()
plt.savefig(folder / "visualizations" / "sleep_vs_irritation.png", dpi=300)

# GRAPH 5: Screen time versus stress
plt.figure(figsize=(9, 6))
sns.regplot(data=df, x="screen", y="stress")
plt.title("Screen Time versus Stress")
plt.xlabel("Screen Hours")
plt.ylabel("Stress Level")
plt.tight_layout()
plt.savefig(folder / "visualizations" / "screen_vs_stress.png", dpi=300)

# GRAPH 6: Health score over time
plt.figure(figsize=(12, 6))
plt.plot(df["date"], df["score"], marker="o", color="green")
plt.title("Daily Health Score")
plt.xlabel("Date")
plt.ylabel("Health Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(folder / "visualizations" / "health_score.png", dpi=300)

# GRAPH 7: Irritation triggers
plt.figure(figsize=(10, 6))
df["triggers"].value_counts().plot(kind="barh")
plt.title("Most Recorded Irritation Triggers")
plt.xlabel("Frequency")
plt.tight_layout()
plt.savefig(folder / "visualizations" / "irritation_triggers.png", dpi=300)

# GRAPH 8: Sleep box plot
plt.figure(figsize=(8, 5))
sns.boxplot(x=df["sleep"])
plt.title("Sleep Variability and Outliers")
plt.xlabel("Sleep Hours")
plt.tight_layout()
plt.savefig(folder / "visualizations" / "sleep_boxplot.png", dpi=300)

print("All 8 graphs generated successfully!")

# Display all graphs
plt.show()
