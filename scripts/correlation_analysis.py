
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# STEP 1: Locate project folder
folder = Path(__file__).resolve().parent.parent

# STEP 2: Load cleaned dataset
df = pd.read_csv(folder / "data" / "cleaned_health_data.csv")

# STEP 3: Select numerical variables
numeric = df.select_dtypes(include="number")

# STEP 4: Calculate Pearson correlation
correlation = numeric.corr(method="pearson")

print("\nPEARSON CORRELATION MATRIX")
print(correlation.round(2))

# STEP 5: Correlation with health score
print("\nCORRELATION WITH HEALTH SCORE")
health_corr = correlation["score"].sort_values(
    ascending=False
)
print(health_corr.round(3))

# STEP 6: Selected relationships
print("\nSLEEP VS IRRITATION")
print(df["sleep"].corr(df["irr"]))

print("\nSCREEN TIME VS STRESS")
print(df["screen"].corr(df["stress"]))

print("\nEXERCISE VS HEALTH SCORE")
print(df["exercise"].corr(df["score"]))

# STEP 7: Save correlation matrix
correlation.to_csv(folder / "reports" / "correlation_matrix.csv")

# STEP 8: Generate heatmap
plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    annot=True,
    cmap="RdBu_r",
    fmt=".2f",
    vmin=-1,
    vmax=1,
    center=0,
    linewidths=0.5
)

plt.title("Personal Health Correlation Matrix")
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "correlation_heatmap.png",
    dpi=300
)

print("\nCorrelation analysis completed!")

# STEP 9: Display heatmap
plt.show()
