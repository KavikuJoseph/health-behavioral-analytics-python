
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

from pathlib import Path
from scipy.stats import f_oneway, levene, shapiro, kruskal
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# Locate project folder
folder = Path(__file__).resolve().parent.parent

# Load cleaned dataset
df = pd.read_csv(folder / "data" / "cleaned_health_data.csv")

# Select variables and remove missing values
data = df[["sleep", "irr"]].dropna().copy()

# Create sleep categories
data["sleep_group"] = pd.cut(
    data["sleep"],
    bins=[-np.inf, 6, 8, np.inf],
    labels=["Short sleep", "Medium sleep", "Longer sleep"],
    right=False
)

# STEP 1: Descriptive statistics
group_stats = data.groupby(
    "sleep_group",
    observed=True
)["irr"].agg(["count", "mean", "std", "min", "max"])

print("\nGROUP DESCRIPTIVE STATISTICS")
print(group_stats.round(4))

# STEP 2: Separate the three groups
short = data.loc[
    data["sleep_group"] == "Short sleep", "irr"
]

medium = data.loc[
    data["sleep_group"] == "Medium sleep", "irr"
]

longer = data.loc[
    data["sleep_group"] == "Longer sleep", "irr"
]

# STEP 3: Levene's test
stat, p = levene(short, medium, longer)

print("\nLEVENE'S TEST")
print(f"Statistic: {stat:.4f}")
print(f"P-value: {p:.6f}")

# STEP 4: One-way ANOVA
f_stat, p_value = f_oneway(short, medium, longer)

print("\nONE-WAY ANOVA")
print(f"F-statistic: {f_stat:.4f}")
print(f"P-value: {p_value:.8f}")

if p_value < 0.05:
    print("Decision: Reject H0")
else:
    print("Decision: Fail to reject H0")

# STEP 5: Detailed ANOVA table
model = ols(
    "irr ~ C(sleep_group)",
    data=data
).fit()

anova_table = sm.stats.anova_lm(model, typ=2)

print("\nDETAILED ANOVA TABLE")
print(anova_table)

# STEP 6: Residual normality
stat, p = shapiro(model.resid)

print("\nSHAPIRO-WILK TEST")
print(f"Statistic: {stat:.4f}")
print(f"P-value: {p:.6f}")

# STEP 7: Effect size
ss_between = anova_table.loc[
    "C(sleep_group)", "sum_sq"
]

ss_total = anova_table["sum_sq"].sum()

eta_squared = ss_between / ss_total

print("\nEFFECT SIZE")
print(f"Eta squared: {eta_squared:.4f}")
print(f"Explained variation: {eta_squared * 100:.2f}%")

# STEP 8: Tukey post-hoc test
if p_value < 0.05:
    tukey = pairwise_tukeyhsd(
        endog=data["irr"],
        groups=data["sleep_group"],
        alpha=0.05
    )

    print("\nTUKEY POST-HOC TEST")
    print(tukey)

    (folder / "reports" / "tukey_results.txt").write_text(
        str(tukey),
        encoding="utf-8"
    )

# STEP 9: Kruskal-Wallis test
h_stat, kw_p = kruskal(short, medium, longer)

print("\nKRUSKAL-WALLIS TEST")
print(f"H-statistic: {h_stat:.4f}")
print(f"P-value: {kw_p:.8f}")

# STEP 10: Save statistical results
group_stats.to_csv(
    folder / "reports" / "anova_group_statistics.csv"
)

anova_table.to_csv(
    folder / "reports" / "anova_results.csv"
)

# GRAPH 1: Group means
plt.figure(figsize=(9, 6))

group_stats["mean"].plot(kind="bar")

plt.title("Average Irritation by Sleep Group")
plt.xlabel("Sleep Group")
plt.ylabel("Average Irritation Hours")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "anova_group_means.png",
    dpi=300
)

# GRAPH 2: Box plot
plt.figure(figsize=(9, 6))

sns.boxplot(
    data=data,
    x="sleep_group",
    y="irr"
)

plt.title("Irritation Distribution by Sleep Group")
plt.xlabel("Sleep Group")
plt.ylabel("Irritation Hours")
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "anova_boxplot.png",
    dpi=300
)

print("\nANOVA analysis completed successfully!")

plt.show()
