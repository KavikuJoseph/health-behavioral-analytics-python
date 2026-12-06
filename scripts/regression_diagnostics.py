
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import shapiro
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.diagnostic import linear_reset
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Locate project folder
folder = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_csv(folder / "data" / "cleaned_health_data.csv")

# Independent variables
predictors = [
    "sleep",
    "screen",
    "exercise",
    "caffeine",
    "water"
]

# Prepare data
data = df[predictors + ["irr"]].dropna().copy()

X = sm.add_constant(data[predictors])
Y = data["irr"]

# Fit regression model
model = sm.OLS(Y, X).fit()

residuals = model.resid

print("\nREGRESSION MODEL SUMMARY")
print(model.summary())

# TEST 1: Normality
stat, p = shapiro(residuals)

print("\nSHAPIRO-WILK NORMALITY TEST")
print(f"Statistic: {stat:.4f}")
print(f"P-value: {p:.6f}")

# TEST 2: Homoscedasticity
bp = het_breuschpagan(residuals, X)

print("\nBREUSCH-PAGAN TEST")
print(f"LM statistic: {bp[0]:.4f}")
print(f"P-value: {bp[1]:.6f}")

# TEST 3: Autocorrelation
dw = durbin_watson(residuals)

print("\nDURBIN-WATSON TEST")
print(f"Statistic: {dw:.4f}")

# TEST 4: Multicollinearity
print("\nVARIANCE INFLATION FACTOR")

for i in range(1, X.shape[1]):
    vif = variance_inflation_factor(X.values, i)
    print(f"{X.columns[i]}: {vif:.4f}")

# TEST 5: Model specification
reset = linear_reset(
    model,
    power=2,
    use_f=True
)

print("\nRAMSEY RESET TEST")
print(f"F-statistic: {float(reset.fvalue):.4f}")
print(f"P-value: {float(reset.pvalue):.6f}")

# TEST 6: Cook's distance
influence = model.get_influence()

cooks = influence.cooks_distance[0]

threshold = 4 / len(data)

print("\nCOOK'S DISTANCE")
print(f"Screening threshold: {threshold:.4f}")

print(
    "Potentially influential observations:",
    np.sum(cooks > threshold)
)

# Calculate model errors
mae = np.mean(np.abs(residuals))
rmse = np.sqrt(np.mean(residuals ** 2))

print("\nMODEL ERROR METRICS")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

# GRAPH 1: Q-Q plot
fig = sm.qqplot(residuals, line="45", fit=True)

plt.title("Residual Normality Q-Q Plot")
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "qq_plot.png",
    dpi=300
)

# GRAPH 2: Cook's distance
plt.figure(figsize=(12, 6))

plt.stem(range(len(cooks)), cooks)

plt.axhline(
    threshold,
    color="red",
    linestyle="--",
    label="Screening threshold"
)

plt.title("Cook's Distance")
plt.xlabel("Observation")
plt.ylabel("Cook's Distance")
plt.legend()
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "cooks_distance.png",
    dpi=300
)

# Save diagnostic data
data["predicted"] = model.fittedvalues
data["residual"] = residuals
data["cooks_distance"] = cooks

data.to_csv(
    folder / "reports" / "regression_diagnostics.csv",
    index=False
)

print("\nRegression diagnostics completed!")

plt.show()
