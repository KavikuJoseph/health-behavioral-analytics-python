
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Locate project folder
folder = Path(__file__).resolve().parent.parent

# Load cleaned dataset
df = pd.read_csv(folder / "data" / "cleaned_health_data.csv")

# Select independent variables
predictors = [
    "sleep",
    "screen",
    "exercise",
    "caffeine",
    "water"
]

# Remove missing observations
data = df[predictors + ["irr"]].dropna()

# Define X and Y
X = data[predictors]
Y = data["irr"]

# Add intercept
X = sm.add_constant(X)

# Fit multiple regression model
model = sm.OLS(Y, X).fit()

# Display regression results
print("\nMULTIPLE REGRESSION RESULTS")
print(model.summary())

# Display regression coefficients
print("\nREGRESSION COEFFICIENTS")
print(model.params.round(4))

# Display p-values
print("\nP-VALUES")
print(model.pvalues)

# Display confidence intervals
print("\n95% CONFIDENCE INTERVALS")
print(model.conf_int().round(4))

# Model performance
print("\nMODEL PERFORMANCE")
print(f"R-squared: {model.rsquared:.4f}")
print(f"Adjusted R-squared: {model.rsquared_adj:.4f}")
print(f"F-statistic: {model.fvalue:.4f}")

# Calculate multicollinearity
vif = pd.DataFrame()

vif["Variable"] = X.columns

vif["VIF"] = [
    variance_inflation_factor(X.values, i)
    for i in range(X.shape[1])
]

print("\nMULTICOLLINEARITY TEST")
print(vif)

# Calculate predicted values
data["predicted"] = model.predict(X)

# Calculate residuals
data["residuals"] = model.resid

# Save regression report
(folder / "reports" / "multiple_regression_report.txt").write_text(
    model.summary().as_text(),
    encoding="utf-8"
)

# Save VIF results
vif.to_csv(folder / "reports" / "vif_results.csv", index=False)

# Save model predictions
data.to_csv(
    folder / "reports" / "multiple_regression_predictions.csv",
    index=False
)

# GRAPH 1: Actual versus predicted
plt.figure(figsize=(9, 6))

sns.scatterplot(
    x=Y,
    y=data["predicted"]
)

low = min(Y.min(), data["predicted"].min())
high = max(Y.max(), data["predicted"].max())

plt.plot(
    [low, high],
    [low, high],
    "r--"
)

plt.title("Actual versus Predicted Irritation")
plt.xlabel("Actual Irritation")
plt.ylabel("Predicted Irritation")
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "actual_vs_predicted.png",
    dpi=300
)

# GRAPH 2: Residual distribution
plt.figure(figsize=(9, 6))

sns.histplot(data["residuals"], kde=True)

plt.title("Regression Residual Distribution")
plt.xlabel("Residuals")
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "residual_distribution.png",
    dpi=300
)

# GRAPH 3: Residuals versus fitted values
plt.figure(figsize=(9, 6))

sns.scatterplot(
    x=data["predicted"],
    y=data["residuals"]
)

plt.axhline(0, color="red", linestyle="--")
plt.title("Residuals versus Fitted Values")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "residuals_vs_fitted.png",
    dpi=300
)

print("\nMultiple regression completed successfully!")

plt.show()
