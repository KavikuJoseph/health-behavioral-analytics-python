
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Locate project folder
folder = Path(__file__).resolve().parent.parent

# Load cleaned dataset
df = pd.read_csv(folder / "data" / "cleaned_health_data.csv")

# Select variables and remove missing values
data = df[["sleep", "irr"]].dropna()

# Independent variable
X = data["sleep"]

# Dependent variable
Y = data["irr"]

# Add regression intercept
X = sm.add_constant(X)

# Create and fit regression model
model = sm.OLS(Y, X).fit()

# Display full regression results
print("\nLINEAR REGRESSION RESULTS")
print(model.summary())

# Extract regression coefficients
intercept = model.params["const"]
slope = model.params["sleep"]

print("\nREGRESSION EQUATION")
print(f"Irritation = {intercept:.4f} + ({slope:.4f} * Sleep)")

print("\nMODEL PERFORMANCE")
print(f"R-squared: {model.rsquared:.4f}")
print(f"Adjusted R-squared: {model.rsquared_adj:.4f}")

# Estimate irritation for different sleep durations
new_data = pd.DataFrame({
    "const": [1, 1, 1, 1, 1],
    "sleep": [5, 6, 7, 8, 9]
})

new_data["Predicted Irritation"] = model.predict(new_data)

print("\nPREDICTED IRRITATION")
print(new_data[["sleep", "Predicted Irritation"]])

# Save regression report
(folder / "reports" / "regression_report.txt").write_text(
    model.summary().as_text(),
    encoding="utf-8"
)

# Save predictions
new_data.to_csv(
    folder / "reports" / "regression_predictions.csv",
    index=False
)

# Draw regression graph
plt.figure(figsize=(10, 6))

sns.regplot(data=data, x="sleep", y="irr")

plt.title("Linear Regression: Sleep vs Irritation")
plt.xlabel("Sleep Hours")
plt.ylabel("Irritation Hours")
plt.tight_layout()

plt.savefig(folder / "visualizations" / "regression_plot.png", dpi=300)

print("\nRegression analysis completed successfully!")

plt.show()
