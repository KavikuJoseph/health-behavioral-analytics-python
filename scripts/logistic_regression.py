
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_curve,
    roc_auc_score
)

# Locate project folder
folder = Path(__file__).resolve().parent.parent

# Load cleaned dataset
df = pd.read_csv(folder / "data" / "cleaned_health_data.csv")

# Select variables
predictors = ["sleep", "screen", "exercise"]

data = df[["date"] + predictors + ["irr"]].dropna().copy()

# Create binary dependent variable
data["high_irritation"] = (
    data["irr"] >= 1.5
).astype(int)

print("\nIRRITATION CATEGORIES")
print(data["high_irritation"].value_counts())

# Define independent variables
X = sm.add_constant(data[predictors])

# Define dependent variable
Y = data["high_irritation"]

# Fit logistic regression model
model = sm.Logit(Y, X).fit(disp=False)

print("\nLOGISTIC REGRESSION RESULTS")
print(model.summary())

# Calculate odds ratios
odds_ratios = np.exp(model.params)

print("\nODDS RATIOS")
print(odds_ratios.round(4))

# Calculate confidence intervals
confidence = np.exp(model.conf_int())
confidence.columns = ["Lower 95%", "Upper 95%"]

print("\nODDS RATIO CONFIDENCE INTERVALS")
print(confidence.round(4))

# Estimate probabilities
data["probability"] = model.predict(X)

# Convert probabilities into predictions
data["predicted_class"] = (
    data["probability"] >= 0.5
).astype(int)

# Confusion matrix
cm = confusion_matrix(
    Y, data["predicted_class"]
)

print("\nCONFUSION MATRIX")
print(cm)

# Calculate accuracy
accuracy = accuracy_score(
    Y, data["predicted_class"]
)

print("\nMODEL ACCURACY (TRAINING DATA)")
print(f"{accuracy * 100:.2f}%")

# Classification report
print("\nCLASSIFICATION REPORT")
print(classification_report(
    Y,
    data["predicted_class"],
    zero_division=0
))

# ROC and AUC
fpr, tpr, thresholds = roc_curve(
    Y, data["probability"]
)

auc = roc_auc_score(
    Y, data["probability"]
)

print(f"\nROC-AUC: {auc:.4f}")

# GRAPH 1: Confusion matrix
plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Low", "High"],
    yticklabels=["Low", "High"]
)

plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted Irritation")
plt.ylabel("Actual Irritation")
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "confusion_matrix.png",
    dpi=300
)

# GRAPH 2: ROC curve
plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"AUC = {auc:.3f}"
)

plt.plot([0, 1], [0, 1], "r--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "roc_curve.png",
    dpi=300
)

# GRAPH 3: Sleep and predicted probability
sleep_values = np.linspace(
    data["sleep"].min(),
    data["sleep"].max(),
    100
)

scenario = pd.DataFrame({
    "const": 1.0,
    "sleep": sleep_values,
    "screen": data["screen"].mean(),
    "exercise": data["exercise"].mean()
})

probabilities = model.predict(scenario)

plt.figure(figsize=(9, 6))

plt.plot(sleep_values, probabilities)
plt.axhline(0.5, color="red", linestyle="--")

plt.title("Sleep and Probability of High Irritation")
plt.xlabel("Sleep Hours")
plt.ylabel("Probability")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "irritation_probability.png",
    dpi=300
)

# Save results
data.to_csv(
    folder / "reports" / "logistic_predictions.csv",
    index=False
)

(folder / "reports" / "logistic_report.txt").write_text(
    model.summary().as_text(),
    encoding="utf-8"
)

print("\nLogistic regression completed successfully!")

plt.show()
