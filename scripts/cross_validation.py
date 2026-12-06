
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.base import clone

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Locate project folder
folder = Path(__file__).resolve().parent.parent

# Load cleaned dataset
df = pd.read_csv(folder / "data" / "cleaned_health_data.csv")

df["date"] = pd.to_datetime(df["date"])

# Select features
features = ["sleep", "screen", "exercise"]

data = df[
    ["date"] + features + ["irr"]
].dropna().copy()

# Sort observations chronologically
data = data.sort_values("date").reset_index(drop=True)

# Create binary target
data["target"] = (data["irr"] >= 1.5).astype(int)

X = data[features]
y = data["target"]

# Create five chronological folds
tscv = TimeSeriesSplit(n_splits=5)

# Define machine learning models
models = {
    "Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=4,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        min_samples_leaf=4,
        random_state=42
    )
}

results = []

# Evaluate each chronological fold
for fold, (train_index, test_index) in enumerate(
    tscv.split(X), start=1
):

    X_train = X.iloc[train_index]
    X_test = X.iloc[test_index]

    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

    print(f"\nFOLD {fold}")
    print("Training size:", len(X_train))
    print("Testing size:", len(X_test))

    # Skip folds with only one training class
    if y_train.nunique() < 2:
        print("Skipped: only one training class.")
        continue

    for name, model in models.items():

        # Create a fresh model for each fold
        estimator = clone(model)

        # Train model
        estimator.fit(X_train, y_train)

        # Generate predictions
        predictions = estimator.predict(X_test)

        probabilities = estimator.predict_proba(
            X_test
        )[:, 1]

        # Calculate performance metrics
        accuracy = accuracy_score(
            y_test, predictions
        )

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        if y_test.nunique() == 2:
            auc = roc_auc_score(
                y_test, probabilities
            )
        else:
            auc = np.nan

        print(f"{name}: Accuracy = {accuracy:.4f}")

        results.append({
            "Fold": fold,
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "ROC-AUC": auc
        })

# Create results table
results_df = pd.DataFrame(results)

# Calculate average model performance
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC"
]

summary = results_df.groupby(
    "Model"
)[metrics].mean()

# Calculate accuracy variability
summary["Accuracy SD"] = results_df.groupby(
    "Model"
)["Accuracy"].std()

# Rank models using average F1-score
summary = summary.sort_values(
    "F1-score", ascending=False
)

print("\nCROSS-VALIDATION RESULTS")
print(summary.round(4).to_string())

print("\nHIGHEST MEAN F1-SCORE")
print(summary.index[0])

# Save results
results_df.to_csv(
    folder / "reports" / "cross_validation_results.csv",
    index=False
)

summary.to_csv(
    folder / "reports" / "cross_validation_summary.csv"
)

# GRAPH 1: Average performance
summary[
    ["Accuracy", "Precision", "Recall", "F1-score"]
].plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Average Cross-Validation Performance")
plt.ylabel("Performance Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "cross_validation_comparison.png",
    dpi=300
)

# GRAPH 2: Accuracy across folds
plt.figure(figsize=(10, 6))

sns.lineplot(
    data=results_df,
    x="Fold",
    y="Accuracy",
    hue="Model",
    marker="o"
)

plt.title("Model Accuracy Across Folds")
plt.ylabel("Accuracy")
plt.xticks(range(1, 6))
plt.ylim(0, 1.05)
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "cross_validation_stability.png",
    dpi=300
)

# GRAPH 3: Accuracy variability
plt.figure(figsize=(10, 6))

sns.boxplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Machine Learning Model Stability")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "model_stability_boxplot.png",
    dpi=300
)

print("\nCross-validation completed successfully!")

plt.show()
