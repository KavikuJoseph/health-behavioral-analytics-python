
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# Locate project folder
folder = Path(__file__).resolve().parent.parent

# Load cleaned dataset
df = pd.read_csv(folder / "data" / "cleaned_health_data.csv")

df["date"] = pd.to_datetime(df["date"])

# Select independent variables
features = ["sleep", "screen", "exercise"]

data = df[
    ["date"] + features + ["irr"]
].dropna().copy()

# Sort chronologically
data = data.sort_values("date").reset_index(drop=True)

# Create dependent variable
data["target"] = (data["irr"] >= 1.5).astype(int)

X = data[features]
y = data["target"]

# Chronological train-test split
split = int(len(data) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("\nDATA SPLITTING")
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

print("\nTRAINING CLASS DISTRIBUTION")
print(y_train.value_counts())

print("\nTESTING CLASS DISTRIBUTION")
print(y_test.value_counts())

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

# Train and evaluate each model
for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    # AUC requires both classes in test data
    if y_test.nunique() == 2:
        auc = roc_auc_score(y_test, probabilities)
    else:
        auc = float("nan")

    print(f"\n{name.upper()}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    print("Confusion matrix:")
    print(confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "ROC-AUC": auc
    })

# Create comparison table
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.round(4).to_string(index=False))

# Save results
results_df.to_csv(
    folder / "reports" / "machine_learning_results.csv",
    index=False
)

# Graph 1: Model comparison
plt.figure(figsize=(11, 6))

results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1-score"]
].plot(kind="bar", ax=plt.gca())

plt.title("Machine Learning Model Comparison")
plt.ylabel("Performance Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "model_comparison.png",
    dpi=300
)

# Graph 2: Random forest feature importance
forest = models["Random Forest"]

importance = pd.DataFrame({
    "Feature": features,
    "Importance": forest.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\nRANDOM FOREST FEATURE IMPORTANCE")
print(importance)

plt.figure(figsize=(9, 6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest Feature Importance")
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "feature_importance.png",
    dpi=300
)

importance.to_csv(
    folder / "reports" / "feature_importance.csv",
    index=False
)

print("\nMachine learning analysis completed!")

plt.show()
