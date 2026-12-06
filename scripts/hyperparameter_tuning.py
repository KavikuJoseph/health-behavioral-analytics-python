
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import (
    GridSearchCV,
    TimeSeriesSplit
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import make_scorer, f1_score

# STEP 1: Locate project folder
folder = Path(__file__).resolve().parent.parent

# STEP 2: Load cleaned data
df = pd.read_csv(
    folder / "data" / "cleaned_health_data.csv"
)

df["date"] = pd.to_datetime(df["date"])

# STEP 3: Select features
features = ["sleep", "screen", "exercise"]

data = df[
    ["date"] + features + ["irr"]
].dropna().copy()

data = data.sort_values(
    "date"
).reset_index(drop=True)

# STEP 4: Create binary target
data["target"] = (
    data["irr"] >= 1.5
).astype(int)

X = data[features]
y = data["target"]

# STEP 5: Chronological cross-validation
tscv = TimeSeriesSplit(n_splits=5)

# STEP 6: Define scoring method
scorer = make_scorer(
    f1_score,
    zero_division=0
)

# STEP 7: Logistic regression
logistic = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

logistic_params = {
    "logisticregression__C": [
        0.01, 0.1, 1, 10
    ],
    "logisticregression__class_weight": [
        None, "balanced"
    ]
}

# STEP 8: Decision tree
tree = DecisionTreeClassifier(
    random_state=42
)

tree_params = {
    "max_depth": [2, 3, 5],
    "min_samples_leaf": [2, 4, 6],
    "criterion": ["gini", "entropy"]
}

# STEP 9: Random forest
forest = RandomForestClassifier(
    random_state=42
)

forest_params = {
    "n_estimators": [50, 100, 200],
    "max_depth": [2, 3, 5],
    "min_samples_leaf": [2, 4, 6],
    "max_features": ["sqrt", None]
}

# Combine models and parameter grids
configurations = {
    "Logistic Regression": (
        logistic, logistic_params
    ),
    "Decision Tree": (
        tree, tree_params
    ),
    "Random Forest": (
        forest, forest_params
    )
}

results = []

# STEP 10: Perform grid search
for name, (model, params) in configurations.items():

    print(f"\nOPTIMIZING {name.upper()}")

    grid = GridSearchCV(
        estimator=model,
        param_grid=params,
        cv=tscv,
        scoring=scorer,
        n_jobs=-1,
        refit=True,
        verbose=1
    )

    grid.fit(X, y)

    print("\nBest parameters:")
    print(grid.best_params_)

    print(
        f"Best CV F1-score: "
        f"{grid.best_score_:.4f}"
    )

    results.append({
        "Model": name,
        "Best F1-score": grid.best_score_,
        "Best Parameters": str(
            grid.best_params_
        ),
        "Configurations Tested": len(
            grid.cv_results_["params"]
        )
    })

    # Save detailed grid search results
    filename = name.lower().replace(
        " ", "_"
    )

    pd.DataFrame(
        grid.cv_results_
    ).to_csv(
        folder / "reports" / f"{filename}_grid_results.csv",
        index=False
    )

# STEP 11: Create comparison table
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Best F1-score",
    ascending=False
)

print("\nHYPERPARAMETER TUNING RESULTS")
print(results_df.to_string(index=False))

print("\nBEST MODEL CONFIGURATION")
print(results_df.iloc[0])

# STEP 12: Save summary
results_df.to_csv(
    folder / "reports" / "hyperparameter_results.csv",
    index=False
)

# STEP 13: Compare before and after tuning
previous_scores = {
    "Logistic Regression": 0.6021,
    "Decision Tree": 0.6021,
    "Random Forest": 0.5763
}

comparison = results_df[
    ["Model", "Best F1-score"]
].copy()

comparison["Before Tuning"] = (
    comparison["Model"].map(previous_scores)
)

comparison = comparison.rename(
    columns={
        "Best F1-score": "After Tuning"
    }
)

comparison = comparison.set_index("Model")

comparison[
    ["Before Tuning", "After Tuning"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Model Performance Before and After Tuning")
plt.ylabel("Cross-Validation F1-score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    folder / "visualizations" / "tuning_comparison.png",
    dpi=300
)

print("\nHyperparameter tuning completed!")

plt.show()
