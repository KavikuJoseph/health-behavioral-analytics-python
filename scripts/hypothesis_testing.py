
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from pathlib import Path

# Locate project folder
folder = Path(__file__).resolve().parent.parent

# Load cleaned dataset
df = pd.read_csv(folder / "data" / "cleaned_health_data.csv")

# Set significance level
alpha = 0.05

# Relationships to investigate
pairs = [
    ("sleep", "irr"),
    ("screen", "stress"),
    ("exercise", "score"),
    ("sleep", "score"),
    ("irr", "mood"),
    ("social", "sleep"),
    ("caffeine", "sleep"),
    ("water", "score")
]

results = []

print("\nHYPOTHESIS TESTING RESULTS")
print("=" * 50)

for x, y in pairs:

    # Remove missing observations
    data = df[[x, y]].dropna()

    # Pearson correlation and p-value
    r, p = pearsonr(data[x], data[y])

    # Spearman correlation
    rho, spearman_p = spearmanr(data[x], data[y])

    # Bonferroni correction for multiple tests
    adjusted_p = min(p * len(pairs), 1.0)

    # Statistical decision
    if adjusted_p <= alpha:
        decision = "Reject H0"
    else:
        decision = "Fail to reject H0"

    print(f"\n{x.upper()} VS {y.upper()}")
    print(f"Sample size: {len(data)}")
    print(f"Pearson r: {r:.4f}")
    print(f"P-value: {p:.6g}")
    print(f"Adjusted p-value: {adjusted_p:.6g}")
    print(f"Spearman rho: {rho:.4f}")
    print(f"Decision: {decision}")

    results.append({
        "Variable 1": x,
        "Variable 2": y,
        "Sample Size": len(data),
        "Pearson r": r,
        "P-value": p,
        "Adjusted P-value": adjusted_p,
        "Spearman rho": rho,
        "Spearman P-value": spearman_p,
        "Decision": decision
    })

# Create results table
results_df = pd.DataFrame(results)

# Save results
results_df.to_csv(
    folder / "reports" / "hypothesis_results.csv",
    index=False
)

print("\nHypothesis testing completed successfully!")
