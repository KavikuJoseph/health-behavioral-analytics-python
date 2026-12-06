
import subprocess
import sys
import os
from pathlib import Path

# Locate the portfolio folder
root = Path(__file__).resolve().parent

# Create reports folder if necessary
(root / "reports").mkdir(exist_ok=True)

# Chronological execution order
scripts = [
    "analysis.py",
    "statistics_analysis.py",
    "visualization.py",
    "advanced_visualization.py",
    "correlation_analysis.py",
    "hypothesis_testing.py",
    "regression_analysis.py",
    "multiple_regression.py",
    "regression_diagnostics.py",
    "anova_analysis.py",
    "logistic_regression.py",
    "machine_learning.py",
    "cross_validation.py",
    "hyperparameter_tuning.py"
]

# Prevent graph windows from blocking execution
env = os.environ.copy()
env["MPLBACKEND"] = "Agg"
env["PYTHONIOENCODING"] = "utf-8"

passed = 0
failed = 0
results = []

print("=" * 60)
print("HEALTH ANALYTICS PROJECT - AUTOMATED TESTING")
print("=" * 60)

for number, script in enumerate(scripts, start=1):

    print(f"\n[{number}/{len(scripts)}] Running {script}", flush=True)

    path = root / "scripts" / script

    result = subprocess.run(
        [sys.executable, str(path)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if result.returncode == 0:
        print("STATUS: PASSED")
        passed += 1
        results.append(f"{script}: PASSED")

    else:
        print("STATUS: FAILED")
        print(result.stderr)
        failed += 1
        results.append(f"{script}: FAILED\n{result.stderr}")

        print("Testing stopped. Fix this error first.")
        break

# Display final results
summary = (
    f"\nTotal scripts: {len(scripts)}\n"
    f"Passed: {passed}\n"
    f"Failed: {failed}\n"
    f"Not tested: {len(scripts) - passed - failed}"
)

print("\n" + "=" * 60)
print("FINAL PROJECT TEST RESULTS")
print("=" * 60)

print(summary)

# Save testing report
report = root / "reports" / "project_test_report.txt"

report.write_text(
    "\n".join(results) + "\n" + summary,
    encoding="utf-8"
)

if passed == len(scripts):
    print("\nALL TESTS PASSED SUCCESSFULLY!")

else:
    print("\nPROJECT REQUIRES CORRECTIONS.")

print("\nTesting report saved.")

sys.exit(1 if failed else 0)
