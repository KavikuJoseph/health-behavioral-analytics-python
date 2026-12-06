
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Locate our project folder
folder = Path(__file__).resolve().parent.parent

# Load cleaned data
df = pd.read_csv(folder / "data" / "cleaned_health_data.csv")

# Convert date column
df["date"] = pd.to_datetime(df["date"])

# Create a graph
plt.figure(figsize=(12, 6))

# Plot sleep hours against date
plt.plot(
    df["date"],
    df["sleep"],
    color="blue",
    marker="o",
    label="Sleep hours"
)

# Add reference line
plt.axhline(
    y=7,
    color="red",
    linestyle="--",
    label="7-hour reference"
)

# Label the graph
plt.title("Daily Sleep Analysis")
plt.xlabel("Date")
plt.ylabel("Sleep Hours")

plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()

# Save the graph
plt.savefig(folder / "visualizations" / "sleep_analysis.png", dpi=300)

# Display the graph
plt.show()
