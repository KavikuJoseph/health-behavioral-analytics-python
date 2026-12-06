from pathlib import Path
folder = Path(__file__).resolve().parent.parent

import pandas as pd

# Load original dataset
df = pd.read_csv(folder / "data" / "vitals-log-2026-11-30.csv")

print("ORIGINAL DATASET SIZE:")
print(df.shape)

# Remove completely empty columns
df = df.dropna(axis=1, how="all")

# Convert dates
df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")

# Remove duplicate records
df = df.drop_duplicates()

# Sort records by date
df = df.sort_values("date")

# Reset row numbering
df = df.reset_index(drop=True)

# Save cleaned dataset
df.to_csv(folder / "data" / "cleaned_health_data.csv", index=False)

print("\nCLEANED DATASET SIZE:")
print(df.shape)

print("\nCLEANED DATA:")
print(df.head())

print("\nREMAINING MISSING VALUES:")
print(df.isnull().sum())

print("\nData cleaning completed successfully!")