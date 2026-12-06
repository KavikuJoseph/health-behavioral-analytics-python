
import pandas as pd
from pathlib import Path

# Locate the project folder
folder = Path(__file__).resolve().parent.parent

# Load cleaned dataset
df = pd.read_csv(folder / "data" / "cleaned_health_data.csv")

# Select numerical columns
numeric = df.select_dtypes(include="number")

# General statistical summary
print("\nDESCRIPTIVE STATISTICS")
print(numeric.describe().round(2).T)

# Calculate mean
print("\nMEAN")
print(numeric.mean().round(2))

# Calculate median
print("\nMEDIAN")
print(numeric.median().round(2))

# Calculate mode
print("\nMODE")
print(numeric.mode())

# Calculate variance
print("\nVARIANCE")
print(numeric.var().round(2))

# Calculate standard deviation
print("\nSTANDARD DEVIATION")
print(numeric.std().round(2))

# Calculate range
print("\nRANGE")
print(numeric.max() - numeric.min())

print("\nStatistical analysis completed!")
