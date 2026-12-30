import pandas as pd
from pathlib import Path

# Locate the Excel dataset
files = list(Path("datasets").rglob("*.xlsx"))

if len(files) != 1:
    raise ValueError("Expected exactly one Excel dataset.")

file = files[0]
df = pd.read_excel(file)

print("Dataset File:", file.name)
print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# Career preference distribution
target = (
    "Which of the following career fields "
    "are you most interested in?"
)

print("\nCareer Preferences:")
print(df[target].value_counts())

print("\nAge Distribution:")
print(df["Age (Years)"].value_counts())

print("\nSemester Distribution:")
print(df["(Semester)"].value_counts())

print("\nPersonality Question Statistics:")
print(df[list(range(1, 11))].describe().round(2))

print("\nDataset inspection completed successfully!")
