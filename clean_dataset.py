import pandas as pd
from pathlib import Path

file = next(Path("datasets").rglob("*.xlsx"))
df = pd.read_excel(file)

print("Original Shape:", df.shape)

# Remove personal information and unnecessary fields
df = df.drop(columns=[
    "ID",
    "Email",
    "Name",
    "Gender",
    "Which region or state are you from?"
])

# Rename columns
df = df.rename(columns={
    "Age (Years)": "Age",
    "(Semester)": "Semester",
    "Which of the following career fields are you most interested in?":
        "Career_Preference",
    **{i: f"Q{i}" for i in range(1, 11)}
})

# Clean invalid ages
df["Age"] = pd.to_numeric(
    df["Age"], errors="coerce"
)

df["Age"] = df["Age"].where(
    df["Age"].between(16, 80)
)

# Convert semester into numerical values
df["Semester"] = (
    df["Semester"].str.extract(r"(\d+)")[0].astype(int)
)

# Standardize career categories
career_mapping = {
    "organized": "Developer / Engineer",
    "curious": "Research / Innovation",
    "calm": "Cybersecurity Analyst",
    "outgoing": "Management / Coordination",
    "empathetic": "Design / Human Interaction"
}

df["Career_Preference"] = (
    df["Career_Preference"]
    .str.strip()
    .str.lower()
    .str.extract(r"^(\w+)")[0]
    .map(career_mapping)
)

# Validate personality questionnaire responses
questions = [f"Q{i}" for i in range(1, 11)]

for col in questions:
    df[col] = pd.to_numeric(df[col], errors="coerce")

valid = df[questions].isin([1, 2, 3, 4, 5]).all(axis=1)

df = df[valid].dropna(
    subset=["Career_Preference"]
).copy()

print("\nCleaned Shape:", df.shape)

print("\nInvalid or Missing Ages:", df["Age"].isna().sum())

print("\nCareer Distribution:")
print(df["Career_Preference"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nRepeated Personality Response Patterns:",
      df.duplicated(subset=questions).sum())

df.to_csv(
    "datasets/cleaned_career_data.csv",
    index=False
)

print("\nDataset cleaned successfully!")