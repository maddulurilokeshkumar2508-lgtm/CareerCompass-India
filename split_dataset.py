import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

df = pd.read_csv("datasets/cleaned_career_data.csv")

questions = [f"Q{i}" for i in range(1, 11)]

X = df[questions]
y = df["Career_Preference"]

# Group identical response patterns
groups = pd.util.hash_pandas_object(
    X, index=False
)

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups)
)

train = df.iloc[train_index].copy()
test = df.iloc[test_index].copy()

overlap = (
    set(groups.iloc[train_index]) &
    set(groups.iloc[test_index])
)

assert len(overlap) == 0

assert train["Career_Preference"].nunique() == 5
assert test["Career_Preference"].nunique() == 5

# Save model datasets
columns = questions + ["Career_Preference"]

train[columns].to_csv(
    "datasets/train_career.csv",
    index=False
)

test[columns].to_csv(
    "datasets/test_career.csv",
    index=False
)

print("Total Records:", len(df))
print("Training Records:", len(train))
print("Testing Records:", len(test))

print("\nTraining Distribution:")
print(train["Career_Preference"].value_counts())

print("\nTesting Distribution:")
print(test["Career_Preference"].value_counts())

print("\nOverlapping Response Patterns:", len(overlap))

print("\nDataset splitting completed successfully!")