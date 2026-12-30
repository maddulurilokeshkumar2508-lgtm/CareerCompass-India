import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate
)

train = pd.read_csv("datasets/train_career.csv")

questions = [f"Q{i}" for i in range(1, 11)]

X = train[questions]
y = train["Career_Preference"]

groups = pd.util.hash_pandas_object(
    X, index=False
)

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = {
    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            random_state=42
        )
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    )
}

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1_macro"
}

results = []

for name, model in models.items():

    scores = cross_validate(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=scoring,
        return_train_score=True
    )

    results.append({
        "Model": name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Balanced_Accuracy":
            scores["test_balanced_accuracy"].mean(),
        "Macro_F1": scores["test_f1"].mean(),
        "Training_F1": scores["train_f1"].mean(),
        "Training_Time": scores["fit_time"].mean()
    })

comparison = pd.DataFrame(results)

print("\nBaseline Model Comparison:")
print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    "results/baseline_comparison.csv",
    index=False
)

print("\nBaseline model training completed successfully!")