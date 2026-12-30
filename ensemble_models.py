import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    VotingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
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


# 1. Random Forest
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)


# 2. AdaBoost
ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(
        max_depth=1,
        random_state=42
    ),
    n_estimators=100,
    learning_rate=0.5,
    random_state=42
)


# 3. Gradient Boosting
gb = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=2,
    random_state=42
)


# 4. Logistic Regression for voting
lr = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=2000,
        random_state=42
    )
)


# 5. Soft Voting Classifier
voting = VotingClassifier(
    estimators=[
        ("rf", rf),
        ("gb", gb),
        ("lr", lr)
    ],
    voting="soft"
)


models = {
    "Random Forest": rf,
    "AdaBoost": ada,
    "Gradient Boosting": gb,
    "Soft Voting": voting
}

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1_macro"
}

Path("models").mkdir(exist_ok=True)

results = []

for name, model in models.items():

    print("\nTraining:", name)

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

    # Train on complete training dataset
    model.fit(X, y)

    # Save trained ensemble
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        f"models/{filename}.pkl"
    )


comparison = pd.DataFrame(results)

print("\nEnsemble Model Comparison:")
print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    "results/ensemble_comparison.csv",
    index=False
)

best = comparison.loc[
    comparison["Macro_F1"].idxmax()
]

print("\nBest Ensemble by Macro F1:")
print(best["Model"])
print("Macro F1:", round(best["Macro_F1"], 4))

print("\nEnsemble model training completed successfully!")