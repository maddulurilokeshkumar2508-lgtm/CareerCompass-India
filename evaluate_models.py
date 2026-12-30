import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load datasets
train = pd.read_csv("datasets/train_career.csv")
test = pd.read_csv("datasets/test_career.csv")

questions = [f"Q{i}" for i in range(1, 11)]

X_train = train[questions]
y_train = train["Career_Preference"]

X_test = test[questions]
y_test = test["Career_Preference"]

# Baseline models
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

for model in models.values():
    model.fit(X_train, y_train)

# Load ensemble models
for name in [
    "Random Forest",
    "AdaBoost",
    "Gradient Boosting",
    "Soft Voting"
]:

    filename = name.lower().replace(" ", "_")

    models[name] = joblib.load(
        f"models/{filename}.pkl"
    )


# Select model using validation results only
baseline = pd.read_csv(
    "results/baseline_comparison.csv"
)

ensemble = pd.read_csv(
    "results/ensemble_comparison.csv"
)

validation = pd.concat(
    [baseline, ensemble],
    ignore_index=True
)

best_name = validation.loc[
    validation["Macro_F1"].idxmax(),
    "Model"
]

best_model = models[best_name]

validation.to_csv(
    "results/validation_comparison.csv",
    index=False
)

# Evaluate all models using unseen test records
results = []

for name, model in models.items():

    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(
            y_test, predictions
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "Macro_Precision": precision_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "Macro_Recall": recall_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "Macro_F1": f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )
    })

comparison = pd.DataFrame(results)

print("\nFinal Test Model Comparison:")
print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    "results/final_model_comparison.csv",
    index=False
)

# Model comparison chart
comparison.set_index("Model")[
    ["Accuracy", "Balanced_Accuracy", "Macro_F1"]
].plot(
    kind="barh",
    figsize=(11, 8),
    color=["#2563EB", "#10B981", "#F59E0B"]
)

plt.title("Baseline and Ensemble Model Comparison")
plt.xlabel("Performance Score")
plt.tight_layout()

plt.savefig(
    "results/final_model_comparison.png",
    dpi=200
)

plt.close()


# Selected model evaluation
predictions = best_model.predict(X_test)

print("\nSelected Model:", best_name)

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

report = classification_report(
    y_test,
    predictions,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).T.to_csv(
    "results/classification_report.csv"
)


# Confusion matrix
labels = [
    "Cybersecurity Analyst",
    "Design / Human Interaction",
    "Developer / Engineer",
    "Management / Coordination",
    "Research / Innovation"
]

short_labels = [
    "Cybersecurity",
    "Design",
    "Developer",
    "Management",
    "Research"
]

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=short_labels,
    yticklabels=short_labels
)

plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted Career")
plt.ylabel("Actual Career")
plt.xticks(rotation=0)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=200
)

plt.close()


# Save selected model
joblib.dump(
    best_model,
    "models/best_career_model.pkl"
)

print("\nFinal model evaluation completed successfully!")
print("Selected model saved successfully!")