# CareerCompass India

## Exploring Student Career Preferences Using Ensemble Machine Learning

Machine Learning Internship | Task 10 | Voidmain Technologies

## Objective

To analyse students' career preferences using ensemble
machine learning and provide educational and career guidance.

## Dataset

- Source: Mendeley Data
- Contributor: Minakshi Roy
- Students: 1,863
- Original columns: 18
- Model input features: 10
- Career categories: 5
- License: CC BY 4.0

Dataset:
https://data.mendeley.com/datasets/66j432kt4w/1

## Machine Learning Models

### Baseline Models
- Dummy Classifier
- Logistic Regression
- Decision Tree

### Ensemble Models
- Random Forest
- AdaBoost
- Gradient Boosting
- Soft Voting Classifier

## Final Test Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Dummy Classifier | 40.71% | 11.57% |
| Logistic Regression | 42.08% | 26.91% |
| Decision Tree | 39.34% | 18.32% |
| Random Forest | 44.54% | 26.37% |
| AdaBoost | 44.26% | 22.46% |
| Gradient Boosting | 45.08% | 29.40% |
| Soft Voting | 45.08% | 28.39% |

## Selected Model

Gradient Boosting was selected based on five-fold
grouped cross-validation using Macro F1.

## Dashboard Features

- Student career preferences
- Personality response analysis
- Ensemble model comparison
- Cross-validation results
- Confusion matrix
- Educational pathways
- Career development roadmaps

## Project Execution

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from Mendeley Data and extract
the Excel file into the datasets folder.

Create the datasets, results and models folders if needed.

Run:

```bash
python inspect_dataset.py
python clean_dataset.py
python eda.py
python split_dataset.py
python baseline_models.py
python ensemble_models.py
python evaluate_models.py
```

Launch the dashboard:

```bash
python -m streamlit run app.py
```

## Limitations and Privacy

- The dataset represents students from one institution.
- Prediction accuracy is limited.
- Career preferences do not guarantee career suitability.
- Career development roadmaps are illustrative guidance.
- Personal information was removed before model training.
- Raw student data is not included in the repository.

## Developed By

Madduluri Lokesh Kumar