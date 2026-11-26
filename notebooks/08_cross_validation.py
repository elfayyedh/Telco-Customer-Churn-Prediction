import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "models" / "final_churn_model.joblib"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
RANDOM_STATE = 42
N_SPLITS = 5
THRESHOLD = 0.30

df = pd.read_csv(DATA_PATH)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype("string").str.strip(),errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)
X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
print("DATA DISTRIBUTION")
print(f"Training data : {len(X_train)}")
print(f"Test data     : {len(X_test)}")

# Load the final model and preprocessing pipeline
saved_model = joblib.load(MODEL_PATH)
pipeline = saved_model["pipeline"]
print("\nFinal model loaded successfully.")
print(f"Classification threshold: {THRESHOLD}")

# Custom scoring functions for cross-validation
def get_predictions(estimator, X):
    probabilities = estimator.predict_proba(X)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)
    return probabilities, predictions

def precision_at_threshold(estimator, X, y):
    _, predictions = get_predictions(estimator, X)
    return precision_score(y, predictions, zero_division=0)

def recall_at_threshold(estimator, X, y):
    _, predictions = get_predictions(estimator, X)
    return recall_score(y, predictions, zero_division=0)

def f1_at_threshold(estimator, X, y):
    _, predictions = get_predictions(estimator, X)
    return f1_score(y, predictions, zero_division=0)

def f2_at_threshold(estimator, X, y):
    _, predictions = get_predictions(estimator, X)
    return fbeta_score(y, predictions, beta=2, zero_division=0)


def roc_auc_scorer(estimator, X, y):
    probabilities = estimator.predict_proba(X)[:, 1]
    return roc_auc_score(y, probabilities)


def pr_auc_scorer(estimator, X, y):
    probabilities = estimator.predict_proba(X)[:, 1]
    return average_precision_score(y, probabilities)


scoring = {
    "precision": precision_at_threshold,
    "recall": recall_at_threshold,
    "f1": f1_at_threshold,
    "f2": f2_at_threshold,
    "roc_auc": roc_auc_scorer,
    "pr_auc": pr_auc_scorer
}


# Stratified K-Fold Cross-Validation
cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

print("\nStarting 5-Fold Cross-Validation...")

cv_results = cross_validate(
    estimator=pipeline,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False,
    n_jobs=-1
)

# Display results per fold
fold_results = pd.DataFrame({
    "Fold": range(1, N_SPLITS + 1),
    "Precision": cv_results["test_precision"],
    "Recall": cv_results["test_recall"],
    "F1-Score": cv_results["test_f1"],
    "F2-Score": cv_results["test_f2"],
    "ROC-AUC": cv_results["test_roc_auc"],
    "PR-AUC": cv_results["test_pr_auc"]
})

print("\nCROSS-VALIDATION RESULTS PER FOLD")
print(fold_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# Calculate mean and standard deviation for each metric
metric_columns = [
    "Precision",
    "Recall",
    "F1-Score",
    "F2-Score",
    "ROC-AUC",
    "PR-AUC"
]

summary_results = pd.DataFrame({
    "Metric": metric_columns,
    "Mean": [
        fold_results[col].mean()
        for col in metric_columns
    ],
    "Standard Deviation": [
        fold_results[col].std(ddof=1)
        for col in metric_columns
    ]
})

print("\nCROSS-VALIDATION SUMMARY")
print(summary_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# Save cross-validation results to CSV
fold_results.to_csv(REPORT_DIR / "cross_validation_results.csv", index=False)
summary_results.to_csv(REPORT_DIR / "cross_validation_summary.csv", index=False)
print("\nCross-validation completed successfully.")