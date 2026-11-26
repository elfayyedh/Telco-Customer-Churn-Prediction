import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "models" / "final_churn_model.joblib"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype("string").str.strip(), errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Feature and target separation
X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("DATA DISTRIBUTION")
print(f"Training data : {len(X_train)}")
print(f"Test data     : {len(X_test)}")

# Load the final model and preprocessing pipeline
saved_model = joblib.load(MODEL_PATH)
pipeline = saved_model["pipeline"]
threshold = saved_model["threshold"]
print("\nFinal model loaded successfully.")
print(f"Classification threshold: {threshold}")

# Generate predictions and probabilities for the test set
probabilities = pipeline.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

results = X_test.copy()
results["CustomerID"] = df.loc[X_test.index, "customerID"]
results["Actual"] = y_test
results["Predicted"] = predictions
results["Churn Probability"] = probabilities
results["Error Type"] = "Correct"

results.loc[
    (results["Actual"] == 0) & (results["Predicted"] == 1),
    "Error Type"
] = "False Positive"

results.loc[
    (results["Actual"] == 1) & (results["Predicted"] == 0),
    "Error Type"
] = "False Negative"

results.loc[
    (results["Actual"] == 1) & (results["Predicted"] == 1),
    "Error Type"
] = "True Positive"

results.loc[
    (results["Actual"] == 0) & (results["Predicted"] == 0),
    "Error Type"
] = "True Negative"

# Confusion matrix
tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

print("\nCONFUSION MATRIX")
print(f"True Negative  : {tn}")
print(f"False Positive : {fp}")
print(f"False Negative : {fn}")
print(f"True Positive  : {tp}")

# Separate false positive and false negative cases for further analysis
false_positive = results[results["Error Type"] == "False Positive"].copy()
false_negative = results[results["Error Type"] == "False Negative"].copy()
false_positive.to_csv(REPORT_DIR / "false_positive_cases.csv", index=False)
false_negative.to_csv(REPORT_DIR / "false_negative_cases.csv", index=False)

print("\nERROR DISTRIBUTION")
print(f"False Positive : {len(false_positive)}")
print(f"False Negative : {len(false_negative)}")

# Numerical feature analysis
numerical_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

error_groups = results[
    results["Error Type"].isin([
        "False Positive",
        "False Negative",
        "True Positive",
        "True Negative"
    ])
]

numerical_summary = error_groups.groupby("Error Type")[numerical_features].mean().round(2)
print("\nAVERAGE NUMERICAL FEATURES BY ERROR TYPE")
print(numerical_summary)
numerical_summary.to_csv(REPORT_DIR / "error_analysis_numerical.csv", index=True)

# Categorical feature analysis
categorical_features = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "OnlineSecurity",
    "TechSupport"
]

for feature in categorical_features:
    print(f"\n{feature.upper()} DISTRIBUTION")
    distribution = pd.crosstab(
        error_groups["Error Type"],
        error_groups[feature],
        normalize="index"
    ) * 100
    distribution = distribution.round(2)
    print(distribution)
    distribution.to_csv(REPORT_DIR / f"error_analysis_{feature.lower()}.csv")

# Display top 10 false positive cases
print("\nTOP 10 FALSE POSITIVE CASES")
print(
    false_positive[
        [
            "CustomerID",
            "tenure",
            "Contract",
            "MonthlyCharges",
            "TotalCharges",
            "Churn Probability"
        ]
    ]
    .sort_values(by="Churn Probability", ascending=False)
    .head(10)
    .to_string(index=False)
)

# Display top 10 false negative cases
print("\nFALSE NEGATIVE CASES")
print(
    false_negative[
        [
            "CustomerID",
            "tenure",
            "Contract",
            "MonthlyCharges",
            "TotalCharges",
            "Churn Probability"
        ]
    ]
    .sort_values(by="Churn Probability", ascending=True)
    .to_string(index=False)
)

# Save all predictions with error types to CSV
results.to_csv(
    REPORT_DIR / "error_analysis_all_predictions.csv",
    index=False
)
print("\nError analysis completed successfully.")