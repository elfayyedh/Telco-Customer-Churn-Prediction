import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score,recall_score,f1_score,fbeta_score,confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype("string").str.strip(),errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Separate test data first
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Split training data into sub-training and validation
X_subtrain, X_val, y_subtrain, y_val = train_test_split( X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

print("DATA DISTRIBUTION")
print(f"Sub-training data : {len(X_subtrain)}")
print(f"Validation data   : {len(X_val)}")
print(f"Test data         : {len(X_test)}")

# Preprocessing pipeline
def create_preprocessor():
    numerical_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()
    
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])
    return preprocessor

# Define models to train
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Logistic Regression Balanced": LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced"
    )
}

thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
results = []

for model_name, classifier in models.items():
    print(f"\nTraining: {model_name}")
    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier)
    ])
    pipeline.fit(X_subtrain, y_subtrain)

    # Get probability of Churn = Yes
    y_val_proba = pipeline.predict_proba(X_val)[:, 1]

    # Evaluate different thresholds
    for threshold in thresholds:
        y_val_pred = (y_val_proba >= threshold).astype(int)
        precision = precision_score(y_val, y_val_pred, zero_division=0)
        recall = recall_score(y_val, y_val_pred, zero_division=0 )
        f1 = f1_score(y_val, y_val_pred, zero_division=0)
        f2 = fbeta_score(y_val, y_val_pred, beta=2, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_val, y_val_pred, labels=[0, 1]).ravel()
        predicted_churn_rate = (tp + fp) / len(y_val)

        results.append({
            "Model": model_name,
            "Threshold": threshold,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "F2-Score": f2,
            "True Positive": tp,
            "False Negative": fn,
            "Predicted Churn Rate": predicted_churn_rate
        })

# Results DataFrame
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by=["Recall", "Precision"], ascending=[False, False])

print("\nVALIDATION RESULTS")
print(results_df.to_string(index=False))

# Save results to CSV
output_path = REPORT_DIR / "optimization_validation_results.csv"
results_df.to_csv(output_path, index=False)
print(f"\nResults saved to: {output_path}")