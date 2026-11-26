import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "final_churn_model.joblib"

# Model configuration
THRESHOLD = 0.30
model = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")

# Load dataset
df = pd.read_csv(DATA_PATH)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype("string").str.strip(), errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("DATA DISTRIBUTION")
print(f"Training data : {len(X_train)}")
print(f"Testing data  : {len(X_test)}")

# Preprocessing pipeline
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

# Create the final pipeline with preprocessing and model
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])
print("\nTraining Final Model...")

pipeline.fit(X_train, y_train)

print("Training completed!")

# Get prediction probabilities
y_proba = pipeline.predict_proba(X_test)[:, 1]

# Apply selected threshold
y_pred = (y_proba >= THRESHOLD).astype(int)

# Model evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
f2 = fbeta_score(y_test, y_pred, beta=2, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)

# Print evaluation results
print("\nFINAL MODEL RESULTS")
print(f"Threshold : {THRESHOLD:.2f}")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")
print(f"F2-Score  : {f2:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")
print(f"PR-AUC    : {pr_auc:.4f}")
print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"], zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nCONFUSION MATRIX")
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["No Churn", "Churn"])
disp.plot(cmap="Blues", values_format="d") 
plt.title("Final Model - Confusion Matrix")
plt.tight_layout()
plt.savefig(REPORT_DIR / "final_confusion_matrix.png", dpi=300)
plt.close()

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"Logistic Regression Balanced (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Final Model - ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(REPORT_DIR / "final_roc_curve.png", dpi=300)
plt.close()

# Save final model metrics to CSV
metrics_df = pd.DataFrame([{
    "Model": "Logistic Regression Balanced",
    "Threshold": THRESHOLD,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-Score": f1,
    "F2-Score": f2,
    "ROC-AUC": roc_auc,
    "PR-AUC": pr_auc
}])

metrics_df.to_csv(REPORT_DIR / "final_model_metrics.csv", index=False)

# Save the final model and preprocessing pipeline
joblib.dump(
    {
        "pipeline": pipeline,
        "threshold": THRESHOLD
    },
    MODEL_PATH
)

print("\nFINAL MODEL SAVED")
print(MODEL_PATH)
print("\nREPORTS SAVED")
print(REPORT_DIR)