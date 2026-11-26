import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"

df = pd.read_csv(DATA_PATH)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype("string").str.strip(), errors="coerce")

# Handle missing values
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Define feature groups
numerical_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

main_categorical_features = [
    "Contract",
    "PaymentMethod",
    "InternetService",
    "OnlineSecurity",
    "TechSupport"
]

additional_categorical_features = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "OnlineBackup",
    "DeviceProtection",
    "StreamingTV",
    "StreamingMovies",
    "PaperlessBilling"
]

# General visualization settings
sns.set_theme(style="whitegrid")

# General information
print("\n" + "=" * 50)
print("GENERAL INFORMATION")
print("=" * 50)

print("\n=== DATASET SHAPE ===")
print(df.shape)

print("\n=== DATA TYPES ===")
print(df.dtypes)

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== DUPLICATE ROWS ===")
print(df.duplicated().sum())

print("\n=== DESCRIPTIVE STATISTICS ===")
print(df.describe())

# Churn distribution
print("\n" + "=" * 50)
print("CHURN DISTRIBUTION")
print("=" * 50)

churn_counts = df["Churn"].value_counts()
churn_percentage = (df["Churn"].value_counts(normalize=True) * 100)

print("\n=== CUSTOMER COUNT ===")
print(churn_counts)

print("\n=== CHURN PERCENTAGE ===")
print(churn_percentage.round(2))

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn", order=["No", "Yes"])
plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

# Numerical feature distribution
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, column in enumerate(numerical_features):
    sns.histplot(data=df, x=column, kde=True, bins=30, ax=axes[i])
    axes[i].set_title(f"Distribution of {column}")
    axes[i].set_xlabel(column)
    axes[i].set_ylabel("Frequency")

plt.tight_layout()
plt.show()

# Numerical feature vs churn
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, column in enumerate(numerical_features):
    sns.boxplot(data=df,x="Churn",y=column,hue="Churn",order=["No", "Yes"],hue_order=["No", "Yes"],legend=False,ax=axes[i])
    axes[i].set_title(f"{column} vs Churn")
    axes[i].set_xlabel("Churn Status")
    axes[i].set_ylabel(column)

plt.tight_layout()
plt.show()

print("\n=== NUMERICAL FEATURES BY CHURN ===")
print(df.groupby("Churn")[numerical_features].mean().round(2))

# Main categorical feature vs churn
def calculate_churn_rate(data, column):
    result = (
        data.groupby(column, dropna=False) .agg(Total_Customers=("Churn", "size"), Churn_Customers=("Churn", lambda x: (x == "Yes").sum())))

    result["Churn_Rate"] = (result["Churn_Customers"] / result["Total_Customers"] * 100)

    return result.sort_values(by="Churn_Rate", ascending=False)

print("\n" + "=" * 50)
print("MAIN CATEGORICAL FEATURES ANALYSIS")
print("=" * 50)
for column in main_categorical_features:
    result = calculate_churn_rate(df, column)
    print(f"\n=== CHURN ANALYSIS BY {column} ===")
    print(result.round(2))
    plt.figure(figsize=(9, 5))
    sns.barplot(data=result.reset_index(), x=column, y="Churn_Rate")
    plt.title(f"Churn Rate by {column}")
    plt.xlabel(column)
    plt.ylabel("Churn Rate (%)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.show()

# Additional categorical feature
print("\n" + "=" * 50)
print("ADDITIONAL CATEGORICAL FEATURES ANALYSIS")
print("=" * 50)
for column in additional_categorical_features:
    result = calculate_churn_rate(df, column)
    print(f"\n=== CHURN ANALYSIS BY {column} ===")
    print(result.round(2))

# Correlation analysis
df["Churn_Encoded"] = df["Churn"].map({"No": 0, "Yes": 1})

correlation_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Churn_Encoded"
]

correlation_matrix = df[correlation_features].corr(method="pearson")

print("\n" + "=" * 50)
print("CORRELATION ANALYSIS")
print("=" * 50)

print("\n=== CORRELATION MATRIX ===")
print(correlation_matrix.round(3))
plt.figure(figsize=(10, 7))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, vmin=-1, vmax=1, center=0)
plt.title("Correlation Matrix of Numerical Features")
plt.tight_layout()
plt.show()

# Relationship between numerical feature
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Tenure vs TotalCharges
sns.scatterplot(data=df, x="tenure", y="TotalCharges", alpha=0.4, ax=axes[0])
axes[0].set_title("Tenure vs TotalCharges")
axes[0].set_xlabel("Tenure (Months)")
axes[0].set_ylabel("Total Charges")

# MonthlyCharges vs TotalCharges
sns.scatterplot(data=df, x="MonthlyCharges", y="TotalCharges", alpha=0.4, ax=axes[1])
axes[1].set_title("MonthlyCharges vs TotalCharges")
axes[1].set_xlabel("Monthly Charges")
axes[1].set_ylabel("Total Charges")
plt.tight_layout()
plt.show()

print("\n" + "=" * 50)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 50)