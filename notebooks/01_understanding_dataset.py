import pandas as pd
from pathlib import Path

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"

df = pd.read_csv(DATA_PATH)

print("=== HEAD ===")
print(df.head())

print("\n=== SHAPE ===")
print(df.shape)

print("\n=== INFO ===")
df.info()

# Missing values
print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

# Empty string
print("\n=== EMPTY STRINGS ===")
for column in df.select_dtypes(include="object").columns:
    empty_count = df[column].str.strip().eq("").sum()
    if empty_count > 0:
        print(f"{column}: {empty_count}")

# Churn distribution
print("\n=== CHURN DISTRIBUTION ===")
print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True) * 100)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")

print("\n=== MISSING VALUES AFTER CONVERSION ===")
print(df.isnull().sum())

print("\n=== ROWS WITH MISSING TOTALCHARGES ===")
print(df[df["TotalCharges"].isnull()][["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]])

print("\n=== DUPLICATE ROWS ===")
print(df.duplicated().sum())

print("\n=== CUSTOMER ID DUPLICATES ===")
print(df["customerID"].duplicated().sum())

print("\n=== DATA TYPES AFTER CONVERSION ===")
print(df.dtypes)

# Handle missing values in TotalCharges
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Verify missing values
print("\n=== MISSING VALUES AFTER HANDLING ===")
print(df.isnull().sum())

# Verify TotalCharges
print("\n=== TOTALCHARGES SUMMARY ===")
print(df["TotalCharges"].describe())

# Verify data types
print("\n=== DATA TYPES ===")
print(df.dtypes)