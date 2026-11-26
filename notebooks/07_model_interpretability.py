import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "models" / "final_churn_model.joblib"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype("string").str.strip(), errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)
saved_model = joblib.load(MODEL_PATH)
pipeline = saved_model["pipeline"]
print("Final model loaded successfully.")

# Feature and target separation
preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["classifier"]
feature_names = preprocessor.get_feature_names_out()
coefficients = classifier.coef_[0]

interpretation_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

interpretation_df["Absolute Coefficient"] = (
    interpretation_df["Coefficient"].abs()
)

interpretation_df["Direction"] = interpretation_df[
    "Coefficient"
].apply(
    lambda value: "Increases Churn"
    if value > 0
    else "Decreases Churn"
)

interpretation_df = interpretation_df.sort_values(
    by="Absolute Coefficient",
    ascending=False
)

# Display top 15 most influential features
print("\nTOP 15 MOST INFLUENTIAL FEATURES")
print(interpretation_df.head(15).to_string(index=False))

# Save interpretability results to CSV
interpretation_df.to_csv(REPORT_DIR / "model_interpretability.csv",index=False)

# Visualize the top 10 positive and top 10 negative coefficients
top_positive = (
    interpretation_df[
        interpretation_df["Coefficient"] > 0
    ]
    .nlargest(10, "Coefficient")
)

top_negative = (
    interpretation_df[
        interpretation_df["Coefficient"] < 0
    ]
    .nsmallest(10, "Coefficient")
)

plot_df = pd.concat([top_positive, top_negative]).sort_values("Coefficient")

plt.figure(figsize=(10, 8))
plt.barh(plot_df["Feature"],plot_df["Coefficient"])
plt.axvline(x=0, color="black", linewidth=0.8)
plt.title("Logistic Regression - Feature Coefficients")
plt.xlabel("Coefficient")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(REPORT_DIR / "model_interpretability.png", dpi=300)
plt.show()
print("\nInterpretability analysis completed.")