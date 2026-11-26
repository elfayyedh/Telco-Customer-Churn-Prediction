# Telco Customer Churn Prediction

## Project Overview

This project aims to develop a Machine Learning classification model to predict customer churn using the Telco Customer Churn dataset.

Customer churn refers to customers discontinuing their services. Identifying customers who are likely to churn can help businesses understand customer behavior and develop more effective retention strategies.

This project focuses on building an end-to-end Machine Learning workflow, including data understanding, exploratory data analysis, preprocessing, model development, evaluation, optimization, and error analysis.

## Objectives

- Understand customer characteristics and identify patterns associated with churn.
- Perform exploratory data analysis (EDA) to discover meaningful insights.
- Develop and compare multiple classification models.
- Address class imbalance and optimize the classification threshold.
- Prioritize Recall to minimize the number of actual churn customers missed by the model.
- Evaluate model interpretability, performance stability, and prediction errors.

## Dataset

This project uses the **Telco Customer Churn** dataset, originally published as an IBM sample dataset and made available on Kaggle by BlastChar.

- **Dataset source:** [Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Original data file:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Dataset size:** 7,043 rows and 21 columns
- **Target variable:** `Churn`

### Download Instructions

The dataset is not included in this repository. To run this project:

1. Visit the [Telco Customer Churn dataset page on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
2. Download the dataset.
3. Extract the downloaded file.
4. Place the CSV file inside the project's `data/` directory.
5. Make sure the filename matches the one expected by the project scripts: `Telco-Customer-Churn.csv`.

The expected directory structure is:

```text
Telco Customer Churn Prediction/
├── data/
│   └── Telco-Customer-Churn.csv
├── models/
├── notebooks/
├── reports/
└── README.md
```

### Dataset Attribution and Licensing

All rights to the original dataset belong to their respective owners. This repository does not redistribute or include the original dataset file.

Users are responsible for downloading the dataset directly from its original source and reviewing the applicable terms and licensing conditions before using it.

This project is intended for educational and portfolio purposes.

## Project Workflow

### 1. Data Understanding

- Examined dataset dimensions, columns, and data types.
- Checked missing values and duplicate records.
- Converted `TotalCharges` into a numerical feature.
- Handled 11 missing `TotalCharges` values by replacing them with 0, based on their association with customers having zero tenure.

### 2. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand customer behavior and identify patterns associated with churn.

Key findings:

- Customers with month-to-month contracts have a churn rate of approximately 42.71%.
- Customers using Electronic Check have a churn rate of approximately 45.29%.
- Customers using Fiber Optic internet have a churn rate of approximately 41.89%.
- Customers without Online Security and Tech Support show higher churn rates.
- Customers who churn tend to have shorter tenure and higher average monthly charges.

These findings represent associations in the dataset and do not establish causation.

### 3. Data Preprocessing

- Removed `customerID` because it is an identifier rather than a predictive feature.
- Encoded the target variable:
  - `No` = 0
  - `Yes` = 1
- Split the dataset using stratified sampling:
  - Training: 80%
  - Testing: 20%
- Applied numerical preprocessing:
  - Median imputation
  - StandardScaler
- Applied categorical preprocessing:
  - Most frequent imputation
  - One-Hot Encoding
- Used Scikit-learn Pipeline and ColumnTransformer to keep preprocessing and model training consistent and prevent preprocessing leakage into the test set.

### 4. Model Development

Three classification models were developed and compared:

1. Dummy Classifier
2. Logistic Regression
3. Random Forest

Initial model comparison:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Dummy Classifier | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2654 |
| Logistic Regression | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8421 | 0.6343 |
| Random Forest | 0.7821 | 0.6143 | 0.4813 | 0.5397 | 0.8195 | 0.6099 |

Logistic Regression achieved the best overall results among the initial models and was selected for further optimization.

### 5. Model Optimization

Because the dataset is imbalanced and the project prioritizes identifying as many churn customers as possible, optimization focused on Recall and F2-Score.

The following configurations were evaluated:

- Logistic Regression baseline
- Logistic Regression with `class_weight="balanced"`
- Multiple classification thresholds from 0.10 to 0.60

The selected configuration:

- Algorithm: Logistic Regression
- Class weight: Balanced
- Classification threshold: 0.30
- Maximum iterations: 1,000

The threshold of 0.30 achieved the highest F2-Score among the tested configurations on the validation set.

Validation results:

| Metric | Score |
|---|---:|
| Precision | 0.4228 |
| Recall | 0.9164 |
| F1-Score | 0.5787 |
| F2-Score | 0.7430 |

### 6. Final Model Evaluation

The selected model was retrained using the full training partition and evaluated on the test set.

Final test results:

| Metric | Score |
|---|---:|
| Accuracy | 0.6544 |
| Precision | 0.4300 |
| Recall | 0.9278 |
| F1-Score | 0.5876 |
| F2-Score | 0.7534 |
| ROC-AUC | 0.8416 |
| PR-AUC | 0.6327 |

Confusion matrix:

| | Actual No Churn | Actual Churn |
|---|---:|---:|
| Predicted No Churn | 575 | 27 |
| Predicted Churn | 460 | 347 |

The model successfully identified 347 out of 374 actual churn customers, achieving a Recall of 92.78%.

However, the model also generated 460 False Positive predictions. This indicates a trade-off between detecting more churn customers and generating additional false alarms.

### 7. Model Interpretability

Logistic Regression coefficients were analyzed to understand which features influence the model's predictions.

The most influential features included:

| Feature | Coefficient | Direction |
|---|---:|---|
| Tenure | -1.1544 | Decreases Churn |
| Contract: Two year | -0.7755 | Decreases Churn |
| Internet Service: Fiber optic | +0.7080 | Increases Churn |
| Monthly Charges | -0.6761 | Decreases Churn |
| Contract: Month-to-month | +0.6577 | Increases Churn |
| Internet Service: DSL | -0.6225 | Decreases Churn |

The results suggest that contract type and customer tenure are important predictors of churn in this model.

Coefficients represent changes in log-odds, holding other model features constant. They should not be interpreted as direct changes in churn probability or as evidence of causation.

### 8. Cross-validation

Stratified 5-Fold Cross-Validation was performed on the training partition to assess model performance across different data splits.

Results:

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Precision | 0.4245 | 0.0090 |
| Recall | 0.9258 | 0.0128 |
| F1-Score | 0.5821 | 0.0095 |
| F2-Score | 0.7488 | 0.0098 |
| ROC-AUC | 0.8460 | 0.0139 |
| PR-AUC | 0.6600 | 0.0218 |

The relatively low standard deviations indicate that the model achieved consistent results across the five folds.

### 9. Error Analysis

Prediction errors were analyzed to understand the characteristics of incorrectly classified customers.

Key findings:

**False Positive: 460 customers**

- 82.39% had month-to-month contracts.
- 56.74% used Fiber Optic internet.
- 44.57% used Electronic Check.
- Average tenure was 22.82 months.

**False Negative: 27 customers**

- 48.15% had one-year contracts.
- 33.33% had two-year contracts.
- Average tenure was 45.07 months.
- 62.96% had Online Security.
- 66.67% had Tech Support.

These patterns suggest that the model may assign relatively low churn probabilities to some long-tenure customers and customers with longer-term contracts, even when they eventually churn.

## Project Structure

```text
Telco Customer Churn Prediction/
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── models/
│   ├── dummy_classifier.joblib
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   └── final_churn_model.joblib
│
├── reports/
│   ├── model_comparison.csv
│   ├── optimization_validation_results.csv
│   ├── confusion_matrices.png
│   ├── roc_curve_comparison.png
│   ├── final_confusion_matrix.png
│   ├── final_roc_curve.png
│   ├── final_model_metrics.csv
│   ├── model_interpretability.csv
│   ├── model_interpretability.png
│   ├── false_positive_cases.csv
│   ├── false_negative_cases.csv
│   ├── error_analysis_all_predictions.csv
│   └── error_analysis_*.csv
│
├── notebooks/
│   ├── 01_understanding_dataset.py
│   ├── 02_eda.py
│   ├── 03_preprocessing.py
│   ├── 04_model_development.py
│   ├── 05_model_evaluation.py
│   ├── 06_model_optimization.py
│   ├── 07_final_model_evaluation.py
│   ├── 08_model_interpretability.py
│   └── 09_error_analysis.py
│
└── README.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Limitations

- The dataset is relatively small and comes from a single customer churn dataset.
- The model's predictions are based on the available historical features.
- High Recall comes with a relatively high number of False Positive predictions.
- Logistic Regression coefficients describe associations within the fitted model, not causal relationships.
- The selected threshold was optimized using a validation split rather than actual business cost estimates.
- The test partition was used in the initial model comparison before the final model evaluation. Therefore, the final test metrics should not be treated as a completely untouched independent performance estimate.
- Cross-validation was conducted on the training partition using a threshold selected from an earlier validation split within that partition. The resulting cross-validation metrics should be interpreted with this model-selection history in mind.

## Conclusion

This project demonstrates an end-to-end Machine Learning classification workflow for customer churn prediction.

Logistic Regression with balanced class weights and a classification threshold of 0.30 achieved a Recall of 92.78% on the test partition.

The model is designed to prioritize identifying potential churn customers, making it more suitable as an initial customer-retention screening tool than as an automatic decision-making system.

Further improvements could include more rigorous nested or repeated cross-validation, additional customer behavior features, alternative classification algorithms, and a prediction interface for practical demonstration.