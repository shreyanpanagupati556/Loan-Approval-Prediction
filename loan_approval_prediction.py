"""
=============================================================
LOAN APPROVAL PREDICTION - END TO END ML PIPELINE
=============================================================
Dataset expected columns:
Loan_ID, Gender, Married, Dependents, Education, Self_Employed,
ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term,
Credit_History, Property_Area, Loan_Status

Run in Google Colab or locally.
Install requirements first:
    pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
=============================================================
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

from imblearn.over_sampling import SMOTE

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (7, 5)

# =============================================================
# 1. LOAD DATA
# =============================================================
DATA_PATH = "loan_prediction.csv"   # <-- update path if needed
df = pd.read_csv(DATA_PATH)

print("Shape:", df.shape)
print("\nInfo:")
df.info()
print("\nDescribe:\n", df.describe())
print("\nMissing values:\n", df.isnull().sum())

# =============================================================
# 2. DATA CLEANING
# =============================================================
df = df.drop_duplicates()

# Drop identifier column - carries no predictive signal
if "Loan_ID" in df.columns:
    df = df.drop(columns=["Loan_ID"])

# Fill categorical missing values with mode
cat_missing_cols = ["Gender", "Married", "Dependents", "Self_Employed"]
for col in cat_missing_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mode()[0])

# Fill numeric missing values with median/mode as appropriate
df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())
df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mode()[0])
df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])

# Clean "3+" into numeric
df["Dependents"] = df["Dependents"].astype(str).str.replace("+", "", regex=False)
df["Dependents"] = pd.to_numeric(df["Dependents"], errors="coerce").fillna(0).astype(int)

# Outlier capping (IQR method) on skewed income/loan columns
def cap_outliers(series):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return series.clip(lower, upper)

for col in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]:
    df[col] = cap_outliers(df[col])

# =============================================================
# 3. FEATURE ENGINEERING
# =============================================================
df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
df["LoanAmount_to_Income"] = df["LoanAmount"] / (df["TotalIncome"] + 1)
df["EMI"] = df["LoanAmount"] / (df["Loan_Amount_Term"] + 1)
df["Balance_Income"] = df["TotalIncome"] - (df["EMI"] * 1000)

# =============================================================
# 4. ENCODING TARGET & CATEGORICAL VARIABLES
# =============================================================
target_col = "Loan_Status"
df[target_col] = df[target_col].map({"Y": 1, "N": 0})

categorical_cols = df.select_dtypes(include="object").columns.tolist()
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# =============================================================
# 5. EDA / VISUALIZATIONS
# =============================================================
plt.figure()
sns.countplot(x=target_col, data=df)
plt.title("Loan Status Distribution")
plt.savefig("loan_status_distribution.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png", bbox_inches="tight")
plt.close()

plt.figure()
sns.histplot(df["TotalIncome"], kde=True)
plt.title("Total Income Distribution")
plt.savefig("total_income_distribution.png", bbox_inches="tight")
plt.close()

plt.figure()
sns.boxplot(x=target_col, y="LoanAmount", data=df)
plt.title("Loan Amount vs Loan Status")
plt.savefig("loanamount_vs_status.png", bbox_inches="tight")
plt.close()

plt.figure()
sns.countplot(x="Credit_History", hue=target_col, data=df)
plt.title("Credit History vs Loan Approval")
plt.savefig("credithistory_vs_status.png", bbox_inches="tight")
plt.close()

# =============================================================
# 6. TRAIN-TEST SPLIT
# =============================================================
X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature scaling (fit on train only, to avoid leakage)
numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

# =============================================================
# 7. HANDLE CLASS IMBALANCE (SMOTE on training data only)
# =============================================================
print("\nClass distribution before SMOTE:\n", y_train.value_counts())

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("Class distribution after SMOTE:\n", y_train_res.value_counts())

# =============================================================
# 8. MODEL BUILDING & COMPARISON
# =============================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=6),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

results = []
roc_data = {}

for name, model in models.items():
    model.fit(X_train_res, y_train_res)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results.append({
        "Model": name, "Accuracy": acc, "Precision": prec,
        "Recall": rec, "F1 Score": f1, "ROC-AUC": auc
    })

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[name] = (fpr, tpr, auc)

    print(f"\n===== {name} =====")
    print(classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"confusion_matrix_{name.replace(' ', '_')}.png", bbox_inches="tight")
    plt.close()

results_df = pd.DataFrame(results).sort_values("F1 Score", ascending=False)
print("\n===== MODEL COMPARISON =====")
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]
print(f"\nBest performing model: {best_model_name}")

# ROC curve comparison plot
plt.figure()
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.savefig("roc_curve_comparison.png", bbox_inches="tight")
plt.close()

# =============================================================
# 9. THRESHOLD ANALYSIS (on best model)
# =============================================================
best_model = models[best_model_name]
y_proba_best = best_model.predict_proba(X_test)[:, 1]

print("\n===== THRESHOLD ANALYSIS =====")
for t in [0.4, 0.5, 0.6]:
    y_pred_t = (y_proba_best >= t).astype(int)
    print(f"Threshold {t}: "
          f"Precision={precision_score(y_test, y_pred_t):.3f}, "
          f"Recall={recall_score(y_test, y_pred_t):.3f}, "
          f"F1={f1_score(y_test, y_pred_t):.3f}")

# =============================================================
# 10. FEATURE IMPORTANCE
# =============================================================
if hasattr(best_model, "feature_importances_"):
    importances = pd.Series(best_model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=False)
    plt.figure()
    sns.barplot(x=importances.values, y=importances.index)
    plt.title(f"Feature Importance - {best_model_name}")
    plt.savefig("feature_importance.png", bbox_inches="tight")
    plt.close()
    print("\nTop features:\n", importances.head(10))
elif hasattr(best_model, "coef_"):
    coefs = pd.Series(best_model.coef_[0], index=X.columns).sort_values()
    plt.figure()
    sns.barplot(x=coefs.values, y=coefs.index)
    plt.title("Logistic Regression Coefficients")
    plt.savefig("feature_importance.png", bbox_inches="tight")
    plt.close()
    print("\nCoefficients:\n", coefs)

# =============================================================
# 11. SAVE RESULTS
# =============================================================
results_df.to_csv("model_comparison_results.csv", index=False)
print("\nAll charts (.png) and model_comparison_results.csv saved to working directory.")
print("Pipeline complete.")
