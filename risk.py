import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# 1. Create sample loan dataset
# -----------------------------
np.random.seed(42)

n = 1000

df = pd.DataFrame({
    "income": np.random.randint(25000, 120000, n),
    "loan_amount": np.random.randint(2000, 40000, n),
    "credit_score": np.random.randint(500, 850, n),
    "debt_to_income": np.random.uniform(0.1, 0.8, n),
    "employment_years": np.random.randint(0, 20, n),
    "missed_payments": np.random.randint(0, 6, n)
})

# Create default risk logic
df["default"] = (
    (df["credit_score"] < 620).astype(int)
    + (df["debt_to_income"] > 0.45).astype(int)
    + (df["missed_payments"] >= 3).astype(int)
    + (df["loan_amount"] > df["income"] * 0.35).astype(int)
)

df["default"] = (df["default"] >= 2).astype(int)

# 2. Split features and target

X = df.drop("default", axis=1)
y = df["default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# 4. Evaluate model
# -----------------------------
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, probabilities))
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# -----------------------------
# 5. Feature importance
# -----------------------------
importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nFeature Importance:")
print(importance)

# -----------------------------
# 6. Predict one new applicant
# -----------------------------
new_applicant = pd.DataFrame([{
    "income": 45000,
    "loan_amount": 18000,
    "credit_score": 610,
    "debt_to_income": 0.52,
    "employment_years": 2,
    "missed_payments": 3
}])

risk_probability = model.predict_proba(new_applicant)[0][1]
prediction = model.predict(new_applicant)[0]

print("\nNew Applicant Risk Probability:", round(risk_probability, 2))

if prediction == 1:
    print("Prediction: High default risk")
else:
    print("Prediction: Low default risk")