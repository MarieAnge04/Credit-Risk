import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# ---- Train model (same as before) ----
np.random.seed(42)

n = 500

df = pd.DataFrame({
    "income": np.random.randint(25000, 120000, n),
    "loan_amount": np.random.randint(2000, 40000, n),
    "credit_score": np.random.randint(500, 850, n),
    "debt_to_income": np.random.uniform(0.1, 0.8, n),
    "employment_years": np.random.randint(0, 20, n),
    "missed_payments": np.random.randint(0, 6, n)
})

df["default"] = (
    (df["credit_score"] < 620).astype(int)
    + (df["debt_to_income"] > 0.45).astype(int)
    + (df["missed_payments"] >= 3).astype(int)
    + (df["loan_amount"] > df["income"] * 0.35).astype(int)
)

df["default"] = (df["default"] >= 2).astype(int)

X = df.drop("default", axis=1)
y = df["default"]

model = RandomForestClassifier()
model.fit(X, y)

# ---- UI ----
st.title("💳 Loan Default Risk Predictor")

income = st.number_input("Income", 20000, 150000, 50000)
loan = st.number_input("Loan Amount", 1000, 50000, 10000)
credit = st.slider("Credit Score", 500, 850, 650)
dti = st.slider("Debt-to-Income Ratio", 0.1, 0.8, 0.3)
employment = st.slider("Employment Years", 0, 20, 3)
missed = st.slider("Missed Payments", 0, 10, 1)

if st.button("Predict Risk"):
    user = pd.DataFrame([{
        "income": income,
        "loan_amount": loan,
        "credit_score": credit,
        "debt_to_income": dti,
        "employment_years": employment,
        "missed_payments": missed
    }])

    prob = model.predict_proba(user)[0][1]

    if prob > 0.5:
        st.error(f"High Risk ⚠️ ({prob:.2f})")
    else:
        st.success(f"Low Risk ✅ ({prob:.2f})")