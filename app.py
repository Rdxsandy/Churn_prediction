# save this as app.py
import streamlit as st
import pandas as pd
import joblib

# ---------------------------
# Load trained pipeline
# ---------------------------
model = joblib.load("best_model_pipeline.pkl")

st.title("Customer Churn Prediction 🚀")
st.write("Enter customer details to predict whether they will exit (churn).")

# ---------------------------
# User Inputs
# ---------------------------
def user_input_features():
    CreditScore = st.number_input("Credit Score", min_value=300, max_value=900, value=600)
    Geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
    Gender = st.selectbox("Gender", ["Male", "Female"])
    Age = st.number_input("Age", min_value=18, max_value=100, value=40)
    Tenure = st.number_input("Tenure (years with bank)", min_value=0, max_value=10, value=3)
    Balance = st.number_input("Balance", min_value=0.0, value=60000.0)
    NumOfProducts = st.number_input("Number of Products", min_value=1, max_value=4, value=2)
    HasCrCard = st.selectbox("Has Credit Card", [0,1])
    IsActiveMember = st.selectbox("Is Active Member", [0,1])
    EstimatedSalary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

    data = {
        "CreditScore": CreditScore,
        "Geography": Geography,
        "Gender": Gender,
        "Age": Age,
        "Tenure": Tenure,
        "Balance": Balance,
        "NumOfProducts": NumOfProducts,
        "HasCrCard": HasCrCard,
        "IsActiveMember": IsActiveMember,
        "EstimatedSalary": EstimatedSalary
    }
    features = pd.DataFrame([data])
    return features

input_df = user_input_features()

# ---------------------------
# Prediction
# ---------------------------
if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0][1] if hasattr(model, "predict_proba") else None

    if prediction == 1:
        st.warning(f"The customer is likely to **churn** (Exited).")
    else:
        st.success(f"The customer is likely to **stay**.")

    if prediction_proba is not None:
        st.write(f"Prediction probability for churn: {prediction_proba:.2f}")
