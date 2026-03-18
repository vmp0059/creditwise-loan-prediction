import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load models
log_model = joblib.load("logistic_model.pkl")
knn_model = joblib.load("knn_model.pkl")
nb_model = joblib.load("naive_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("💳 CreditWise Loan Prediction System")

st.header("Enter Applicant Details")

# 🔹 Numeric Inputs (typed)
app_income = st.text_input("Applicant Income")
coapp_income = st.text_input("Coapplicant Income")
age = st.text_input("Age")
dependents = st.text_input("Dependents")
existing_loans = st.text_input("Existing Loans")
savings = st.text_input("Savings")
collateral = st.text_input("Collateral Value")
loan_amount = st.text_input("Loan Amount")
loan_term = st.text_input("Loan Term")

# 🔹 Dropdowns
education = st.selectbox("Education Level", [0, 1])  # adjust if needed

employment = st.selectbox(
    "Employment Status",
    ["Salaried", "Self-employed", "Unemployed"]
)

marital = st.selectbox("Marital Status", ["Single", "Married"])

loan_purpose = st.selectbox(
    "Loan Purpose",
    ["Car", "Education", "Home", "Personal"]
)

property_area = st.selectbox(
    "Property Area",
    ["Semiurban", "Urban", "Rural"]
)

employer_category = st.selectbox(
    "Employer Category",
    ["Government", "MNC", "Private", "Unemployed"]
)

gender = st.selectbox("Gender", ["Male", "Female"])

# 🔹 Model selection
model_choice = st.selectbox(
    "Choose Model",
    ["Logistic Regression", "KNN", "Naive Bayes"]
)

# 🔹 Predict
if st.button("Predict"):
    try:
        # Convert numeric inputs
        app_income = float(app_income)
        coapp_income = float(coapp_income)
        age = float(age)
        dependents = float(dependents)
        existing_loans = float(existing_loans)
        savings = float(savings)
        collateral = float(collateral)
        loan_amount = float(loan_amount)
        loan_term = float(loan_term)

        # Derived features (VERY IMPORTANT)
        dti_ratio_sq = (loan_amount / (app_income + 1)) ** 2
        credit_score_sq = (savings + collateral) ** 2
        income_log = np.log(app_income + 1)

        # One-hot encoding manually
        data = {
            "Applicant_Income": app_income,
            "Coapplicant_Income": coapp_income,
            "Age": age,
            "Dependents": dependents,
            "Existing_Loans": existing_loans,
            "Savings": savings,
            "Collateral_Value": collateral,
            "Loan_Amount": loan_amount,
            "Loan_Term": loan_term,
            "Education_Level": education,

            "Employment_Status_Salaried": 1 if employment == "Salaried" else 0,
            "Employment_Status_Self-employed": 1 if employment == "Self-employed" else 0,
            "Employment_Status_Unemployed": 1 if employment == "Unemployed" else 0,

            "Marital_Status_Single": 1 if marital == "Single" else 0,

            "Loan_Purpose_Car": 1 if loan_purpose == "Car" else 0,
            "Loan_Purpose_Education": 1 if loan_purpose == "Education" else 0,
            "Loan_Purpose_Home": 1 if loan_purpose == "Home" else 0,
            "Loan_Purpose_Personal": 1 if loan_purpose == "Personal" else 0,

            "Property_Area_Semiurban": 1 if property_area == "Semiurban" else 0,
            "Property_Area_Urban": 1 if property_area == "Urban" else 0,

            "Employer_Category_Government": 1 if employer_category == "Government" else 0,
            "Employer_Category_MNC": 1 if employer_category == "MNC" else 0,
            "Employer_Category_Private": 1 if employer_category == "Private" else 0,
            "Employer_Category_Unemployed": 1 if employer_category == "Unemployed" else 0,

            "Gender_Male": 1 if gender == "Male" else 0,

            "DTI_Ratio_sq": dti_ratio_sq,
            "Credit_Score_sq": credit_score_sq,
            "Applicant_Income_log": income_log
        }

        # Convert to DataFrame
        input_df = pd.DataFrame([data])

        # Scale
        input_scaled = scaler.transform(input_df)

        # Predict
        if model_choice == "Logistic Regression":
            prediction = log_model.predict(input_scaled)

        elif model_choice == "KNN":
            prediction = knn_model.predict(input_scaled)

        else:
            prediction = nb_model.predict(input_scaled)

        # Output
        if prediction[0] == 1:
            st.success("✅ Loan Approved")
        else:
            st.error("❌ Loan Rejected")

    except:
        st.error("⚠️ Please enter valid values")