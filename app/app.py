import sys
from pathlib import Path

import streamlit as st
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.prediction import load_model, predict_churn
@st.cache_resource
def get_prediction_artifact():
    return load_model()

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("Customer Churn Prediction")
st.write(
    "Enter customer information below to estimate "
    "their likelihood of churning."
)

st.header("Customer Information")

with st.form("customer_form"):

    col1, col2, col3 = st.columns([1.1, 1.5, 1.2])

    # Customer Profile
    with col1:
        st.subheader("Customer Profile")

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox(
            "Has Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Has Dependents",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12
        )

    # Services
    with col2:
        st.subheader("Services")

        service_col1, service_col2 = st.columns(2)

        with service_col1:
            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with service_col2:
            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

    # Account and Billing
    with col3:
        st.subheader("Account and Billing")

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=1.0
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=840.0,
            step=1.0
        )

    customer_data = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [senior_citizen],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
    })

    submitted = st.form_submit_button(
        "Predict Churn",
        type="primary"
    )


st.subheader("Customer Data Preview")
st.dataframe(customer_data)


if submitted:
    prediction_artifact = get_prediction_artifact()

    prediction = predict_churn(
        customer_data,
        prediction_artifact
    )

    churn_probability = prediction["Churn Probability"].iloc[0]
    churn_prediction = prediction["Predicted Churn"].iloc[0]
    threshold = prediction_artifact["threshold"]

    st.divider()
    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{churn_probability:.1%}"
        )

    with col2:
        st.metric(
            "Classification Threshold",
            f"{threshold:.0%}"
        )

    st.write("Estimated churn probability")
    st.progress(float(churn_probability))

    if churn_prediction == "Yes":
        st.error(
            "The model predicts that this customer "
            "is likely to churn."
        )
    else:
        st.success(
            "The model predicts that this customer "
            "is unlikely to churn."
        )

    st.caption(
        "The prediction is based on a 45% classification "
        "threshold. Probability estimates are not guarantees "
        "of future customer behavior."
    )

st.divider()

st.subheader("About This Model")

st.write(
    "This application uses a Random Forest classifier trained "
    "on the IBM Telco Customer Churn dataset."
)

st.write(
    "The model estimates the probability that a customer will "
    "churn based on their account information and subscribed services."
)

st.write(
    "A 45% classification threshold is used to identify customers "
    "as potential churn risks. This threshold prioritizes identifying "
    "more potential churners, while accepting some false positives."
)

st.caption(
    "Predictions are estimates based on historical data, not "
    "guarantees of future customer behavior. The dataset represents "
    "a historical snapshot and does not capture every factor "
    "that may influence customer churn."
)