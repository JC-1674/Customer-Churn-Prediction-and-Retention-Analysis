import pandas as pd

from src.prediction import predict_churn
import numpy as np

def test_predict_churn_returns_expected_columns():
    customer_data = pd.DataFrame({
        "gender": ["Female"],
        "SeniorCitizen": [0],
        "Partner": ["Yes"],
        "Dependents": ["No"],
        "tenure": [12],
        "PhoneService": ["Yes"],
        "MultipleLines": ["No"],
        "InternetService": ["DSL"],
        "OnlineSecurity": ["No"],
        "OnlineBackup": ["Yes"],
        "DeviceProtection": ["No"],
        "TechSupport": ["No"],
        "StreamingTV": ["No"],
        "StreamingMovies": ["No"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": ["Electronic check"],
        "MonthlyCharges": [70.0],
        "TotalCharges": [840.0]
    })

    class MockModel:
        classes_ = ["No", "Yes"]

        def predict_proba(self, data):
            return np.array([[0.4, 0.6]])

    model_artifact = {
        "model": MockModel(),
        "threshold": 0.45
    }

    result = predict_churn(customer_data, model_artifact)

    assert list(result.columns) == [
        "Churn Probability",
        "Predicted Churn"
    ]

    assert len(result) == 1
    assert result["Churn Probability"].iloc[0] == 0.6
    assert result["Predicted Churn"].iloc[0] == "Yes"

def test_predict_churn_classifies_customer_below_threshold():
    customer_data = pd.DataFrame({
        "gender": ["Female"],
        "SeniorCitizen": [0],
        "Partner": ["Yes"],
        "Dependents": ["No"],
        "tenure": [12],
        "PhoneService": ["Yes"],
        "MultipleLines": ["No"],
        "InternetService": ["DSL"],
        "OnlineSecurity": ["No"],
        "OnlineBackup": ["Yes"],
        "DeviceProtection": ["No"],
        "TechSupport": ["No"],
        "StreamingTV": ["No"],
        "StreamingMovies": ["No"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": ["Electronic check"],
        "MonthlyCharges": [70.0],
        "TotalCharges": [840.0]
    })

    class MockModel:
        classes_ = ["No", "Yes"]

        def predict_proba(self, data):
            return np.array([[0.7, 0.3]])

    model_artifact = {
        "model": MockModel(),
        "threshold": 0.45
    }

    result = predict_churn(customer_data, model_artifact)

    assert result["Churn Probability"].iloc[0] == 0.3
    assert result["Predicted Churn"].iloc[0] == "No"

def test_predict_churn_classifies_at_threshold():
    customer_data = pd.DataFrame({
        "gender": ["Female"],
        "SeniorCitizen": [0],
        "Partner": ["Yes"],
        "Dependents": ["No"],
        "tenure": [12],
        "PhoneService": ["Yes"],
        "MultipleLines": ["No"],
        "InternetService": ["DSL"],
        "OnlineSecurity": ["No"],
        "OnlineBackup": ["Yes"],
        "DeviceProtection": ["No"],
        "TechSupport": ["No"],
        "StreamingTV": ["No"],
        "StreamingMovies": ["No"],
        "Contract": ["Month-to-month"],
        "PaperlessBilling": ["Yes"],
        "PaymentMethod": ["Electronic check"],
        "MonthlyCharges": [70.0],
        "TotalCharges": [840.0]
    })

    class MockModel:
        classes_ = ["No", "Yes"]

        def predict_proba(self, data):
            return np.array([[0.55, 0.45]])

    model_artifact = {
        "model": MockModel(),
        "threshold": 0.45
    }

    result = predict_churn(customer_data, model_artifact)

    assert result["Churn Probability"].iloc[0] == 0.45
    assert result["Predicted Churn"].iloc[0] == "Yes"