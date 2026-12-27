import pandas as pd

from src.preprocessing import clean_data, build_preprocessor

def test_clean_data_converts_total_charges_to_numeric():
    data = pd.DataFrame({
        "TotalCharges": ["100.50", "250.75", " ", "invalid"]
    })

    cleaned_data = clean_data(data)

    assert pd.api.types.is_numeric_dtype(
        cleaned_data["TotalCharges"]
    )

    assert cleaned_data["TotalCharges"].iloc[0] == 100.50
    assert cleaned_data["TotalCharges"].iloc[1] == 250.75
    assert pd.isna(cleaned_data["TotalCharges"].iloc[2])
    assert pd.isna(cleaned_data["TotalCharges"].iloc[3])

def test_build_preprocessor_transforms_customer_data():
    data = pd.DataFrame({
        "gender": ["Female", "Male"],
        "SeniorCitizen": [0, 1],
        "Partner": ["Yes", "No"],
        "Dependents": ["No", "Yes"],
        "PhoneService": ["Yes", "Yes"],
        "MultipleLines": ["No", "Yes"],
        "InternetService": ["DSL", "Fiber optic"],
        "OnlineSecurity": ["No", "Yes"],
        "OnlineBackup": ["Yes", "No"],
        "DeviceProtection": ["No", "Yes"],
        "TechSupport": ["No", "Yes"],
        "StreamingTV": ["No", "Yes"],
        "StreamingMovies": ["No", "Yes"],
        "Contract": ["Month-to-month", "Two year"],
        "PaperlessBilling": ["Yes", "No"],
        "PaymentMethod": [
            "Electronic check",
            "Credit card (automatic)"
        ],
        "tenure": [12, 48],
        "MonthlyCharges": [70.0, 90.0],
        "TotalCharges": [840.0, 4320.0]
    })

    preprocessor = build_preprocessor()

    transformed_data = preprocessor.fit_transform(data)

    assert transformed_data.shape[0] == 2
    feature_names = preprocessor.get_feature_names_out()

    assert transformed_data.shape[1] == len(feature_names)