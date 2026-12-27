from src.train import load_data, split_data, build_models
import pandas as pd
import pytest

def test_load_data_returns_cleaned_dataset():
    data = load_data()

    assert not data.empty
    assert len(data) == 7043

    assert "customerID" in data.columns
    assert "Churn" in data.columns
    assert "TotalCharges" in data.columns

    assert pd.api.types.is_numeric_dtype(
        data["TotalCharges"]
    )

    assert data["TotalCharges"].isna().sum() == 11

def test_split_data_preserves_target_distribution():
    data = load_data()

    X_train, X_test, y_train, y_test = split_data(data)

    assert len(X_train) == 5634
    assert len(X_test) == 1409

    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)

    assert y_train.value_counts(normalize=True)["Yes"] == pytest.approx(
        y_test.value_counts(normalize=True)["Yes"],
        abs=0.001
    )

def test_build_models_creates_expected_pipelines():
    models = build_models()

    assert set(models.keys()) == {
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting"
    }

    for model in models.values():
        assert "preprocessor" in model.named_steps
        assert "classifier" in model.named_steps