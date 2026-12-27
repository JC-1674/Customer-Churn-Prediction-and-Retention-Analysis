from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "random_forest_churn.joblib"
)


def load_model(model_path=MODEL_PATH):
    """
    Load the saved model and classification threshold.
    """
    model_artifact = joblib.load(model_path)

    return model_artifact


def predict_churn(data, model_artifact):
    """
    Predict customer churn using the saved model
    and its selected classification threshold.
    """
    model = model_artifact["model"]
    threshold = model_artifact["threshold"]

    probabilities = model.predict_proba(data)

    yes_index = list(model.classes_).index("Yes")
    churn_probabilities = probabilities[:, yes_index]

    predictions = [
        "Yes" if probability >= threshold else "No"
        for probability in churn_probabilities
    ]

    results = pd.DataFrame({
        "Churn Probability": churn_probabilities,
        "Predicted Churn": predictions
    })

    return results