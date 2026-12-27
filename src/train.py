
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import clean_data

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.metrics import (
    make_scorer,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score
)

import joblib


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"


def load_data(data_path=DATA_PATH):
    """
    Load and clean the customer churn dataset.
    """

    data = pd.read_csv(data_path)
    data = clean_data(data)

    return data


def split_data(data):
    """
    Separate features and target, then create stratified
    training and testing datasets.
    """

    X = data.drop(columns=["customerID", "Churn"])
    y = data["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def build_models():
    """
    Build classification pipelines for the three candidate models.
    Each pipeline includes preprocessing and a classifier.
    """

    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", LogisticRegression(
                    max_iter=1000,
                    random_state=42
                ))
            ]
        ),

        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", RandomForestClassifier(
                    random_state=42,
                    n_jobs=-1
                ))
            ]
        ),

        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", GradientBoostingClassifier(
                    random_state=42
                ))
            ]
        )
    }

    return models


def get_parameter_grids():
    """
    Define hyperparameter search spaces for each model.
    """

    parameter_grids = {
        "Logistic Regression": {
            "classifier__C": [0.01, 0.1, 1, 10, 100],
            "classifier__class_weight": [None, "balanced"]
        },

        "Random Forest": {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [None, 10, 20],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__class_weight": [None, "balanced"]
        },

        "Gradient Boosting": {
            "classifier__n_estimators": [100, 200],
            "classifier__learning_rate": [0.01, 0.05, 0.1],
            "classifier__max_depth": [2, 3],
            "classifier__min_samples_split": [2, 5]
        }
    }

    return parameter_grids


def tune_models(models, parameter_grids, X_train, y_train):
    """
    Perform hyperparameter tuning for each model using
    stratified cross-validation and F1-score for churn.
    """

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    f1_scorer = make_scorer(
        f1_score,
        pos_label="Yes"
    )

    search_results = {}

    for name, model in models.items():
        print(f"\nTuning {name}...")

        grid_search = GridSearchCV(
            estimator=model,
            param_grid=parameter_grids[name],
            scoring=f1_scorer,
            cv=cv,
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)

        search_results[name] = grid_search

        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV F1-score: {grid_search.best_score_:.4f}")

    return search_results

def evaluate_models(search_results, X_test, y_test):
    """
    Evaluate the best tuned model from each search
    against the held-out test dataset.
    """
    evaluation_results = {}

    for name, grid_search in search_results.items():
        model = grid_search.best_estimator_

        y_pred = model.predict(X_test)

        yes_index = list(model.classes_).index("Yes")
        y_prob = model.predict_proba(X_test)[:, yes_index]

        evaluation_results[name] = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test, y_pred, pos_label="Yes"
            ),
            "Recall": recall_score(
                y_test, y_pred, pos_label="Yes"
            ),
            "F1-score": f1_score(
                y_test, y_pred, pos_label="Yes"
            ),
            "ROC-AUC": roc_auc_score(
                (y_test == "Yes").astype(int),
                y_prob
            )
        }

    return pd.DataFrame(evaluation_results).T

def find_best_threshold(model, X_train, y_train):
    """
    Find a classification threshold using out-of-fold
    cross-validation probabilities.

    Selects the threshold with the highest F1-score
    for the positive class ("Yes").
    """
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )

    yes_index = list(model.classes_).index("Yes")
    churn_probabilities = cv_probabilities[:, yes_index]

    thresholds = [i / 100 for i in range(20, 71, 5)]

    threshold_results = []

    for threshold in thresholds:
        predictions = [
            "Yes" if probability >= threshold else "No"
            for probability in churn_probabilities
        ]

        threshold_results.append({
            "Threshold": threshold,
            "Precision": precision_score(
                y_train, predictions, pos_label="Yes"
            ),
            "Recall": recall_score(
                y_train, predictions, pos_label="Yes"
            ),
            "F1-score": f1_score(
                y_train, predictions, pos_label="Yes"
            )
        })

    results_df = pd.DataFrame(threshold_results)

    best_row = results_df.loc[
        results_df["F1-score"].idxmax()
    ]

    best_threshold = best_row["Threshold"]

    return best_threshold, results_df

def evaluate_at_threshold(model, X_test, y_test, threshold):
    """
    Evaluate a classification model using a custom
    probability threshold for the positive class.
    """
    yes_index = list(model.classes_).index("Yes")

    probabilities = model.predict_proba(X_test)[:, yes_index]

    predictions = [
        "Yes" if probability >= threshold else "No"
        for probability in probabilities
    ]

    results = {
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, pos_label="Yes"
        ),
        "Recall": recall_score(
            y_test, predictions, pos_label="Yes"
        ),
        "F1-score": f1_score(
            y_test, predictions, pos_label="Yes"
        ),
        "ROC-AUC": roc_auc_score(
            (y_test == "Yes").astype(int),
            probabilities
        )
    }

    return results

def save_model(model, threshold, model_path):
    """
    Save the trained model and classification threshold.
    """
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    model_artifact = {
        "model": model,
        "threshold": threshold
    }

    joblib.dump(model_artifact, model_path)

    print(f"Model saved to: {model_path}")

def load_model(model_path):
    """
    Load a saved model artifact.
    """
    model_artifact = joblib.load(model_path)

    return model_artifact