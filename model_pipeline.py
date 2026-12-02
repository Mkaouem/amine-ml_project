"""Modular ML pipeline for the AI dependency / career anxiety dataset (Atelier 2)."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

DATA_PATH = "ai_dependency_career_anxiety_students.csv"

# Column to predict (0 = no, 1 = yes)
TARGET = "seeks_career_counseling"

# Text columns that must be converted to numbers
CATEGORICAL_COLS = [
    "gender",
    "degree_type",
    "stream",
    "college_tier",
    "urban_or_rural",
    "primary_ai_tools_used",
    "uses_ai_for_assignments",
]

# Identifier columns: no predictive value
DROP_COLS = ["student_id"]


def prepare_data(data_path=DATA_PATH, target=TARGET):
    """Load the CSV, clean/encode it, split 80/20 and scale the features.

    Returns: x_train_scaled, x_test_scaled, y_train, y_test
    """
    # Load the data
    data = pd.read_csv(data_path)

    # Drop identifier columns
    data = data.drop(columns=DROP_COLS)

    # Rows without a target value cannot be used for training or evaluation
    data = data.dropna(subset=[target])
    y = data[target].astype(int)
    X = data.drop(columns=[target])

    # Missing AI tool = the student uses no AI tool
    X["primary_ai_tools_used"] = X["primary_ai_tools_used"].fillna("None")

    # Encode every text column (e.g. Male/Female -> 0/1)
    for col in CATEGORICAL_COLS:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    # 80% train / 20% test (stratify keeps the same 0/1 ratio in both sets)
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1, stratify=y
    )

    # Fill remaining missing numbers with the TRAIN median (no test-set leakage)
    medians = x_train.median()
    x_train = x_train.fillna(medians)
    x_test = x_test.fillna(medians)

    # Scale features: fit on train only, then apply to test
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Save the scaler for later use
    joblib.dump(scaler, "scaler.joblib")

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    """Train a RandomForest with 100 trees (random_state=1 for reproducibility)."""
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=1,
        class_weight="balanced",
        min_samples_leaf=10,
    )
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Predict on the test set, print accuracy + per-class report, return accuracy."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))
    return accuracy


def save_model(model, model_path="model.joblib"):
    """Save a trained model to disk with joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Load a saved model from disk."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features, model_path="model.joblib"):
    """Load the saved model and return predictions for the given (scaled) features."""
    model = joblib.load(model_path)
    prediction = model.predict(features)
    return prediction
