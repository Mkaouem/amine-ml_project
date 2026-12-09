"""Modular ML pipeline for the AI dependency / career anxiety dataset.

Atelier 2: modular functions. Atelier 5: every training is tracked in MLflow.
"""

import os
import shutil

# subprocess only runs fixed git commands (no shell, no user input)
import subprocess  # nosec B404
import tempfile

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from matplotlib.figure import Figure
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ------------------------------------------------------------ MLflow (Atelier 5)
# Address of the MLflow Tracking Server. Set FIRST, before any other MLflow call,
# otherwise runs are written to a local mlruns/ folder instead of the server.
# The MLFLOW_TRACKING_URI environment variable wins if it is defined (tests use it).
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# All the runs of this project are grouped in this experiment
MLFLOW_EXPERIMENT = "amine-ml_project"

# Internal scikit-learn type of the RandomForest's trees, allowed when MLflow
# reloads the model (skops refuses unknown types by default, for safety)
SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]

# ------------------------------------------------------------ hyperparameters
TEST_SIZE = 0.2
RANDOM_STATE = 1
N_ESTIMATORS = 100
MIN_SAMPLES_LEAF = 10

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

# Encoders + medians + column order + scaler, saved by prepare_data()
PREPROCESSOR_PATH = "preprocessor.joblib"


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

    # One complete raw row, kept as an example request for the API (Atelier 4)
    example = {
        k: (v.item() if hasattr(v, "item") else v)
        for k, v in X.dropna().iloc[0].items()
    }

    # Min / max of each numeric column: realistic bounds for the web form (4 bis)
    ranges = {
        col: (X[col].min().item(), X[col].max().item())
        for col in X.columns
        if col not in CATEGORICAL_COLS
    }

    # Encode every text column (e.g. Male/Female -> 0/1), keeping each encoder
    encoders = {}
    for col in CATEGORICAL_COLS:
        encoders[col] = LabelEncoder()
        X[col] = encoders[col].fit_transform(X[col].astype(str))

    # 80% train / 20% test (stratify keeps the same 0/1 ratio in both sets)
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Fill remaining missing numbers with the TRAIN median (no test-set leakage)
    medians = x_train.median()
    x_train = x_train.fillna(medians)
    x_test = x_test.fillna(medians)

    # Scale features: fit on train only, then apply to test.
    # Kept as DataFrames so the column names reach the model and MLflow's signature.
    scaler = StandardScaler()
    x_train_scaled = pd.DataFrame(
        scaler.fit_transform(x_train), columns=x_train.columns
    )
    x_test_scaled = pd.DataFrame(scaler.transform(x_test), columns=x_test.columns)

    # Save the scaler for later use
    joblib.dump(scaler, "scaler.joblib")

    # Save everything needed to transform ONE new observation the same way
    # (used by predict_one() and the FastAPI service)
    preprocessor = {
        "columns": list(X.columns),
        "encoders": encoders,
        "medians": medians,
        "scaler": scaler,
        "example": example,
        "ranges": ranges,
    }
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    return x_train_scaled, x_test_scaled, y_train, y_test


def git_info(*args):
    """Run a read-only git command (e.g. rev-parse) and return its output."""
    git = shutil.which("git")
    if git is None:
        return "unknown"
    result = subprocess.run([git, *args], capture_output=True, text=True)  # nosec B603
    return result.stdout.strip() or "unknown"


def train_model(
    x_train,
    y_train,
    n_estimators=N_ESTIMATORS,
    min_samples_leaf=MIN_SAMPLES_LEAF,
    run_name=None,
):
    """Train a RandomForest and record the training as an MLflow run.

    Logged: parameters, tags and the model itself.
    Returns (model, run_id): evaluate_model() reopens this run with run_id
    so that the metrics land in the SAME run.
    """
    hyperparameters = {
        "n_estimators": n_estimators,
        "min_samples_leaf": min_samples_leaf,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
    }
    model = RandomForestClassifier(**hyperparameters)

    # Explicit run names make the comparison readable (e.g. rf-200-arbres-leaf10)
    if run_name is None:
        run_name = f"rf-{n_estimators}-arbres-leaf{min_samples_leaf}"

    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        model.fit(x_train, y_train)

        # Parameters: what produced this model (each key logged ONCE per run)
        mlflow.log_params(
            {
                **hyperparameters,
                "test_size": TEST_SIZE,
                "train_rows": len(x_train),
                "n_features": x_train.shape[1],
                "target": TARGET,
            }
        )

        # Tags: context of the run (who, which model, which version of the code)
        mlflow.set_tags(
            {
                "author": git_info("config", "user.name"),
                "model_name": "RandomForestClassifier",
                "git_commit": git_info("rev-parse", "--short", "HEAD"),
                "dataset": DATA_PATH,
            }
        )

        # The model itself. input_example lets MLflow infer the signature:
        # the 28 input columns (same names as the API's Pydantic schema) and types.
        # MLflow 3 saves it with skops (safe format, unlike pickle) and only reloads
        # types declared as trusted: we trust the tree type because WE built it.
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=x_train.iloc[:5],
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

        run_id = run.info.run_id

    return model, run_id


def log_evaluation_artifacts(y_test, y_pred, report):
    """Save the confusion matrix (PNG) and the text report, then log both files."""
    with tempfile.TemporaryDirectory() as folder:
        figure = Figure(figsize=(5, 4))
        axes = figure.subplots()
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=axes)
        axes.set_title("Confusion matrix (test set)")
        figure_path = os.path.join(folder, "confusion_matrix.png")
        figure.savefig(figure_path, bbox_inches="tight")
        mlflow.log_artifact(figure_path)

        report_path = os.path.join(folder, "classification_report.txt")
        with open(report_path, "w") as report_file:
            report_file.write(report)
        mlflow.log_artifact(report_path)


def evaluate_model(model, x_test, y_test, run_id=None):
    """Compute the metrics on the test set and print them.

    If run_id is given, reopen that MLflow run and log the metrics and the
    artifacts (confusion matrix, report) into it. Returns the accuracy.
    """
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_1": precision_score(y_test, y_pred, zero_division=0),
        "recall_1": recall_score(y_test, y_pred, zero_division=0),
        "f1_1": f1_score(y_test, y_pred, zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    report = classification_report(y_test, y_pred, zero_division=0)

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(report)

    if run_id is not None:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)
            log_evaluation_artifacts(y_test, y_pred, report)

    return metrics["accuracy"]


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


def load_preprocessor(preprocessor_path=PREPROCESSOR_PATH):
    """Load the encoders, medians, column order and scaler saved by prepare_data()."""
    return joblib.load(preprocessor_path)


def predict_one(model, features, preprocessor):
    """Predict for ONE raw observation (a dict: column name -> value).

    Applies exactly the same transformations as prepare_data():
    missing AI tool -> "None", text -> numbers, missing numbers -> train
    median, same column order, same scaler.
    Returns (prediction, probability of class 1).
    Raises ValueError if a text value was never seen during training.
    """
    row = pd.DataFrame([features])

    row["primary_ai_tools_used"] = row["primary_ai_tools_used"].fillna("None")

    for col, encoder in preprocessor["encoders"].items():
        value = str(row.at[0, col])
        if value not in encoder.classes_:
            allowed = ", ".join(encoder.classes_)
            raise ValueError(f"Unknown value '{value}' for {col}. Allowed: {allowed}")
        row[col] = encoder.transform([value])

    row = row[preprocessor["columns"]].astype(float)
    row = row.fillna(preprocessor["medians"])
    row_scaled = pd.DataFrame(
        preprocessor["scaler"].transform(row), columns=preprocessor["columns"]
    )

    prediction = int(model.predict(row_scaled)[0])
    probability = float(model.predict_proba(row_scaled)[0][1])
    return prediction, probability
