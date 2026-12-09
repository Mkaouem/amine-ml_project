"""Test setup: send MLflow runs to a throw-away SQLite database.

The tests must not need the real MLflow server (port 5000) and must not add
fake runs to the project's experiment. pytest loads this file first, so the
environment variable is set before model_pipeline.py is imported.
"""

import os
import tempfile
from pathlib import Path

import mlflow

TEST_FOLDER = tempfile.mkdtemp(prefix="mlflow-tests-")
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{TEST_FOLDER}/mlflow.db"

from model_pipeline import MLFLOW_EXPERIMENT  # noqa: E402

# Artifacts of the test runs go to the temporary folder, not to ./mlruns
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
mlflow.create_experiment(
    MLFLOW_EXPERIMENT, artifact_location=Path(TEST_FOLDER, "artifacts").as_uri()
)
