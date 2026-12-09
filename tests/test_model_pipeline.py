"""Unit tests for model_pipeline.py (run with: python -m pytest tests)."""

import mlflow
import numpy as np

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def test_prepare_data_shapes_and_no_missing_values():
    x_train, x_test, y_train, y_test = prepare_data()
    assert x_train.shape[0] == len(y_train)
    assert x_test.shape[0] == len(y_test)
    assert x_train.shape[1] == x_test.shape[1]
    assert not np.isnan(x_train.to_numpy()).any()
    assert not np.isnan(x_test.to_numpy()).any()
    assert set(np.unique(y_train)) <= {0, 1}


def test_train_evaluate_save_load(tmp_path):
    x_train, x_test, y_train, y_test = prepare_data()
    # Small subset and few trees keep the test fast
    model, run_id = train_model(x_train[:2000], y_train[:2000], n_estimators=10)

    accuracy = evaluate_model(model, x_test, y_test, run_id=run_id)
    assert 0.0 <= accuracy <= 1.0

    model_path = tmp_path / "model.joblib"
    save_model(model, str(model_path))
    loaded = load_model(str(model_path))
    assert (loaded.predict(x_test[:20]) == model.predict(x_test[:20])).all()


def test_mlflow_run_contains_params_metrics_and_artifacts():
    x_train, x_test, y_train, y_test = prepare_data()
    model, run_id = train_model(x_train[:2000], y_train[:2000], n_estimators=10)
    evaluate_model(model, x_test, y_test, run_id=run_id)

    run = mlflow.get_run(run_id)
    # Parameters and metrics are in the SAME run (run_id reopened)
    assert run.data.params["n_estimators"] == "10"
    assert "accuracy" in run.data.metrics
    assert "git_commit" in run.data.tags
    artifacts = {item.path for item in mlflow.MlflowClient().list_artifacts(run_id)}
    assert {"confusion_matrix.png", "classification_report.txt"} <= artifacts
