"""Unit tests for model_pipeline.py (run with: python -m pytest tests)."""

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
    assert not np.isnan(x_train).any()
    assert not np.isnan(x_test).any()
    assert set(np.unique(y_train)) <= {0, 1}


def test_train_evaluate_save_load(tmp_path):
    x_train, x_test, y_train, y_test = prepare_data()
    # Small subset keeps the test fast
    model = train_model(x_train[:2000], y_train[:2000])

    accuracy = evaluate_model(model, x_test, y_test)
    assert 0.0 <= accuracy <= 1.0

    model_path = tmp_path / "model.joblib"
    save_model(model, str(model_path))
    loaded = load_model(str(model_path))
    assert (loaded.predict(x_test[:20]) == model.predict(x_test[:20])).all()
