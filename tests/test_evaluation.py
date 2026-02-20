import pytest
import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.datasets import make_classification

from src.evaluation.metrics import save_metrics, load_metrics
from src.evaluation.feature_importance import calculate_permutation_importance
from src.evaluation.model_comparison import compare_models


@pytest.fixture
def temp_metrics_file(tmp_path):
    return tmp_path / "metrics.json"


def test_save_and_load_metrics(temp_metrics_file):
    metrics = {"model_a": {"f1": 0.8, "accuracy": 0.9}}
    save_metrics(metrics, temp_metrics_file)

    loaded = load_metrics(temp_metrics_file)
    assert loaded == metrics

    # Test update
    new_metrics = {"model_b": {"f1": 0.75}}
    save_metrics(new_metrics, temp_metrics_file)

    loaded = load_metrics(temp_metrics_file)
    assert "model_a" in loaded
    assert "model_b" in loaded
    assert loaded["model_b"]["f1"] == 0.75


def test_calculate_permutation_importance():
    X, y = make_classification(n_samples=100, n_features=5, random_state=42)
    model = DummyClassifier(strategy="most_frequent")
    model.fit(X, y)
    feature_names = [f"feat_{i}" for i in range(5)]

    importance_df = calculate_permutation_importance(
        model, X, y, feature_names=feature_names, n_repeats=2, random_state=42
    )

    assert isinstance(importance_df, pd.DataFrame)
    assert len(importance_df) == 5
    assert "importance_mean" in importance_df.columns
    assert "importance_std" in importance_df.columns
    assert importance_df.index.tolist() == feature_names


def test_compare_models():
    metrics_data = {
        "model_a": {"f1": 0.8, "accuracy": 0.9},
        "model_b": {"f1": 0.85, "accuracy": 0.92},
    }

    comparison_df = compare_models(metrics_data, metric="f1")

    assert isinstance(comparison_df, pd.DataFrame)
    assert len(comparison_df) == 2
    assert "f1" in comparison_df.columns
    # Should be sorted by metric (descending by default)
    assert comparison_df.index[0] == "model_b"
