import pytest
import numpy as np
import pandas as pd
from src.models.nutriscore_model import NutriScoreModel
from src.config import RANDOM_SEED


def test_nutriscore_model_reproducibility():
    # Create dummy data
    np.random.seed(RANDOM_SEED)
    X = np.random.rand(100, 8)
    # Generate labels 0-4
    y = np.random.randint(0, 5, 100)

    # Map to grade letters for the model input
    grades = ["a", "b", "c", "d", "e"]
    y_grades = [grades[i] for i in y]

    df = pd.DataFrame(
        X,
        columns=[
            "fat_100g",
            "saturated-fat_100g",
            "carbohydrates_100g",
            "sugars_100g",
            "fiber_100g",
            "proteins_100g",
            "salt_100g",
            "sodium_100g",
        ],
    )
    df["nutriscore_grade"] = y_grades

    # Train first model
    model1 = NutriScoreModel(model_type="xgboost", random_state=RANDOM_SEED)
    X_train1, _, y_train1, _ = model1.prepare_data(df, fit=True)
    metrics1 = model1.train(X_train1, y_train1)

    # Train second model
    model2 = NutriScoreModel(model_type="xgboost", random_state=RANDOM_SEED)
    X_train2, _, y_train2, _ = model2.prepare_data(df, fit=True)
    metrics2 = model2.train(X_train2, y_train2)

    # Check if metrics are identical
    assert metrics1["train_f1_macro"] == metrics2["train_f1_macro"]
    assert metrics1["train_accuracy"] == metrics2["train_accuracy"]

    # Check if predictions on same data are identical
    pred1 = model1.predict(X_train1[:10])
    pred2 = model2.predict(X_train1[:10])
    np.testing.assert_array_equal(pred1, pred2)
