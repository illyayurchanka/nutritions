"""Tests for data preprocessing module."""

import pytest
import pandas as pd
import numpy as np
from src.data.preprocess import (
    clean_nutrition_data,
    filter_valid_products,
    create_train_test_split,
    prepare_features,
)


@pytest.fixture
def sample_df():
    """Create sample DataFrame for testing."""
    return pd.DataFrame(
        {
            "nutriscore_grade": ["a", "b", "c", "d", "e", None, "a"],
            "energy-kcal_100g": [100, 200, None, 400, 500, 600, 700],
            "fat_100g": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
            "saturated-fat_100g": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            "carbohydrates_100g": [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            "sugars_100g": [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
            "fiber_100g": [3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0],
            "proteins_100g": [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0],
            "salt_100g": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
            "sodium_100g": [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4],
        }
    )


class TestCleanNutritionData:
    """Tests for clean_nutrition_data function."""

    def test_converts_to_numeric(self, sample_df):
        """Test that string values are converted to numeric."""
        df = clean_nutrition_data(sample_df)
        assert df["energy-kcal_100g"].dtype in [np.float64, np.int64]

    def test_clips_negative_values(self, sample_df):
        """Test that negative values are clipped to 0."""
        df = sample_df.copy()
        df.loc[0, "fat_100g"] = -5
        cleaned = clean_nutrition_data(df)
        assert cleaned["fat_100g"].min() >= 0


class TestFilterValidProducts:
    """Tests for filter_valid_products function."""

    def test_removes_null_targets(self, sample_df):
        """Test that rows with null target values are removed."""
        filtered = filter_valid_products(sample_df, "nutriscore_grade")
        assert filtered["nutriscore_grade"].isnull().sum() == 0
        assert len(filtered) == 6

    def test_preserves_valid_rows(self, sample_df):
        """Test that valid rows are preserved."""
        filtered = filter_valid_products(sample_df, "nutriscore_grade")
        assert "a" in filtered["nutriscore_grade"].values


class TestCreateTrainTestSplit:
    """Tests for create_train_test_split function."""

    def test_split_ratio(self, sample_df):
        """Test that train/test split follows expected ratio."""
        filtered = filter_valid_products(sample_df, "nutriscore_grade")
        train, test = create_train_test_split(
            filtered, "nutriscore_grade", test_size=0.2, random_state=52
        )
        assert len(train) + len(test) == len(filtered)
        assert len(test) >= 1

    def test_reproducibility(self, sample_df):
        """Test that same random_state produces same split."""
        filtered = filter_valid_products(sample_df, "nutriscore_grade")
        train1, test1 = create_train_test_split(
            filtered, "nutriscore_grade", test_size=0.2, random_state=52
        )
        train2, test2 = create_train_test_split(
            filtered, "nutriscore_grade", test_size=0.2, random_state=52
        )
        assert train1.equals(train2)


class TestPrepareFeatures:
    """Tests for prepare_features function."""

    def test_returns_correct_columns(self, sample_df):
        """Test that feature matrix has correct columns."""
        feature_cols = ["fat_100g", "carbohydrates_100g"]
        X, y = prepare_features(sample_df, feature_cols, "nutriscore_grade")
        assert list(X.columns) == feature_cols
        assert len(y) == len(X)

    def test_preserves_all_rows(self, sample_df):
        """Test that all rows are preserved in output."""
        feature_cols = ["fat_100g", "carbohydrates_100g"]
        X, y = prepare_features(sample_df, feature_cols, "nutriscore_grade")
        assert len(X) == len(sample_df)
        assert len(y) == len(sample_df)
