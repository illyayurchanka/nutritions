"""Data preprocessing utilities for nutrition data."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional


def clean_nutrition_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean nutrition DataFrame by handling missing values and invalid entries.

    Args:
        df: Raw nutrition DataFrame.

    Returns:
        Cleaned DataFrame.
    """
    df = df.copy()

    numeric_columns = [
        "fat_100g",
        "saturated-fat_100g",
        "carbohydrates_100g",
        "sugars_100g",
        "fiber_100g",
        "proteins_100g",
        "salt_100g",
        "sodium_100g",
    ]
    for par in numeric_columns:
        df = df[df[par].notna()] # remove rows with missing values
        df = df[df[par] > 0] # sanity check
        df = df[df[par] < 100] # sanity check


    df.drop(df[df.nutriscore_grade == 'not-applicable'].index, inplace=True)
    df.drop(df[df.nutriscore_grade == 'unknown'].index, inplace=True)
    df.reset_index(inplace=True)
    return df

def prepare_features(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Prepare feature matrix and target vector.

    Args:
        df: Input DataFrame.
        feature_cols: List of feature column names.
        target_col: Target column name.

    Returns:
        Tuple of (feature DataFrame, target Series).
    """
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    return X, y
