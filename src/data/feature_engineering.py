"""Feature engineering utilities for nutrition data."""

import pandas as pd
import numpy as np
import re
from typing import Optional


NOVA_KEYWORDS = [
    "sugar",
    "syrup",
    "dextrose",
    "maltodextrin",
    "modified",
    "hydrogenated",
    "isolate",
    "concentrate",
    "engineered",
    "additive",
    "e1",
    "e2",
    "e3",
]

ENUMBER_PATTERN = re.compile(r"E\d{3}[a-z]?\d*")


def create_macro_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Create ratio features from macronutrients.

    Args:
        df: Input DataFrame with macro columns.

    Returns:
        DataFrame with new ratio features.
    """
    df = df.copy()

    if "fat_100g" in df.columns and "carbohydrates_100g" in df.columns:
        df["fat_to_carbs_ratio"] = df["fat_100g"] / (df["carbohydrates_100g"] + 1)

    if "sugars_100g" in df.columns and "carbohydrates_100g" in df.columns:
        df["sugar_to_carbs_ratio"] = df["sugars_100g"] / (df["carbohydrates_100g"] + 1)

    if "proteins_100g" in df.columns and "fat_100g" in df.columns:
        df["protein_to_fat_ratio"] = df["proteins_100g"] / (df["fat_100g"] + 1)

    return df


def create_calorie_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calorie-related features.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with calorie features.
    """
    df = df.copy()

    if "energy-kcal_100g" in df.columns:
        df["energy_per_protein"] = df["energy-kcal_100g"] / (df["proteins_100g"] + 1)
        df["energy_per_carb"] = df["energy-kcal_100g"] / (df["carbohydrates_100g"] + 1)
        df["energy_per_fat"] = df["energy-kcal_100g"] / (df["fat_100g"] + 1)

    return df


def create_nova_nlp_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create rule-based NLP features for NOVA classification.

    Args:
        df: Input DataFrame with ingredients_text column.

    Returns:
        DataFrame with NOVA NLP features.
    """
    df = df.copy()

    if "ingredients_text" in df.columns:
        ingredients = df["ingredients_text"].fillna("")

        df["has_sugar_keywords"] = (
            ingredients.str.lower()
            .apply(lambda x: any(kw in x for kw in NOVA_KEYWORDS[:5]))
            .astype(int)
        )

        df["has_modified_ingredients"] = (
            ingredients.str.lower()
            .apply(lambda x: any(kw in x for kw in NOVA_KEYWORDS[5:8]))
            .astype(int)
        )

        df["has_additives"] = (
            ingredients.str.lower()
            .apply(lambda x: any(kw in x for kw in NOVA_KEYWORDS[8:]))
            .astype(int)
        )

        df["has_enumbers"] = ingredients.apply(
            lambda x: bool(ENUMBER_PATTERN.search(x))
        ).astype(int)

        df["ingredients_length"] = ingredients.str.len()
        df["ingredients_word_count"] = ingredients.str.split().str.len().fillna(0)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering transformations.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with all engineered features.
    """
    df = create_macro_ratios(df)
    df = create_calorie_features(df)
    df = create_nova_nlp_features(df)
    return df
