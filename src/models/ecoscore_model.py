"""Eco-Score Model for Environmental Impact Prediction.

This module implements a multi-class classification model to predict Eco-Score grades
(A+, A, B, C, D, E, F) based on macronutrient content and category features.

Features: Macronutrients + Categories (food_category, packaging_type, organic, fair_trade)
Target: ecoscore_grade (7 classes: A+, A, B, C, D, E, F)

Models: XGBoost, RandomForest
Evaluation: F1-macro (primary), Accuracy, Confusion Matrix
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

from src.config import RANDOM_SEED, TEST_SIZE, CV_FOLDS, MODEL_DIR


MACRO_FEATURES = [
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "salt_100g",
    "sodium_100g",
]

CATEGORY_FEATURES = []

LABEL_FEATURES = [
    "labels",
    "categories",
]

ECOSCORE_GRADES = ["a+", "a", "b", "c", "d", "e", "f"]

ECOSCORE_GRADE_MAP = {
    "a-plus": "a",
    "a+": "a",
    "a": "a",
    "b": "b",
    "c": "c",
    "d": "d",
    "e": "e",
    "f": "f",
}

VALID_ECOSCORE_VALUES = [
    "a-plus",
    "a+",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
]


class EcoScoreModel:
    """Multi-class classifier for Eco-Score prediction."""

    def __init__(self, model_type: str = "xgboost", random_state: int = RANDOM_SEED):
        """Initialize the model.

        Args:
            model_type: One of 'xgboost', 'random_forest'
            random_state: Random seed for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.macro_features = MACRO_FEATURES
        self.category_features = CATEGORY_FEATURES
        self.feature_cols = MACRO_FEATURES + CATEGORY_FEATURES
        self.metrics = {}

    def _create_model(self) -> Any:
        """Create the specified model instance."""
        if self.model_type == "xgboost":
            return XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state,
                eval_metric="mlogloss",
            )
        elif self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def prepare_data(
        self, df: pd.DataFrame, fit: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare features and target from DataFrame.

        Args:
            df: Input DataFrame
            fit: Whether to fit the scaler and label encoder

        Returns:
            X_train, X_test, y_train, y_test arrays
        """
        df = df.copy()
        df = df.dropna(subset=["ecoscore_grade"])

        df = df[df["ecoscore_grade"].isin(list(VALID_ECOSCORE_VALUES))]
        df["ecoscore_grade"] = df["ecoscore_grade"].apply(
            lambda x: ECOSCORE_GRADE_MAP.get(x, None)
        )
        df = df.dropna(subset=["ecoscore_grade"])

        available_features = [f for f in self.feature_cols if f in df.columns]
        self.feature_cols = available_features

        if fit:
            X = df[available_features].copy()
            X = X.values
            y = self.label_encoder.fit_transform(df["ecoscore_grade"].values)
            X = self.scaler.fit_transform(X)
        else:
            X = df[available_features].copy()
            X = X.values
            y = self.label_encoder.transform(df["ecoscore_grade"].values)
            X = self.scaler.transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=self.random_state, stratify=y
        )

        return X_train, X_test, y_train, y_test

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, float]:
        """Train the model.

        Args:
            X_train: Training features
            y_train: Training labels (encoded)

        Returns:
            Training metrics
        """
        self.model = self._create_model()
        self.model.fit(X_train, y_train)

        train_pred = self.model.predict(X_train)
        train_f1 = f1_score(y_train, train_pred, average="macro")
        train_accuracy = accuracy_score(y_train, train_pred)

        return {
            "train_f1_macro": train_f1,
            "train_accuracy": train_accuracy,
        }

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate the model on test data.

        Args:
            X_test: Test features
            y_test: Test labels (encoded)

        Returns:
            Dictionary with evaluation metrics
        """
        y_pred = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)

        f1 = f1_score(y_test, y_pred, average="macro")
        accuracy = accuracy_score(y_test, y_pred)

        report = classification_report(
            y_test, y_pred, target_names=self.label_encoder.classes_, output_dict=True
        )
        cm = confusion_matrix(y_test, y_pred)

        self.metrics = {
            "f1_macro": f1,
            "accuracy": accuracy,
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "model_type": self.model_type,
        }

        return self.metrics

    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Perform k-fold cross-validation.

        Args:
            X: All features
            y: All labels (encoded)

        Returns:
            Cross-validation results
        """
        cv_f1 = cross_val_score(self.model, X, y, cv=CV_FOLDS, scoring="f1_macro")

        return {
            "cv_f1_mean": cv_f1.mean(),
            "cv_f1_std": cv_f1.std(),
            "cv_f1_scores": cv_f1.tolist(),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict Eco-Score grades.

        Args:
            X: Feature array

        Returns:
            Predicted labels (original grade strings)
        """
        X_scaled = self.scaler.transform(X)
        X_df = pd.DataFrame(X_scaled, columns=self.feature_cols)
        y_pred_encoded = self.model.predict(X_df)
        return self.label_encoder.inverse_transform(y_pred_encoded)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability distributions.

        Args:
            X: Feature array

        Returns:
            Probability scores for each class
        """
        X_scaled = self.scaler.transform(X)
        X_df = pd.DataFrame(X_scaled, columns=self.feature_cols)
        return self.model.predict_proba(X_df)

    def save(self, filepath: Optional[str] = None) -> str:
        """Save the model to disk.

        Args:
            filepath: Path to save model (auto-generated if None)

        Returns:
            Path to saved model
        """
        if filepath is None:
            model_path = Path(MODEL_DIR)
            model_path.mkdir(parents=True, exist_ok=True)
            filepath = model_path / f"ecoscore_{self.model_type}.joblib"

        joblib.dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "label_encoder": self.label_encoder,
                "macro_features": self.macro_features,
                "category_features": self.category_features,
                "feature_cols": self.feature_cols,
                "metrics": self.metrics,
                "model_type": self.model_type,
            },
            filepath,
        )
        return str(filepath)

    @classmethod
    def load(cls, filepath: str) -> "EcoScoreModel":
        """Load a saved model.

        Args:
            filepath: Path to saved model

        Returns:
            Loaded EcoScoreModel instance
        """
        data = joblib.load(filepath)
        instance = cls(model_type=data["model_type"])
        instance.model = data["model"]
        instance.scaler = data["scaler"]
        instance.label_encoder = data["label_encoder"]
        instance.metrics = data.get("metrics", {})
        return instance


def train_ecoscore_models(
    df: pd.DataFrame, save_models: bool = True
) -> Dict[str, EcoScoreModel]:
    """Train all Eco-Score models and return the best one.

    Args:
        df: Input DataFrame
        save_models: Whether to save models to disk

    Returns:
        Dictionary of trained models
    """
    np.random.seed(RANDOM_SEED)

    results = {}
    model_types = ["xgboost", "random_forest"]

    for model_type in model_types:
        print(f"\nTraining {model_type.upper()}...")

        model = EcoScoreModel(model_type=model_type)
        X_train, X_test, y_train, y_test = model.prepare_data(df, fit=True)

        train_metrics = model.train(X_train, y_train)
        print(f"  Train F1-macro: {train_metrics['train_f1_macro']:.4f}")
        print(f"  Train Accuracy: {train_metrics['train_accuracy']:.4f}")

        test_metrics = model.evaluate(X_test, y_test)
        print(f"  Test F1-macro: {test_metrics['f1_macro']:.4f}")
        print(f"  Test Accuracy: {test_metrics['accuracy']:.4f}")

        cv_results = model.cross_validate(
            np.vstack([X_train, X_test]), np.hstack([y_train, y_test])
        )
        print(
            f"  CV F1-macro: {cv_results['cv_f1_mean']:.4f} (+/- {cv_results['cv_f1_std']:.4f})"
        )

        if save_models:
            model.save()

        results[model_type] = model

    return results


def get_best_model(results: Dict[str, EcoScoreModel]) -> Tuple[str, EcoScoreModel]:
    """Get the best model based on F1-macro score.

    Args:
        results: Dictionary of trained models

    Returns:
        Tuple of (model_type, best_model)
    """
    best_type = max(results, key=lambda k: results[k].metrics["f1_macro"])
    return best_type, results[best_type]
