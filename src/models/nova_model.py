"""NOVA Classification Model for Ultra-Processed Food Detection.

This module implements a binary classification model to detect ultra-processed foods
(nova_group == 4) based on macronutrient content and rule-based NLP features.

Features: Macronutrients + NLP (E-numbers, keywords)
Target: nova_group == 4 (binary: 0 = not ultra-processed, 1 = ultra-processed)

Models: XGBoost, SVC, LogReg
Evaluation: F1 (primary), Precision, Recall, ROC-AUC
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from src.config import RANDOM_SEED, TEST_SIZE, CV_FOLDS, MODEL_DIR


MACRO_FEATURES = [
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "sodium_100g",
]

NLP_FEATURES = [
    "has_modified_ingredients",
    "has_additives",
    "has_enumbers",
    "ingredients_length",
    "ingredients_word_count",
]


class NovaModel:
    """Binary classifier for ultra-processed food detection."""

    def __init__(self, model_type: str = "xgboost", random_state: int = RANDOM_SEED):
        """Initialize the model.

        Args:
            model_type: One of 'xgboost', 'svc', 'logreg'
            random_state: Random seed for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.macro_features = MACRO_FEATURES
        self.nlp_features = NLP_FEATURES
        self.feature_cols = MACRO_FEATURES 
        self.metrics = {}

    def _create_model(self) -> Any:
        """Create the specified model instance."""
        if self.model_type == "xgboost":
            return XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state,
                use_label_encoder=False,
                eval_metric="logloss",
            )
        elif self.model_type == "svc":
            return SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                probability=True,
                random_state=self.random_state,
            )
        elif self.model_type == "logreg":
            return LogisticRegression(
                max_iter=1000,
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
            fit: Whether to fit the scaler

        Returns:
            X_train, X_test, y_train, y_test arrays
        """
        required_cols = self.feature_cols + ["nova_group"]
        df_clean = df.dropna(subset=required_cols)
        df_clean = df_clean[df_clean["nova_group"].isin([1, 2, 3, 4])]

        X = df_clean[self.feature_cols].values
        y = (df_clean["nova_group"] == 4).astype(int).values

        if fit:
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=self.random_state, stratify=y
        )

        return X_train, X_test, y_train, y_test

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, float]:
        """Train the model.

        Args:
            X_train: Training features
            y_train: Training labels (binary)

        Returns:
            Training metrics
        """
        self.model = self._create_model()
        self.model.fit(X_train, y_train)

        train_pred = self.model.predict(X_train)
        train_f1 = f1_score(y_train, train_pred)
        train_precision = precision_score(y_train, train_pred)
        train_recall = recall_score(y_train, train_pred)

        return {
            "train_f1": train_f1,
            "train_precision": train_precision,
            "train_recall": train_recall,
        }

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate the model on test data.

        Args:
            X_test: Test features
            y_test: Test labels (binary)

        Returns:
            Dictionary with evaluation metrics
        """
        y_pred = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)[:, 1]

        f1 = f1_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)

        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)

        self.metrics = {
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "roc_auc": roc_auc,
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "model_type": self.model_type,
        }

        return self.metrics

    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Perform k-fold cross-validation.

        Args:
            X: All features
            y: All labels (binary)

        Returns:
            Cross-validation results
        """
        cv_f1 = cross_val_score(self.model, X, y, cv=CV_FOLDS, scoring="f1")
        cv_roc = cross_val_score(self.model, X, y, cv=CV_FOLDS, scoring="roc_auc")

        return {
            "cv_f1_mean": cv_f1.mean(),
            "cv_f1_std": cv_f1.std(),
            "cv_f1_scores": cv_f1.tolist(),
            "cv_roc_mean": cv_roc.mean(),
            "cv_roc_std": cv_roc.std(),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict ultra-processed food classification.

        Args:
            X: Feature array

        Returns:
            Predicted labels (0 or 1)
        """
        X_scaled = self.scaler.transform(X)
        X_df = pd.DataFrame(X_scaled, columns=self.feature_cols)
        return self.model.predict(X_df)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probability of being ultra-processed.

        Args:
            X: Feature array

        Returns:
            Probability scores
        """
        X_scaled = self.scaler.transform(X)
        X_df = pd.DataFrame(X_scaled, columns=self.feature_cols)
        return self.model.predict_proba(X_df)[:, 1]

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
            filepath = model_path / f"nova_{self.model_type}.joblib"

        joblib.dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "macro_features": self.macro_features,
                "nlp_features": self.nlp_features,
                "feature_cols": self.feature_cols,
                "metrics": self.metrics,
                "model_type": self.model_type,
            },
            filepath,
        )
        return str(filepath)

    @classmethod
    def load(cls, filepath: str) -> "NovaModel":
        """Load a saved model.

        Args:
            filepath: Path to saved model

        Returns:
            Loaded NovaModel instance
        """
        data = joblib.load(filepath)
        instance = cls(model_type=data["model_type"])
        instance.model = data["model"]
        instance.scaler = data["scaler"]
        instance.metrics = data.get("metrics", {})
        return instance


def train_nova_models(
    df: pd.DataFrame, save_models: bool = True
) -> Dict[str, NovaModel]:
    """Train all NOVA models and return the best one.

    Args:
        df: Input DataFrame
        save_models: Whether to save models to disk

    Returns:
        Dictionary of trained models
    """
    np.random.seed(RANDOM_SEED)

    results = {}
    model_types = ["xgboost", "svc", "logreg"]

    for model_type in model_types:
        print(f"\nTraining {model_type.upper()}...")

        model = NovaModel(model_type=model_type)
        X_train, X_test, y_train, y_test = model.prepare_data(df, fit=True)

        train_metrics = model.train(X_train, y_train)
        print(f"  Train F1: {train_metrics['train_f1']:.4f}")
        print(f"  Train Precision: {train_metrics['train_precision']:.4f}")
        print(f"  Train Recall: {train_metrics['train_recall']:.4f}")

        test_metrics = model.evaluate(X_test, y_test)
        print(f"  Test F1: {test_metrics['f1']:.4f}")
        print(f"  Test Precision: {test_metrics['precision']:.4f}")
        print(f"  Test Recall: {test_metrics['recall']:.4f}")
        print(f"  Test ROC-AUC: {test_metrics['roc_auc']:.4f}")

        cv_results = model.cross_validate(
            np.vstack([X_train, X_test]), np.hstack([y_train, y_test])
        )
        print(
            f"  CV F1: {cv_results['cv_f1_mean']:.4f} (+/- {cv_results['cv_f1_std']:.4f})"
        )

        if save_models:
            model.save()

        results[model_type] = model

    return results


def get_best_model(results: Dict[str, NovaModel]) -> Tuple[str, NovaModel]:
    """Get the best model based on F1 score.

    Args:
        results: Dictionary of trained models

    Returns:
        Tuple of (model_type, best_model)
    """
    best_type = max(results, key=lambda k: results[k].metrics["f1"])
    return best_type, results[best_type]
