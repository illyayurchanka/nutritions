"""Nutri-Score Prediction Model using Machine Learning.

This module implements a multi-class classification model to predict Nutri-Score grades (A-E)
based on macronutrient content.

Features: fat, saturated-fat, carbohydrates, sugars, fiber, proteins, sodium
Target: nutriscore_grade (5 classes: a, b, c, d, e)

Models: XGBoost, LightGBM, SVC
Evaluation: F1-macro (primary), Accuracy, Confusion Matrix
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import xgboost as xgb
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import shap

from src.config import RANDOM_SEED, TEST_SIZE, CV_FOLDS, MODEL_DIR


HYPERPARAM_GRIDS = {
    "xgboost": {
        "n_estimators": [50, 100, 200],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1, 0.2],
        "subsample": [0.8, 1.0],
    },
    "lightgbm": {
        "n_estimators": [50, 100, 200],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1, 0.2],
        "num_leaves": [31, 50],
    },
    "svc": {
        "C": [0.1, 1.0, 10.0],
        "kernel": ["rbf", "linear"],
        "gamma": ["scale", "auto"],
    },
}

BEST_PARAM = {
    "xgboost": {
        "learning_rate": 0.1,
        "max_depth": 8,
        "n_estimators": 200,
    },
    "lightgbm": {
        "learning_rate": 0.1,
        "max_depth": 8,
        "n_estimators": 200,
    },
    "svc": {
        "C": 1.0,
        "kernel": "rbf",
        "gamma": "scale",
    },
}


FEATURE_COLS = [
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "sodium_100g",
    'sugar_protein_ratio',
    'fiber_carb_ratio',
    'satfat_fat_ratio',
    'sugar_fiber_ratio',
]


class NutriScoreModel:
    """Multi-class classifier for Nutri-Score prediction."""

    def __init__(self, model_type: str = "xgboost", random_state: int = RANDOM_SEED, feature_cols: list = FEATURE_COLS):
        """Initialize the model.

        Args:
            model_type: One of 'xgboost', 'lightgbm', 'svc'
            random_state: Random seed for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_cols = feature_cols
        self.parameters = BEST_PARAM
        self.metrics = {}

    def _create_model(self) -> Any:
        """Create the specified model instance."""
        match self.model_type:
            case "xgboost":
                return XGBClassifier(
                    n_estimators=self.parameters["xgboost"]["n_estimators"],
                    max_depth=self.parameters["xgboost"]["max_depth"],
                    learning_rate=self.parameters["xgboost"]["learning_rate"],
                    random_state=self.random_state,
                    eval_metric="mlogloss",
                )
            case "lightgbm":
                return LGBMClassifier(
                    n_estimators=self.parameters["lightgbm"]["n_estimators"],
                    max_depth=self.parameters["lightgbm"]["max_depth"],
                    learning_rate=self.parameters["lightgbm"]["learning_rate"],
                    random_state=self.random_state,
                    verbose=-1,
                )
            case "svc":
                return SVC(
                    kernel=self.parameters["svc"]["kernel"],
                    C=self.parameters["svc"]["C"],
                    gamma=self.parameters["svc"]["gamma"],
                    random_state=self.random_state,
                    probability=True,
                )
            case _:
                raise ValueError(f"Unknown model type: {self.model_type}")

    def prepare_data(
        self, df: pd.DataFrame, fit: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare features and target from DataFrame.

        Args:
            df: Input DataFrame
            fit: Whether to fit the scaler and encoder

        Returns:
            X_train, X_test, y_train, y_test arrays
        """
        df_clean = df.dropna(subset=["nutriscore_grade"] + self.feature_cols)
        X = df_clean[self.feature_cols].values
        y = df_clean["nutriscore_grade"].values

        if fit:
            X = self.scaler.fit_transform(X)
            y = self.label_encoder.fit_transform(y)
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
            y_train: Training labels (encoded)

        Returns:
            Training metrics
        """
        self.model = self._create_model()
        X_train_df = pd.DataFrame(X_train, columns=self.feature_cols)
        self.model.fit(X_train_df, y_train)
        train_pred = self.model.predict(X_train_df)
        train_f1 = f1_score(y_train, train_pred, average="macro", zero_division=0)
        train_acc = accuracy_score(y_train, train_pred)

        return {"train_f1": train_f1, "train_accuracy": train_acc}

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate the model on test data.

        Args:
            X_test: Test features
            y_test: Test labels (encoded)

        Returns:
            Dictionary with evaluation metrics
        """
        X_test_df = pd.DataFrame(X_test, columns=self.feature_cols)
        y_pred = self.model.predict(X_test_df)

        test_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        accuracy = accuracy_score(y_test, y_pred)

        report = classification_report(
            y_test,
            y_pred,
            target_names=self.label_encoder.classes_,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, y_pred)

        self.metrics = {
            "test_f1": test_f1,
            "test_accuracy": accuracy,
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
        cv_scores = cross_val_score(self.model, X, y, cv=CV_FOLDS, scoring="f1_macro")
        return {
            "cv_f1_mean": cv_scores.mean(),
            "cv_f1_std": cv_scores.std(),
            "cv_f1_scores": cv_scores.tolist(),
        }

    def tune_hyperparameters(
        self, X_train: np.ndarray, y_train: np.ndarray, cv: int = CV_FOLDS
    ) -> Dict[str, Any]:
        """Perform hyperparameter tuning using GridSearchCV.

        Args:
            X_train: Training features
            y_train: Training labels (encoded)
            cv: Number of cross-validation folds

        Returns:
            Best parameters and cv score
        """
        if self.model_type not in HYPERPARAM_GRIDS:
            raise ValueError(
                f"No hyperparameter grid for model type: {self.model_type}"
            )

        param_grid = HYPERPARAM_GRIDS[self.model_type]
        base_model = self._create_model()

        X_train_df = pd.DataFrame(X_train, columns=self.feature_cols)

        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
            verbose=1,
        )

        grid_search.fit(X_train_df, y_train)

        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        self.best_cv_score = grid_search.best_score_

        return {
            "best_params": self.best_params,
            "best_cv_score": self.best_cv_score,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict Nutri-Score grades.

        Args:
            X: Feature array

        Returns:
            Predicted grades (original labels, not encoded)
        """
        X_scaled = self.scaler.transform(X)
        X_df = pd.DataFrame(X_scaled, columns=self.feature_cols)
        y_pred_encoded = self.model.predict(X_df)
        return self.label_encoder.inverse_transform(y_pred_encoded)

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
            filepath = model_path / f"nutriscore_{self.model_type}.joblib"

        joblib.dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "label_encoder": self.label_encoder,
                "feature_cols": self.feature_cols,
                "metrics": self.metrics,
                "model_type": self.model_type,
                "parameters": self.parameters,
            },
            filepath,
        )
        return str(filepath)

    def plot_shap(self, X: np.ndarray, output_path: Optional[str] = None) -> None:
        """Plot SHAP values for each Nutri-Score grade.

        Generates bar plots showing feature impact for each grade (A-E).
        Works with XGBoost, LightGBM, and SVC classifiers.

        Args:
            X: Feature array to explain
            output_path: Path to save the plot (if None, displays plot)
        """

        if self.model is None:
            raise ValueError("Model must be trained before plotting SHAP values")

        X_scaled = self.scaler.transform(X)
        X_df = pd.DataFrame(X_scaled, columns=self.feature_cols)

        class_names = ["A", "B", "C", "D", "E"]

        title = "For Model: "

        if self.model_type == "xgboost":
            shap_values_list = self.model.get_booster().predict(
                xgb.DMatrix(X_df), pred_contribs=True
            )
            title += "XGBoost"

        elif self.model_type == "lightgbm":
            shap_values_list = self.model.predict_proba(X_df, pred_contrib=True).reshape([-1, 5, 8])
            title += "LightGBM"

        elif self.model_type == "svc":
            print("SVC is not supported yet")
            return
        else:
            raise ValueError(f"There is no model type: {self.model_type}, in NutriScoreModel")

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()

        for idx, grade in enumerate(class_names):
            shap_vals = shap_values_list[:, idx, :]
            shap_vals_features = shap_vals[:, :-1]

            mean_abs_shap = np.abs(shap_vals_features).mean(axis=0)
            sorted_idx = np.argsort(mean_abs_shap)[::-1]
            sorted_features = [self.feature_cols[i] for i in sorted_idx]
            sorted_values = mean_abs_shap[sorted_idx]

            colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(self.feature_cols)))
            axes[idx].barh(range(len(self.feature_cols)), sorted_values, color=colors)
            axes[idx].set_yticks(range(len(self.feature_cols)))
            axes[idx].set_yticklabels(sorted_features, fontsize=9)
            axes[idx].set_xlabel("Mean |SHAP Value|", fontsize=10)
            axes[idx].set_title(
                f"Grade {grade} - Feature Impact", fontsize=12, fontweight="bold"
            )
            axes[idx].invert_yaxis()
            axes[idx].grid(axis="x", alpha=0.3)

        axes[5].remove()
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            print(f"SHAP plot saved to: {output_path}")
        else:
            plt.show()

        plt.close()

    @classmethod
    def load(cls, filepath: str) -> "NutriScoreModel":
        """Load a saved model.

        Args:
            filepath: Path to saved model

        Returns:
            Loaded NutriScoreModel instance
        """
        data = joblib.load(filepath)
        instance = cls(model_type=data["model_type"])
        instance.model = data["model"]
        instance.scaler = data["scaler"]
        instance.label_encoder = data["label_encoder"]
        instance.parameters = data.get("parameters", BEST_PARAM)
        instance.metrics = data.get("metrics", {})
        return instance


def train_nutriscore_models(
    df: pd.DataFrame, save_models: bool = True, tune_hyperparams: bool = False
) -> dict[str, NutriScoreModel]:
    """Train all Nutri-Score models and return the best one.

    Args:
        df: Input DataFrame
        save_models: Whether to save models to disk
        tune_hyperparams: Whether to run hyperparameter tuning

    Returns:
        Dictionary of trained models
    """
    np.random.seed(RANDOM_SEED)

    results = {}
    feature_cols = [col for col in df.columns if col != "nutriscore_grade"]
    model_types = ["xgboost", "lightgbm", "svc"]

    for model_type in model_types:
        print(f"\nTraining {model_type.upper()}...")

        model = NutriScoreModel(model_type=model_type, feature_cols=feature_cols)
        X_train, X_test, y_train, y_test = model.prepare_data(df, fit=True)
        if tune_hyperparams:
            print(f"  Tuning hyperparameters...")
            tune_results = model.tune_hyperparameters(X_train, y_train)
            print(f"  Best params: {tune_results['best_params']}")
            print(f"  Best CV F1: {tune_results['best_cv_score']:.4f}")

            X_train_df = pd.DataFrame(X_train, columns=model.feature_cols)
            train_pred = model.model.predict(X_train_df)

            train_metrics = {
                "train_f1": f1_score(y_train, train_pred, average="macro"),
                "train_accuracy": accuracy_score(y_train, train_pred),
            }

        else:
            train_metrics = model.train(X_train, y_train)

        print(f"  Train F1: {train_metrics['train_f1']:.4f}")
        print(f"  Train Accuracy: {train_metrics['train_accuracy']:.4f}")

        test_metrics = model.evaluate(X_test, y_test)
        print(f"  Test F1: {test_metrics['test_f1']:.4f}")
        print(f"  Test Accuracy: {test_metrics['test_accuracy']:.4f}")

        if save_models:
            model.save()

        results[model_type] = model

    return results


def get_best_model(results: Dict[str, NutriScoreModel]) -> Tuple[str, NutriScoreModel]:
    """Get the best model based on F1-macro score.

    Args:
        results: Dictionary of trained models

    Returns:
        Tuple of (model_type, best_model)
    """
    best_type = max(results, key=lambda k: results[k].metrics["test_f1"])
    return best_type, results[best_type]
