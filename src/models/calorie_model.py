"""Calorie Prediction Model using Machine Learning.

This module implements a regression model to predict calorie content (energy-kcal_100g)
based on macronutrient content.

Features: fat, saturated-fat, carbohydrates, sugars, fiber, proteins, salt, sodium
Target: energy-kcal_100g (continuous)

Models: XGBoost, LightGBM
Evaluation: R² (primary), RMSE, MAE
"""

import json
import joblib
import warnings
import numpy as np
import numpy.typing as npt
import pandas as pd
from pathlib import Path
from typing import Optional, Any
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

warnings.filterwarnings(
    "ignore", category=UserWarning, module="sklearn.utils.validation"
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.config import RANDOM_SEED, TEST_SIZE, CV_FOLDS, MODEL_DIR


FEATURE_COLS = [
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "sodium_100g",
]

XGBOOST_PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.6, 0.7, 0.8],
    "colsample_bytree": [0.6, 0.7, 0.8],
    "reg_alpha": [0, 0.1, 0.5, 1.0],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0],
    "min_child_weight": [1, 3, 5],
}

LIGHTGBM_PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 7, -1],
    "learning_rate": [0.01, 0.05, 0.1],
    "num_leaves": [15, 31, 63],
    "subsample": [0.6, 0.7, 0.8],
    "colsample_bytree": [0.6, 0.7, 0.8],
    "reg_alpha": [0, 0.1, 0.5, 1.0],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0],
    "min_child_samples": [5, 10, 20],
}


class CalorieModel:
    """Regression model for calorie prediction."""

    def __init__(self, model_type: str = "xgboost", random_state: int = RANDOM_SEED):
        """Initialize the model.

        Args:
            model_type: One of 'xgboost', 'lightgbm'
            random_state: Random seed for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_cols = FEATURE_COLS
        self.metrics = {}

    def _create_model(self) -> Any:
        """Create the specified model instance."""
        match self.model_type:
            case "xgboost":
                return XGBRegressor(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=self.random_state,
                    feature_names=None,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    min_child_weight=1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                )
            case "lightgbm":
                return LGBMRegressor(
                    n_estimators=100,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=self.random_state,
                    verbose=-1,
                    feature_names=None,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    min_child_samples=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                )
            case _:
                raise ValueError(f"Unknown model type: {self.model_type}")

    def prepare_data(
        self, df_clean: pd.DataFrame, fit: bool = True
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        """Prepare features and target from DataFrame.

        Args:
            df: Input DataFrame
            fit: Whether to fit the scaler

        Returns:
            X_train, X_test, y_train, y_test arrays
        """
        df_clean.dropna(subset=["energy-kcal_100g"], inplace=True)
        for par in self.feature_cols:
            mean = df_clean[par].mean()
            df_clean[par] = df_clean[par].fillna(value=mean)

        X = df_clean[self.feature_cols].values
        y = df_clean["energy-kcal_100g"].values

        if fit:
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=self.random_state
        )

        return X_train, X_test, y_train, y_test

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> dict[str, float]:
        """Train the model.

        Args:
            X_train: Training features
            y_train: Training targets

        Returns:
            Training metrics
        """
        self.model = self._create_model()
        self.model.fit(X_train, y_train)

        train_pred = self.model.predict(X_train)
        train_r2 = r2_score(y_train, train_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        train_mae = mean_absolute_error(y_train, train_pred)

        return {
            "train_r2": train_r2,
            "train_rmse": train_rmse,
            "train_mae": train_mae,
        }

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
        """Evaluate the model on test data.

        Args:
            X_test: Test features
            y_test: Test targets

        Returns:
            Dictionary with evaluation metrics
        """
        y_pred = self.model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        self.metrics = {
            "r2": r2,
            "rmse": rmse,
            "mae": mae,
            "model_type": self.model_type,
        }

        return self.metrics

    def tune_hyperparameters(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        cv: int = CV_FOLDS,
        n_jobs: int = -1,
    ) -> dict[str, Any]:
        """Perform GridSearch for hyperparameter tuning.

        Args:
            X_train: Training features
            y_train: Training targets
            cv: Number of cross-validation folds
            n_jobs: Number of parallel jobs (-1 for all cores)

        Returns:
            Dictionary with best parameters, best score, and all results
        """
        param_grids = {
            "xgboost": XGBOOST_PARAM_GRID,
            "lightgbm": LIGHTGBM_PARAM_GRID,
        }

        if self.model_type not in param_grids:
            raise ValueError(
                f"Hyperparameter tuning not supported for: {self.model_type}"
            )

        base_model = self._create_model()
        param_grid = param_grids[self.model_type]

        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=cv,
            scoring="r2",
            n_jobs=n_jobs,
            verbose=1,
        )

        grid_search.fit(X_train, y_train)

        self.model = grid_search.best_estimator_

        train_pred = self.model.predict(X_train)
        train_r2 = r2_score(y_train, train_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        train_mae = mean_absolute_error(y_train, train_pred)

        return {
            "best_params": grid_search.best_params_,
            "best_cv_score": grid_search.best_score_,
            "cv_results": pd.DataFrame(grid_search.cv_results_).to_dict(),
            "train_r2": train_r2,
            "train_rmse": train_rmse,
            "train_mae": train_mae,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict calorie content.

        Args:
            X: Feature array

        Returns:
            Predicted calorie values
        """
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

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
            filepath = model_path / f"calorie_{self.model_type}.joblib"

        joblib.dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "feature_cols": self.feature_cols,
                "metrics": self.metrics,
                "model_type": self.model_type,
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
    def load(cls, filepath: str) -> "CalorieModel":
        """Load a saved model.

        Args:
            filepath: Path to saved model

        Returns:
            Loaded CalorieModel instance
        """
        data = joblib.load(filepath)
        instance = cls(model_type=data["model_type"])
        instance.model = data["model"]
        instance.scaler = data["scaler"]
        instance.metrics = data.get("metrics", {})
        return instance


def train_calorie_models(
    df: pd.DataFrame, save_models: bool = True, tune_hyperparameters: bool = False
) -> dict[str, CalorieModel]:
    """Train all Calorie models and return the best one.

    Args:
        df: Input DataFrame
        save_models: Whether to save models to disk

    Returns:
        Dictionary of trained models
    """
    np.random.seed(RANDOM_SEED)

    results = {}
    model_types = ["lightgbm", "xgboost"]

    for model_type in model_types:
        print(f"\nTraining {model_type.upper()}...")

        model = CalorieModel(model_type=model_type)
        X_train, X_test, y_train, y_test = model.prepare_data(df, fit=True)

        if tune_hyperparameters:
            print(f"  Tuning hyperparameters with GridSearchCV...")
            tuning_metrics = model.tune_hyperparameters(X_train, y_train)
            print(f"  Best params: {tuning_metrics['best_params']}")
            print(f"  Best CV R²: {tuning_metrics['best_cv_score']:.4f}")
        else:
            train_metrics = model.train(X_train, y_train)
            print(f"  Train R²: {train_metrics['train_r2']:.4f}")
            print(f"  Train RMSE: {train_metrics['train_rmse']:.4f}")
            print(f"  Train MAE: {train_metrics['train_mae']:.4f}")

        test_metrics = model.evaluate(X_test, y_test)
        print(f"  Test R²: {test_metrics['r2']:.4f}")
        print(f"  Test RMSE: {test_metrics['rmse']:.4f}")
        print(f"  Test MAE: {test_metrics['mae']:.4f}")

        if save_models:
            model.save()

        results[model_type] = model

    return results


def get_best_model(results: dict[str, CalorieModel]) -> tuple[str, CalorieModel]:
    """Get the best model based on R² score.

    Args:
        results: Dictionary of trained models

    Returns:
        Tuple of (model_type, best_model)
    """
    best_type = max(results, key=lambda k: results[k].metrics["r2"])
    return best_type, results[best_type]
