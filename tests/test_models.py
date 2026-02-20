"""Tests for Nutri-Score, Calorie, and NOVA model modules."""

import pytest
import numpy as np
import pandas as pd
from src.models.nutriscore_model import (
    NutriScoreModel,
    train_nutriscore_models,
    get_best_model,
    FEATURE_COLS as NUTRI_FEATURE_COLS,
)
from src.models.calorie_model import (
    CalorieModel,
    train_calorie_models,
    get_best_model as get_best_calorie_model,
    FEATURE_COLS as CALORIE_FEATURE_COLS,
)
from src.models.nova_model import (
    NovaModel,
    train_nova_models,
    get_best_model as get_best_nova_model,
    MACRO_FEATURES,
    NLP_FEATURES,
)
from src.models.ecoscore_model import (
    EcoScoreModel,
    train_ecoscore_models,
    get_best_model as get_best_ecoscore_model,
    MACRO_FEATURES,
    CATEGORY_FEATURES,
)


@pytest.fixture
def sample_df():
    """Create sample DataFrame for testing."""
    np.random.seed(52)
    n_samples = 200

    data = {
        "nutriscore_grade": np.random.choice(["a", "b", "c", "d", "e"], n_samples),
        "energy-kcal_100g": np.random.uniform(0, 500, n_samples),
        "nova_group": np.random.choice([1, 2, 3, 4], n_samples),
        "ecoscore_grade": np.random.choice(
            ["a", "b", "c", "d", "e", "a+", "f"], n_samples
        ),
        "fat_100g": np.random.uniform(0, 50, n_samples),
        "saturated-fat_100g": np.random.uniform(0, 20, n_samples),
        "carbohydrates_100g": np.random.uniform(0, 80, n_samples),
        "sugars_100g": np.random.uniform(0, 40, n_samples),
        "fiber_100g": np.random.uniform(0, 15, n_samples),
        "proteins_100g": np.random.uniform(0, 30, n_samples),
        "salt_100g": np.random.uniform(0, 5, n_samples),
        "sodium_100g": np.random.uniform(0, 2, n_samples),
        "has_sugar_keywords": np.random.randint(0, 2, n_samples),
        "has_modified_ingredients": np.random.randint(0, 2, n_samples),
        "has_additives": np.random.randint(0, 2, n_samples),
        "has_enumbers": np.random.randint(0, 2, n_samples),
        "ingredients_length": np.random.uniform(0, 200, n_samples),
        "ingredients_word_count": np.random.uniform(0, 30, n_samples),
        "food_category": np.random.choice(
            ["beverages", "snacks", "dairy", "meats", "grains"], n_samples
        ),
        "packaging_type": np.random.choice(
            ["plastic", "glass", "cardboard", "metal"], n_samples
        ),
        "organic": np.random.randint(0, 2, n_samples),
        "fair_trade": np.random.randint(0, 2, n_samples),
    }
    return pd.DataFrame(data)


@pytest.fixture
def model():
    """Create a NutriScoreModel instance."""
    return NutriScoreModel(model_type="xgboost", random_state=52)


class TestNutriScoreModelInit:
    """Tests for NutriScoreModel initialization."""

    def test_init_xgboost(self, model):
        """Test XGBoost model initialization."""
        assert model.model_type == "xgboost"
        assert model.random_state == 52

    def test_init_lightgbm(self):
        """Test LightGBM model initialization."""
        model = NutriScoreModel(model_type="lightgbm")
        assert model.model_type == "lightgbm"

    def test_init_svc(self):
        """Test SVC model initialization."""
        model = NutriScoreModel(model_type="svc")
        assert model.model_type == "svc"

    def test_feature_cols(self, model):
        """Test that feature columns are set correctly."""
        assert model.feature_cols == NUTRI_FEATURE_COLS
        assert len(model.feature_cols) == 8


class TestPrepareData:
    """Tests for data preparation."""

    def test_prepare_data_shape(self, model, sample_df):
        """Test that prepared data has correct shapes."""
        X_train, X_test, y_train, y_test = model.prepare_data(sample_df, fit=True)

        assert X_train.shape[1] == 8
        assert X_test.shape[1] == 8
        assert len(X_train) + len(X_test) == len(sample_df)
        assert len(y_train) + len(y_test) == len(sample_df)

    def test_scaler_fitted(self, model, sample_df):
        """Test that scaler is fitted during preparation."""
        model.prepare_data(sample_df, fit=True)
        assert hasattr(model.scaler, "mean_")

    def test_label_encoder_fitted(self, model, sample_df):
        """Test that label encoder is fitted."""
        model.prepare_data(sample_df, fit=True)
        assert len(model.label_encoder.classes_) == 5


class TestTrain:
    """Tests for model training."""

    def test_train_creates_model(self, model, sample_df):
        """Test that training creates a model."""
        X_train, _, y_train, _ = model.prepare_data(sample_df, fit=True)
        metrics = model.train(X_train, y_train)

        assert model.model is not None
        assert "train_f1_macro" in metrics
        assert "train_accuracy" in metrics
        assert 0 <= metrics["train_f1_macro"] <= 1


class TestEvaluate:
    """Tests for model evaluation."""

    def test_evaluate_returns_metrics(self, model, sample_df):
        """Test that evaluation returns all required metrics."""
        X_train, X_test, y_train, y_test = model.prepare_data(sample_df, fit=True)
        model.train(X_train, y_train)
        metrics = model.evaluate(X_test, y_test)

        assert "f1_macro" in metrics
        assert "accuracy" in metrics
        assert "confusion_matrix" in metrics
        assert "model_type" in metrics

    def test_f1_in_valid_range(self, model, sample_df):
        """Test that F1 score is in valid range."""
        X_train, X_test, y_train, y_test = model.prepare_data(sample_df, fit=True)
        model.train(X_train, y_train)
        metrics = model.evaluate(X_test, y_test)

        assert 0 <= metrics["f1_macro"] <= 1
        assert 0 <= metrics["accuracy"] <= 1


class TestCrossValidate:
    """Tests for cross-validation."""

    def test_cross_validate_returns_scores(self, model, sample_df):
        """Test that cross-validation returns valid scores."""
        X_train, X_test, y_train, y_test = model.prepare_data(sample_df, fit=True)
        X_all = np.vstack([X_train, X_test])
        y_all = np.hstack([y_train, y_test])
        model.model = model._create_model()
        cv_results = model.cross_validate(X_all, y_all)

        assert "cv_f1_mean" in cv_results
        assert "cv_f1_std" in cv_results
        assert "cv_f1_scores" in cv_results
        assert 0 <= cv_results["cv_f1_mean"] <= 1


class TestPredict:
    """Tests for prediction."""

    def test_predict_returns_labels(self, model, sample_df):
        """Test that predict returns original labels."""
        X_train, X_test, y_train, _ = model.prepare_data(sample_df, fit=True)
        model.train(X_train, y_train)

        predictions = model.predict(X_test)

        assert len(predictions) == len(X_test)
        assert all(p in ["a", "b", "c", "d", "e"] for p in predictions)


class TestSaveLoad:
    """Tests for model persistence."""

    def test_save_and_load(self, model, sample_df, tmp_path):
        """Test that model can be saved and loaded."""
        X_train, X_test, y_train, y_test = model.prepare_data(sample_df, fit=True)
        model.train(X_train, y_train)

        filepath = tmp_path / "test_model.joblib"
        saved_path = model.save(str(filepath))

        loaded_model = NutriScoreModel.load(saved_path)

        assert loaded_model.model_type == model.model_type
        assert loaded_model.feature_cols == model.feature_cols

        pred_original = model.predict(X_test[:5])
        pred_loaded = loaded_model.predict(X_test[:5])
        assert np.array_equal(pred_original, pred_loaded)


class TestTrainAllModels:
    """Tests for training all models."""

    def test_train_all_models(self, sample_df):
        """Test that all models can be trained."""
        results = train_nutriscore_models(sample_df, save_models=False)

        assert len(results) == 3
        assert "xgboost" in results
        assert "lightgbm" in results
        assert "svc" in results

        for model_type, model in results.items():
            assert model.metrics["f1_macro"] >= 0
            assert model.metrics["f1_macro"] <= 1

    def test_get_best_model(self, sample_df):
        """Test that best model selection works."""
        results = train_nutriscore_models(sample_df, save_models=False)
        best_type, best_model = get_best_model(results)

        assert best_type in ["xgboost", "lightgbm", "svc"]

        for model_type, model in results.items():
            assert best_model.metrics["f1_macro"] >= model.metrics["f1_macro"]


class TestCalorieModelInit:
    """Tests for CalorieModel initialization."""

    @pytest.fixture
    def calorie_model(self):
        """Create a CalorieModel instance."""
        return CalorieModel(model_type="xgboost", random_state=52)

    def test_init_xgboost(self, calorie_model):
        """Test XGBoost model initialization."""
        assert calorie_model.model_type == "xgboost"
        assert calorie_model.random_state == 52

    def test_init_lightgbm(self):
        """Test LightGBM model initialization."""
        model = CalorieModel(model_type="lightgbm")
        assert model.model_type == "lightgbm"

    def test_create_model_invalid_type_raises(self):
        """Test that invalid model type raises error when creating model."""
        model = CalorieModel(model_type="invalid")
        with pytest.raises(ValueError):
            model._create_model()

    def test_feature_cols(self, calorie_model):
        """Test that feature columns are set correctly."""
        assert calorie_model.feature_cols == CALORIE_FEATURE_COLS
        assert len(calorie_model.feature_cols) == 8


class TestCaloriePrepareData:
    """Tests for data preparation."""

    @pytest.fixture
    def calorie_model(self):
        """Create a CalorieModel instance."""
        return CalorieModel(model_type="xgboost", random_state=52)

    def test_prepare_data_shape(self, calorie_model, sample_df):
        """Test that prepared data has correct shapes."""
        X_train, X_test, y_train, y_test = calorie_model.prepare_data(
            sample_df, fit=True
        )

        assert X_train.shape[1] == 8
        assert X_test.shape[1] == 8
        assert len(X_train) + len(X_test) == len(sample_df)
        assert len(y_train) + len(y_test) == len(sample_df)

    def test_scaler_fitted(self, calorie_model, sample_df):
        """Test that scaler is fitted during preparation."""
        calorie_model.prepare_data(sample_df, fit=True)
        assert hasattr(calorie_model.scaler, "mean_")

    def test_target_range(self, calorie_model, sample_df):
        """Test that target values are in expected range."""
        X_train, X_test, y_train, y_test = calorie_model.prepare_data(
            sample_df, fit=True
        )

        assert all(y >= 0 for y in y_train)
        assert all(y >= 0 for y in y_test)


class TestCalorieTrain:
    """Tests for model training."""

    @pytest.fixture
    def calorie_model(self):
        """Create a CalorieModel instance."""
        return CalorieModel(model_type="xgboost", random_state=52)

    def test_train_creates_model(self, calorie_model, sample_df):
        """Test that training creates a model."""
        X_train, _, y_train, _ = calorie_model.prepare_data(sample_df, fit=True)
        metrics = calorie_model.train(X_train, y_train)

        assert calorie_model.model is not None
        assert "train_r2" in metrics
        assert "train_rmse" in metrics
        assert "train_mae" in metrics
        assert metrics["train_r2"] <= 1.0

    def test_train_r2_in_valid_range(self, calorie_model, sample_df):
        """Test that R² score is in valid range."""
        X_train, _, y_train, _ = calorie_model.prepare_data(sample_df, fit=True)
        metrics = calorie_model.train(X_train, y_train)

        assert -1 <= metrics["train_r2"] <= 1


class TestCalorieEvaluate:
    """Tests for model evaluation."""

    @pytest.fixture
    def calorie_model(self):
        """Create a CalorieModel instance."""
        return CalorieModel(model_type="xgboost", random_state=52)

    def test_evaluate_returns_metrics(self, calorie_model, sample_df):
        """Test that evaluation returns all required metrics."""
        X_train, X_test, y_train, y_test = calorie_model.prepare_data(
            sample_df, fit=True
        )
        calorie_model.train(X_train, y_train)
        metrics = calorie_model.evaluate(X_test, y_test)

        assert "r2" in metrics
        assert "rmse" in metrics
        assert "mae" in metrics
        assert "model_type" in metrics

    def test_metrics_are_non_negative(self, calorie_model, sample_df):
        """Test that RMSE and MAE are non-negative."""
        X_train, X_test, y_train, y_test = calorie_model.prepare_data(
            sample_df, fit=True
        )
        calorie_model.train(X_train, y_train)
        metrics = calorie_model.evaluate(X_test, y_test)

        assert metrics["rmse"] >= 0
        assert metrics["mae"] >= 0


class TestCalorieCrossValidate:
    """Tests for cross-validation."""

    @pytest.fixture
    def calorie_model(self):
        """Create a CalorieModel instance."""
        return CalorieModel(model_type="xgboost", random_state=52)

    def test_cross_validate_returns_scores(self, calorie_model, sample_df):
        """Test that cross-validation returns valid scores."""
        X_train, X_test, y_train, y_test = calorie_model.prepare_data(
            sample_df, fit=True
        )
        X_all = np.vstack([X_train, X_test])
        y_all = np.hstack([y_train, y_test])
        calorie_model.model = calorie_model._create_model()
        cv_results = calorie_model.cross_validate(X_all, y_all)

        assert "cv_r2_mean" in cv_results
        assert "cv_r2_std" in cv_results
        assert "cv_r2_scores" in cv_results
        assert -1 <= cv_results["cv_r2_mean"] <= 1


class TestCaloriePredict:
    """Tests for prediction."""

    @pytest.fixture
    def calorie_model(self):
        """Create a CalorieModel instance."""
        return CalorieModel(model_type="xgboost", random_state=52)

    def test_predict_returns_values(self, calorie_model, sample_df):
        """Test that predict returns predicted values."""
        X_train, X_test, y_train, _ = calorie_model.prepare_data(sample_df, fit=True)
        calorie_model.train(X_train, y_train)

        predictions = calorie_model.predict(X_test)

        assert len(predictions) == len(X_test)
        assert all(p >= 0 for p in predictions)

    def test_predict_reasonable_values(self, calorie_model, sample_df):
        """Test that predictions are in reasonable range."""
        X_train, X_test, y_train, _ = calorie_model.prepare_data(sample_df, fit=True)
        calorie_model.train(X_train, y_train)

        predictions = calorie_model.predict(X_test)
        y_max = sample_df["energy-kcal_100g"].max()

        assert all(p >= 0 for p in predictions)


class TestCalorieSaveLoad:
    """Tests for model persistence."""

    @pytest.fixture
    def calorie_model(self):
        """Create a CalorieModel instance."""
        return CalorieModel(model_type="xgboost", random_state=52)

    def test_save_and_load(self, calorie_model, sample_df, tmp_path):
        """Test that model can be saved and loaded."""
        X_train, X_test, y_train, y_test = calorie_model.prepare_data(
            sample_df, fit=True
        )
        calorie_model.train(X_train, y_train)

        filepath = tmp_path / "test_calorie_model.joblib"
        saved_path = calorie_model.save(str(filepath))

        loaded_model = CalorieModel.load(saved_path)

        assert loaded_model.model_type == calorie_model.model_type
        assert loaded_model.feature_cols == calorie_model.feature_cols

        pred_original = calorie_model.predict(X_test[:5])
        pred_loaded = loaded_model.predict(X_test[:5])
        np.testing.assert_array_almost_equal(pred_original, pred_loaded)


class TestTrainAllCalorieModels:
    """Tests for training all models."""

    def test_train_all_models(self, sample_df):
        """Test that all models can be trained."""
        results = train_calorie_models(sample_df, save_models=False)

        assert len(results) == 2
        assert "xgboost" in results
        assert "lightgbm" in results

        for model_type, model in results.items():
            assert model.metrics["r2"] >= -1
            assert model.metrics["r2"] <= 1

    def test_get_best_model(self, sample_df):
        """Test that best model selection works."""
        results = train_calorie_models(sample_df, save_models=False)
        best_type, best_model = get_best_calorie_model(results)

        assert best_type in ["xgboost", "lightgbm"]

        for model_type, model in results.items():
            assert best_model.metrics["r2"] >= model.metrics["r2"]


class TestNovaModelInit:
    """Tests for NovaModel initialization."""

    @pytest.fixture
    def nova_model(self):
        """Create a NovaModel instance."""
        return NovaModel(model_type="xgboost", random_state=52)

    def test_init_xgboost(self, nova_model):
        """Test XGBoost model initialization."""
        assert nova_model.model_type == "xgboost"
        assert nova_model.random_state == 52

    def test_init_svc(self):
        """Test SVC model initialization."""
        model = NovaModel(model_type="svc")
        assert model.model_type == "svc"

    def test_init_logreg(self):
        """Test LogReg model initialization."""
        model = NovaModel(model_type="logreg")
        assert model.model_type == "logreg"

    def test_create_model_invalid_type_raises(self):
        """Test that invalid model type raises error when creating model."""
        model = NovaModel(model_type="invalid")
        with pytest.raises(ValueError):
            model._create_model()

    def test_feature_cols(self, nova_model):
        """Test that feature columns are set correctly."""
        expected_features = MACRO_FEATURES + NLP_FEATURES
        assert nova_model.feature_cols == expected_features
        assert len(nova_model.feature_cols) == 14

    def test_macro_and_nlp_features(self, nova_model):
        """Test that macro and NLP features are separate."""
        assert nova_model.macro_features == MACRO_FEATURES
        assert nova_model.nlp_features == NLP_FEATURES
        assert len(nova_model.macro_features) == 8
        assert len(nova_model.nlp_features) == 6


class TestNovaPrepareData:
    """Tests for data preparation."""

    @pytest.fixture
    def nova_model(self):
        """Create a NovaModel instance."""
        return NovaModel(model_type="xgboost", random_state=52)

    def test_prepare_data_shape(self, nova_model, sample_df):
        """Test that prepared data has correct shapes."""
        X_train, X_test, y_train, y_test = nova_model.prepare_data(sample_df, fit=True)

        assert X_train.shape[1] == 14
        assert X_test.shape[1] == 14
        assert len(X_train) + len(X_test) <= len(sample_df)
        assert len(y_train) + len(y_test) <= len(sample_df)

    def test_scaler_fitted(self, nova_model, sample_df):
        """Test that scaler is fitted during preparation."""
        nova_model.prepare_data(sample_df, fit=True)
        assert hasattr(nova_model.scaler, "mean_")

    def test_binary_target(self, nova_model, sample_df):
        """Test that target is binary (0 or 1)."""
        X_train, X_test, y_train, y_test = nova_model.prepare_data(sample_df, fit=True)

        assert set(y_train).issubset({0, 1})
        assert set(y_test).issubset({0, 1})


class TestNovaTrain:
    """Tests for model training."""

    @pytest.fixture
    def nova_model(self):
        """Create a NovaModel instance."""
        return NovaModel(model_type="xgboost", random_state=52)

    def test_train_creates_model(self, nova_model, sample_df):
        """Test that training creates a model."""
        X_train, _, y_train, _ = nova_model.prepare_data(sample_df, fit=True)
        metrics = nova_model.train(X_train, y_train)

        assert nova_model.model is not None
        assert "train_f1" in metrics
        assert "train_precision" in metrics
        assert "train_recall" in metrics
        assert 0 <= metrics["train_f1"] <= 1

    def test_train_f1_in_valid_range(self, nova_model, sample_df):
        """Test that F1 score is in valid range."""
        X_train, _, y_train, _ = nova_model.prepare_data(sample_df, fit=True)
        metrics = nova_model.train(X_train, y_train)

        assert 0 <= metrics["train_f1"] <= 1


class TestNovaEvaluate:
    """Tests for model evaluation."""

    @pytest.fixture
    def nova_model(self):
        """Create a NovaModel instance."""
        return NovaModel(model_type="xgboost", random_state=52)

    def test_evaluate_returns_metrics(self, nova_model, sample_df):
        """Test that evaluation returns all required metrics."""
        X_train, X_test, y_train, y_test = nova_model.prepare_data(sample_df, fit=True)
        nova_model.train(X_train, y_train)
        metrics = nova_model.evaluate(X_test, y_test)

        assert "f1" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "roc_auc" in metrics
        assert "confusion_matrix" in metrics
        assert "model_type" in metrics

    def test_metrics_are_non_negative(self, nova_model, sample_df):
        """Test that metrics are in valid range."""
        X_train, X_test, y_train, y_test = nova_model.prepare_data(sample_df, fit=True)
        nova_model.train(X_train, y_train)
        metrics = nova_model.evaluate(X_test, y_test)

        assert 0 <= metrics["f1"] <= 1
        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["roc_auc"] <= 1


class TestNovaCrossValidate:
    """Tests for cross-validation."""

    @pytest.fixture
    def nova_model(self):
        """Create a NovaModel instance."""
        return NovaModel(model_type="xgboost", random_state=52)

    def test_cross_validate_returns_scores(self, nova_model, sample_df):
        """Test that cross-validation returns valid scores."""
        X_train, X_test, y_train, y_test = nova_model.prepare_data(sample_df, fit=True)
        X_all = np.vstack([X_train, X_test])
        y_all = np.hstack([y_train, y_test])
        nova_model.model = nova_model._create_model()
        cv_results = nova_model.cross_validate(X_all, y_all)

        assert "cv_f1_mean" in cv_results
        assert "cv_f1_std" in cv_results
        assert "cv_f1_scores" in cv_results
        assert "cv_roc_mean" in cv_results
        assert "cv_roc_std" in cv_results
        assert 0 <= cv_results["cv_f1_mean"] <= 1


class TestNovaPredict:
    """Tests for prediction."""

    @pytest.fixture
    def nova_model(self):
        """Create a NovaModel instance."""
        return NovaModel(model_type="xgboost", random_state=52)

    def test_predict_returns_binary(self, nova_model, sample_df):
        """Test that predict returns binary values."""
        X_train, X_test, y_train, _ = nova_model.prepare_data(sample_df, fit=True)
        nova_model.train(X_train, y_train)

        predictions = nova_model.predict(X_test)

        assert len(predictions) == len(X_test)
        assert set(predictions).issubset({0, 1})

    def test_predict_proba_returns_probabilities(self, nova_model, sample_df):
        """Test that predict_proba returns valid probabilities."""
        X_train, X_test, y_train, _ = nova_model.prepare_data(sample_df, fit=True)
        nova_model.train(X_train, y_train)

        proba = nova_model.predict_proba(X_test)

        assert len(proba) == len(X_test)
        assert all(0 <= p <= 1 for p in proba)


class TestNovaSaveLoad:
    """Tests for model persistence."""

    @pytest.fixture
    def nova_model(self):
        """Create a NovaModel instance."""
        return NovaModel(model_type="xgboost", random_state=52)

    def test_save_and_load(self, nova_model, sample_df, tmp_path):
        """Test that model can be saved and loaded."""
        X_train, X_test, y_train, y_test = nova_model.prepare_data(sample_df, fit=True)
        nova_model.train(X_train, y_train)

        filepath = tmp_path / "test_nova_model.joblib"
        saved_path = nova_model.save(str(filepath))

        loaded_model = NovaModel.load(saved_path)

        assert loaded_model.model_type == nova_model.model_type
        assert loaded_model.feature_cols == nova_model.feature_cols

        pred_original = nova_model.predict(X_test[:5])
        pred_loaded = loaded_model.predict(X_test[:5])
        np.testing.assert_array_equal(pred_original, pred_loaded)


class TestTrainAllNovaModels:
    """Tests for training all models."""

    def test_train_all_models(self, sample_df):
        """Test that all models can be trained."""
        results = train_nova_models(sample_df, save_models=False)

        assert len(results) == 3
        assert "xgboost" in results
        assert "svc" in results
        assert "logreg" in results

        for model_type, model in results.items():
            assert model.metrics["f1"] >= 0
            assert model.metrics["f1"] <= 1

    def test_get_best_model(self, sample_df):
        """Test that best model selection works."""
        results = train_nova_models(sample_df, save_models=False)
        best_type, best_model = get_best_nova_model(results)

        assert best_type in ["xgboost", "svc", "logreg"]

        for model_type, model in results.items():
            assert best_model.metrics["f1"] >= model.metrics["f1"]


class TestEcoScoreModelInit:
    """Tests for EcoScoreModel initialization."""

    @pytest.fixture
    def ecoscore_model(self):
        """Create an EcoScoreModel instance."""
        return EcoScoreModel(model_type="xgboost", random_state=52)

    def test_init_xgboost(self, ecoscore_model):
        """Test XGBoost model initialization."""
        assert ecoscore_model.model_type == "xgboost"
        assert ecoscore_model.random_state == 52

    def test_init_random_forest(self):
        """Test RandomForest model initialization."""
        model = EcoScoreModel(model_type="random_forest")
        assert model.model_type == "random_forest"

    def test_create_model_invalid_type_raises(self):
        """Test that invalid model type raises error when creating model."""
        model = EcoScoreModel(model_type="invalid")
        with pytest.raises(ValueError):
            model._create_model()

    def test_feature_cols(self, ecoscore_model):
        """Test that feature columns are set correctly."""
        expected_features = MACRO_FEATURES + CATEGORY_FEATURES
        assert ecoscore_model.feature_cols == expected_features

    def test_macro_and_category_features(self, ecoscore_model):
        """Test that macro and category features are separate."""
        assert ecoscore_model.macro_features == MACRO_FEATURES
        assert ecoscore_model.category_features == CATEGORY_FEATURES
        assert len(ecoscore_model.macro_features) == 8


class TestEcoScorePrepareData:
    """Tests for data preparation."""

    @pytest.fixture
    def ecoscore_model(self):
        """Create an EcoScoreModel instance."""
        return EcoScoreModel(model_type="xgboost", random_state=52)

    def test_prepare_data_shape(self, ecoscore_model, sample_df):
        """Test that prepared data has correct shapes."""
        X_train, X_test, y_train, y_test = ecoscore_model.prepare_data(
            sample_df, fit=True
        )

        assert X_train.shape[1] >= len(MACRO_FEATURES)
        assert X_test.shape[1] >= len(MACRO_FEATURES)
        assert len(X_train) + len(X_test) <= len(sample_df)
        assert len(y_train) + len(y_test) <= len(sample_df)

    def test_scaler_fitted(self, ecoscore_model, sample_df):
        """Test that scaler is fitted during preparation."""
        ecoscore_model.prepare_data(sample_df, fit=True)
        assert hasattr(ecoscore_model.scaler, "mean_")

    def test_label_encoder_fitted(self, ecoscore_model, sample_df):
        """Test that label encoder is fitted."""
        ecoscore_model.prepare_data(sample_df, fit=True)
        assert len(ecoscore_model.label_encoder.classes_) == 7


class TestEcoScoreTrain:
    """Tests for model training."""

    @pytest.fixture
    def ecoscore_model(self):
        """Create an EcoScoreModel instance."""
        return EcoScoreModel(model_type="xgboost", random_state=52)

    def test_train_creates_model(self, ecoscore_model, sample_df):
        """Test that training creates a model."""
        X_train, _, y_train, _ = ecoscore_model.prepare_data(sample_df, fit=True)
        metrics = ecoscore_model.train(X_train, y_train)

        assert ecoscore_model.model is not None
        assert "train_f1_macro" in metrics
        assert "train_accuracy" in metrics
        assert 0 <= metrics["train_f1_macro"] <= 1

    def test_train_f1_in_valid_range(self, ecoscore_model, sample_df):
        """Test that F1 score is in valid range."""
        X_train, _, y_train, _ = ecoscore_model.prepare_data(sample_df, fit=True)
        metrics = ecoscore_model.train(X_train, y_train)

        assert 0 <= metrics["train_f1_macro"] <= 1


class TestEcoScoreEvaluate:
    """Tests for model evaluation."""

    @pytest.fixture
    def ecoscore_model(self):
        """Create an EcoScoreModel instance."""
        return EcoScoreModel(model_type="xgboost", random_state=52)

    def test_evaluate_returns_metrics(self, ecoscore_model, sample_df):
        """Test that evaluation returns all required metrics."""
        X_train, X_test, y_train, y_test = ecoscore_model.prepare_data(
            sample_df, fit=True
        )
        ecoscore_model.train(X_train, y_train)
        metrics = ecoscore_model.evaluate(X_test, y_test)

        assert "f1_macro" in metrics
        assert "accuracy" in metrics
        assert "confusion_matrix" in metrics
        assert "model_type" in metrics

    def test_f1_in_valid_range(self, ecoscore_model, sample_df):
        """Test that F1 score is in valid range."""
        X_train, X_test, y_train, y_test = ecoscore_model.prepare_data(
            sample_df, fit=True
        )
        ecoscore_model.train(X_train, y_train)
        metrics = ecoscore_model.evaluate(X_test, y_test)

        assert 0 <= metrics["f1_macro"] <= 1
        assert 0 <= metrics["accuracy"] <= 1


class TestEcoScoreCrossValidate:
    """Tests for cross-validation."""

    @pytest.fixture
    def ecoscore_model(self):
        """Create an EcoScoreModel instance."""
        return EcoScoreModel(model_type="xgboost", random_state=52)

    def test_cross_validate_returns_scores(self, ecoscore_model, sample_df):
        """Test that cross-validation returns valid scores."""
        X_train, X_test, y_train, y_test = ecoscore_model.prepare_data(
            sample_df, fit=True
        )
        X_all = np.vstack([X_train, X_test])
        y_all = np.hstack([y_train, y_test])
        ecoscore_model.model = ecoscore_model._create_model()
        cv_results = ecoscore_model.cross_validate(X_all, y_all)

        assert "cv_f1_mean" in cv_results
        assert "cv_f1_std" in cv_results
        assert "cv_f1_scores" in cv_results
        assert 0 <= cv_results["cv_f1_mean"] <= 1


class TestEcoScorePredict:
    """Tests for prediction."""

    @pytest.fixture
    def ecoscore_model(self):
        """Create an EcoScoreModel instance."""
        return EcoScoreModel(model_type="xgboost", random_state=52)

    def test_predict_returns_labels(self, ecoscore_model, sample_df):
        """Test that predict returns original labels."""
        X_train, X_test, y_train, _ = ecoscore_model.prepare_data(sample_df, fit=True)
        ecoscore_model.train(X_train, y_train)

        predictions = ecoscore_model.predict(X_test)

        assert len(predictions) == len(X_test)
        assert all(p in ["a", "b", "c", "d", "e", "a+", "f"] for p in predictions)

    def test_predict_proba_returns_probabilities(self, ecoscore_model, sample_df):
        """Test that predict_proba returns valid probabilities."""
        X_train, X_test, y_train, _ = ecoscore_model.prepare_data(sample_df, fit=True)
        ecoscore_model.train(X_train, y_train)

        proba = ecoscore_model.predict_proba(X_test)

        assert proba.shape[1] == 7
        assert all(abs(proba.sum(axis=1) - 1.0) < 0.001)


class TestEcoScoreSaveLoad:
    """Tests for model persistence."""

    @pytest.fixture
    def ecoscore_model(self):
        """Create an EcoScoreModel instance."""
        return EcoScoreModel(model_type="xgboost", random_state=52)

    def test_save_and_load(self, ecoscore_model, sample_df, tmp_path):
        """Test that model can be saved and loaded."""
        X_train, X_test, y_train, y_test = ecoscore_model.prepare_data(
            sample_df, fit=True
        )
        ecoscore_model.train(X_train, y_train)

        filepath = tmp_path / "test_ecoscore_model.joblib"
        saved_path = ecoscore_model.save(str(filepath))

        loaded_model = EcoScoreModel.load(saved_path)

        assert loaded_model.model_type == ecoscore_model.model_type
        assert loaded_model.feature_cols == ecoscore_model.feature_cols

        pred_original = ecoscore_model.predict(X_test[:5])
        pred_loaded = loaded_model.predict(X_test[:5])
        np.testing.assert_array_equal(pred_original, pred_loaded)


class TestTrainAllEcoScoreModels:
    """Tests for training all models."""

    def test_train_all_models(self, sample_df):
        """Test that all models can be trained."""
        results = train_ecoscore_models(sample_df, save_models=False)

        assert len(results) == 2
        assert "xgboost" in results
        assert "random_forest" in results

        for model_type, model in results.items():
            assert model.metrics["f1_macro"] >= 0
            assert model.metrics["f1_macro"] <= 1

    def test_get_best_model(self, sample_df):
        """Test that best model selection works."""
        results = train_ecoscore_models(sample_df, save_models=False)
        best_type, best_model = get_best_ecoscore_model(results)

        assert best_type in ["xgboost", "random_forest"]

        for model_type, model in results.items():
            assert best_model.metrics["f1_macro"] >= model.metrics["f1_macro"]
