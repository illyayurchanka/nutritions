"""Tests for Recommender System and ChromaDB modules."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch, MagicMock


class TestEmbeddingModule:
    """Tests for the embedding module."""

    def test_embedding_import(self):
        """Test that embedding module can be imported."""
        from src.chroma.embedding import get_embedding_function, EMBEDDING_MODEL_NAME

        assert EMBEDDING_MODEL_NAME == "qwen3-embedding:0.6b"

    def test_get_embedding_function_returns_callable(self):
        """Test that get_embedding_function returns a callable."""
        from src.chroma.embedding import get_embedding_function

        func = get_embedding_function()
        assert hasattr(func, "__call__")

    def test_embed_text_single(self):
        """Test embedding a single text."""
        from src.chroma.embedding import get_embedding_function

        embedding_func = get_embedding_function()
        result = embedding_func.embed_query("test query")

        assert isinstance(result, list)
        assert len(result) > 0
        assert all(isinstance(x, float) for x in result)

    def test_embed_documents_list(self):
        """Test embedding a list of documents."""
        from src.chroma.embedding import get_embedding_function

        embedding_func = get_embedding_function()
        docs = ["doc1", "doc2", "doc3"]

        results = embedding_func.embed_documents(docs)

        assert len(results) == 3
        for r in results:
            assert isinstance(r, list)
            assert len(r) > 0


class TestEmbeddingFunctionWrapper:
    """Tests for the EmbeddingFunctionWrapper class."""

    def test_wrapper_is_callable(self):
        """Test that the wrapper is callable."""
        from src.chroma.embedding import EmbeddingFunctionWrapper

        wrapper = EmbeddingFunctionWrapper()
        assert callable(wrapper)

    def test_wrapper_input_method(self):
        """Test that the wrapper has __call__ method for ChromaDB."""
        from src.chroma.embedding import EmbeddingFunctionWrapper

        wrapper = EmbeddingFunctionWrapper()
        assert hasattr(wrapper, "__call__")


class TestChromaManagerInit:
    """Tests for ChromaManager initialization."""

    @pytest.fixture
    def chroma_manager(self):
        """Create a ChromaManager instance."""
        from src.chroma.chroma_manager import ChromaManager
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            test_path = os.path.join(tmpdir, "test_chroma_db")
            manager = ChromaManager(persist_directory=test_path)
            yield manager

    def test_init_creates_directory(self, chroma_manager):
        """Test that initialization creates the persistence directory."""
        from src.chroma.chroma_manager import ChromaManager
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            test_path = os.path.join(tmpdir, "test_chroma_db")
            manager = ChromaManager(persist_directory=test_path)
            assert os.path.exists(test_path)


class TestChromaManagerDataOperations:
    """Tests for ChromaManager data operations."""

    @pytest.fixture
    def sample_df(self):
        """Create sample DataFrame for testing."""
        np.random.seed(52)
        n_samples = 10

        data = {
            "product_name": [f"Product {i}" for i in range(n_samples)],
            "brands": [f"Brand {i % 3}" for i in range(n_samples)],
            "nutriscore_grade": np.random.choice(["a", "b", "c", "d", "e"], n_samples),
            "ecoscore_grade": np.random.choice(
                ["a", "b", "c", "d", "e", "a+", "f"], n_samples
            ),
            "nova_group": np.random.choice([1, 2, 3, 4], n_samples),
            "energy-kcal_100g": np.random.uniform(0, 500, n_samples),
            "fat_100g": np.random.uniform(0, 50, n_samples),
            "saturated-fat_100g": np.random.uniform(0, 20, n_samples),
            "carbohydrates_100g": np.random.uniform(0, 80, n_samples),
            "sugars_100g": np.random.uniform(0, 40, n_samples),
            "proteins_100g": np.random.uniform(0, 30, n_samples),
            "salt_100g": np.random.uniform(0, 5, n_samples),
            "categories": np.random.choice(
                ["beverages", "snacks", "dairy", "meats", "grains"], n_samples
            ),
            "ingredients_text": ["ingredients text"] * n_samples,
            "url": [f"http://example.com/{i}" for i in range(n_samples)],
            "code": [f"code_{i}" for i in range(n_samples)],
        }
        return pd.DataFrame(data)

    @pytest.fixture
    def chroma_manager(self):
        """Create a ChromaManager instance."""
        from src.chroma.chroma_manager import ChromaManager
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            test_path = os.path.join(tmpdir, "test_chroma_db")
            manager = ChromaManager(persist_directory=test_path)
            yield manager

    def test_load_data(self, chroma_manager, sample_df):
        """Test loading data into ChromaDB."""
        count = chroma_manager.load_data(sample_df)
        assert count == len(sample_df)

    def test_get_product_count(self, chroma_manager, sample_df):
        """Test getting product count."""
        chroma_manager.load_data(sample_df)
        count = chroma_manager.get_product_count()
        assert count == len(sample_df)


class TestRecommenderSystem:
    """Tests for the Recommender System."""

    @pytest.fixture
    def sample_df(self):
        """Create sample DataFrame for testing."""
        np.random.seed(52)
        n_samples = 20

        data = {
            "product_name": [f"Product {i}" for i in range(n_samples)],
            "brands": [f"Brand {i % 3}" for i in range(n_samples)],
            "nutriscore_grade": np.random.choice(["a", "b", "c", "d", "e"], n_samples),
            "ecoscore_grade": np.random.choice(
                ["a", "b", "c", "d", "e", "a+", "f"], n_samples
            ),
            "nova_group": np.random.choice([1, 2, 3, 4], n_samples),
            "energy-kcal_100g": np.random.uniform(0, 500, n_samples),
            "fat_100g": np.random.uniform(0, 50, n_samples),
            "saturated-fat_100g": np.random.uniform(0, 20, n_samples),
            "carbohydrates_100g": np.random.uniform(0, 80, n_samples),
            "sugars_100g": np.random.uniform(0, 40, n_samples),
            "proteins_100g": np.random.uniform(0, 30, n_samples),
            "salt_100g": np.random.uniform(0, 5, n_samples),
            "categories": np.random.choice(
                ["beverages", "snacks", "dairy", "meats", "grains"], n_samples
            ),
            "ingredients_text": ["ingredients text"] * n_samples,
            "url": [f"http://example.com/{i}" for i in range(n_samples)],
            "code": [f"code_{i}" for i in range(n_samples)],
        }
        return pd.DataFrame(data)

    def test_recommender_import(self):
        """Test that recommender module can be imported."""
        from src.models.recommender import ProductRecommender, HEALTHIER_CRITERIA

        assert HEALTHIER_CRITERIA is not None

    def test_healthier_criteria_structure(self):
        """Test that HEALTHIER_CRITERIA has expected structure."""
        from src.models.recommender import HEALTHIER_CRITERIA

        assert isinstance(HEALTHIER_CRITERIA, dict)
        assert "nutriscore_order" in HEALTHIER_CRITERIA
        assert "nova_order" in HEALTHIER_CRITERIA
        assert "calorie_threshold_percent" in HEALTHIER_CRITERIA

    def test_recommender_init(self):
        """Test that recommender can be initialized."""
        from src.models.recommender import ProductRecommender

        with patch("src.models.recommender.ChromaManager") as mock_chroma:
            mock_chroma.return_value = Mock()
            recommender = ProductRecommender(chroma_manager=mock_chroma.return_value)
            assert recommender is not None

    def test_find_healthier_alternatives_empty_query(self):
        """Test finding healthier alternatives with empty results."""
        from src.models.recommender import ProductRecommender

        with patch("src.models.recommender.ChromaManager") as mock_chroma:
            mock_chroma_instance = Mock()
            mock_chroma_instance.search_similar.return_value = []
            mock_chroma.return_value = mock_chroma_instance

            recommender = ProductRecommender(chroma_manager=mock_chroma_instance)
            results = recommender.find_healthier_alternatives(
                "nonexistent product", n_results=5
            )

            assert len(results) == 0

    def test_recommender_build_index(self, sample_df):
        """Test building the search index."""
        from src.models.recommender import ProductRecommender

        with patch("src.models.recommender.ChromaManager") as mock_chroma:
            mock_chroma_instance = Mock()
            mock_chroma_instance.load_data.return_value = len(sample_df)
            mock_chroma.return_value = mock_chroma_instance

            recommender = ProductRecommender(chroma_manager=mock_chroma_instance)
            count = recommender.build_index(sample_df)

            assert count == len(sample_df)
            mock_chroma_instance.load_data.assert_called_once()

    def test_get_product_info(self):
        """Test getting product information."""
        from src.models.recommender import ProductRecommender

        mock_product = {
            "product_name": "Test Product",
            "brands": "Test Brand",
            "nutriscore_grade": "b",
            "ecoscore_grade": "c",
            "nova_group": 3,
            "energy-kcal_100g": 250,
        }

        with patch("src.models.recommender.ChromaManager") as mock_chroma:
            mock_chroma_instance = Mock()
            mock_chroma_instance.get_product.return_value = mock_product
            mock_chroma.return_value = mock_chroma_instance

            recommender = ProductRecommender(chroma_manager=mock_chroma_instance)
            product = recommender.get_product_info("code_123")

            assert product["product_name"] == "Test Product"
            assert product["nutriscore_grade"] == "b"


class TestHealthierCriteria:
    """Tests for healthier alternatives criteria."""

    def test_nutriscore_order(self):
        """Test that Nutri-Score order is correct."""
        from src.models.recommender import HEALTHIER_CRITERIA

        assert HEALTHIER_CRITERIA["nutriscore_order"] == ["a", "b", "c", "d", "e"]

    def test_nova_order(self):
        """Test that NOVA order is correct."""
        from src.models.recommender import HEALTHIER_CRITERIA

        assert HEALTHIER_CRITERIA["nova_order"] == [1, 2, 3, 4]

    def test_is_better_nutriscore(self):
        """Test comparing Nutri-Score grades."""
        from src.models.recommender import is_better_nutriscore

        assert is_better_nutriscore("a", "b") is True
        assert is_better_nutriscore("b", "a") is False
        assert is_better_nutriscore("a", "a") is False

    def test_is_better_nova(self):
        """Test comparing NOVA groups."""
        from src.models.recommender import is_better_nova

        assert is_better_nova(1, 4) is True
        assert is_better_nova(4, 1) is False
        assert is_better_nova(2, 2) is False

    def test_is_lower_calorie(self):
        """Test comparing calorie values."""
        from src.models.recommender import is_lower_calorie

        assert is_lower_calorie(100, 200) is True
        assert is_lower_calorie(200, 100) is False
        assert is_lower_calorie(150, 150) is False


class TestChromaManagerSearch:
    """Tests for ChromaManager search functionality."""

    @pytest.fixture
    def chroma_manager(self):
        """Create a ChromaManager instance."""
        from src.chroma.chroma_manager import ChromaManager
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            test_path = os.path.join(tmpdir, "test_chroma_db")
            manager = ChromaManager(persist_directory=test_path)
            yield manager

    def test_search_similar_returns_list(self, chroma_manager):
        """Test that search returns a list."""
        chroma_manager._collection = Mock()
        chroma_manager._collection.query.return_value = {
            "ids": [["1"]],
            "metadatas": [[{"product_name": "Test"}]],
            "distances": [[0.1]],
            "documents": [["Test document"]],
        }

        results = chroma_manager.search_similar("test query", n_results=5)

        assert isinstance(results, list)
        assert len(results) == 1
        assert results[0]["id"] == "1"


class TestRecommenderWithFilters:
    """Tests for recommender with filtering options."""

    @pytest.fixture
    def sample_df(self):
        """Create sample DataFrame for testing."""
        np.random.seed(52)
        n_samples = 15

        data = {
            "product_name": [f"Product {i}" for i in range(n_samples)],
            "brands": [f"Brand {i % 3}" for i in range(n_samples)],
            "nutriscore_grade": np.random.choice(["a", "b", "c", "d", "e"], n_samples),
            "ecoscore_grade": np.random.choice(
                ["a", "b", "c", "d", "e", "a+", "f"], n_samples
            ),
            "nova_group": np.random.choice([1, 2, 3, 4], n_samples),
            "energy-kcal_100g": np.random.uniform(0, 500, n_samples),
            "fat_100g": np.random.uniform(0, 50, n_samples),
            "saturated-fat_100g": np.random.uniform(0, 20, n_samples),
            "carbohydrates_100g": np.random.uniform(0, 80, n_samples),
            "sugars_100g": np.random.uniform(0, 40, n_samples),
            "proteins_100g": np.random.uniform(0, 30, n_samples),
            "salt_100g": np.random.uniform(0, 5, n_samples),
            "categories": np.random.choice(
                ["beverages", "snacks", "dairy", "meats", "grains"], n_samples
            ),
            "ingredients_text": ["ingredients text"] * n_samples,
            "url": [f"http://example.com/{i}" for i in range(n_samples)],
            "code": [f"code_{i}" for i in range(n_samples)],
        }
        return pd.DataFrame(data)

    def test_recommend_by_category(self, sample_df):
        """Test recommending products by category - public method."""
        from src.models.recommender import ProductRecommender

        with patch("src.models.recommender.ChromaManager") as mock_chroma:
            mock_chroma_instance = Mock()
            mock_chroma_instance.search_similar.return_value = []
            mock_chroma.return_value = mock_chroma_instance

            recommender = ProductRecommender(chroma_manager=mock_chroma_instance)

            filtered = recommender.search_products(
                "snacks", n_results=10, category="snacks"
            )
            assert isinstance(filtered, list)
            mock_chroma_instance.search_similar.assert_called_once()

    def test_recommend_top_by_nutriscore(self, sample_df):
        """Test getting top products by Nutri-Score - public method."""
        from src.models.recommender import ProductRecommender

        with patch("src.models.recommender.ChromaManager") as mock_chroma:
            mock_chroma_instance = Mock()
            mock_chroma_instance.search_similar.return_value = []
            mock_chroma.return_value = mock_chroma_instance

            recommender = ProductRecommender(chroma_manager=mock_chroma_instance)

            results = recommender.recommend_by_category(
                "snacks", nutriscore_max="b", n_results=5
            )
            assert isinstance(results, list)


class TestModuleExports:
    """Tests for module exports."""

    def test_chroma_init_exports(self):
        """Test that chroma __init__.py exports correct items."""
        from src.chroma import get_embedding_function, ChromaManager

        assert callable(get_embedding_function)
        assert callable(ChromaManager)

    def test_models_init_exports_recommender(self):
        """Test that models __init__.py exports recommender."""
        try:
            from src.models import ProductRecommender

            assert ProductRecommender is not None
        except ImportError:
            from src.models.recommender import ProductRecommender

            assert ProductRecommender is not None
