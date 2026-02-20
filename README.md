# Food Nutrition ML Project

A machine learning project for analyzing food products from Open Food Facts, including Nutri-Score prediction, calorie estimation, ultra-processed food detection (NOVA), Eco-Score prediction, and a product recommender system for finding healthier alternatives.

## Overview

This project analyzes food nutrition data to predict various health and environmental scores, and provides a semantic search system for finding better product alternatives. Models are created as classes inside `src/models/`.

## Features


| Model | Task | Type | Target | Metrics |
|-------|------|------|--------|---------|
| Nutri-Score | Predict nutritional quality grade (A-E) | Multi-class Classification | nutriscore_grade | F1-macro, Accuracy |
| Calorie | Estimate calorie content | Regression | energy-kcal_100g | R², RMSE, MAE |
| NOVA | Detect ultra-processed foods | Binary Classification | nova_group == 4 | F1, Accuracy |
| Eco-Score | Predict environmental grade ({A+}-{F}) | Multi-class Classification | ecoscore_grade | F1-macro, Accuracy |


| Model | Task | Type | Status|
|-----|-----|-----|-----|
| Recommender | Find healthier alternatives | Vector Search | Work in Progress |


## Models

Models are saved to `notebooks/models/` directory:

| Model | File | Best Metric |
|-------|------|-------------|
| Nutri-Score | `models/nutriscore_*.joblib` | F1-macro |
| Calorie | `models/calorie_*.joblib` | R² |
| NOVA | `models/nova_*.joblib` | F1 |
| Eco-Score | `models/ecoscore_*.joblib` | F1-macro |


## Review

You can review models and results inside notebooks:

```bash
notebooks/
         01_eda.ipynb
         02_nutriscore_model.ipynb
         03_calorie_regression.ipynb
         04_nova_classification.ipynb
         05_ecoscore_model.ipynb
         06_recommender_system.ipynb
```

First one is data analysis.

## Configuration

All configuration is in `src/config.py`:

```python
RANDOM_SEED = 52          # Random seed for reproducibility
TEST_SIZE = 0.20          # Train/test split ratio
CV_FOLDS = 5              # Cross-validation folds
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
```

## Dependencies

- **Data**: pandas, numpy
- **ML**: scikit-learn, xgboost, lightgbm
- **Visualization**: matplotlib, seaborn
- **Recommender**: langchain, chromadb, ollama
- **Testing**: pytest
- **Notebooks**: jupyter, jupytext

## Dataset

Source: [Open Food Facts (Kaggle)](https://www.kaggle.com/datasets/kanchana1990/global-food-nutrition-database10k-products)

- ~9,800 products
- 20 columns including macronutrients, Nutri-Score, Eco-Score, NOVA groups
- Multi-language (60.7% non-English)
