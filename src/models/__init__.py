from src.models.nutriscore_model import (
    NutriScoreModel,
    train_nutriscore_models,
    get_best_model,
)
from src.models.calorie_model import (
    CalorieModel,
    train_calorie_models,
    get_best_model as get_best_calorie_model,
)
from src.models.nova_model import (
    NovaModel,
    train_nova_models,
    get_best_model as get_best_nova_model,
)
from src.models.ecoscore_model import (
    EcoScoreModel,
    train_ecoscore_models,
    get_best_model as get_best_ecoscore_model,
)
from src.models.recommender import (
    ProductRecommender,
    create_recommender,
    HEALTHIER_CRITERIA,
)
from src.models.recommender import (
    is_better_nutriscore,
    is_better_nova,
    is_lower_calorie,
)
