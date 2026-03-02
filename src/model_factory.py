"""
Model Factory: Construct ML models with flexible hyperparameter configuration.

Provides constructors for common fraud detection models:
- LogisticRegression
- RandomForest
- XGBoost
- LightGBM
"""

from typing import Any, Dict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb


class ModelFactory:
    """Factory for creating preconfigured ML models."""

    MODEL_CONSTRUCTORS = {
        "LogisticRegression": "create_logistic_regression",
        "RandomForest": "create_random_forest",
        "XGBoost": "create_xgboost",
        "LightGBM": "create_lightgbm",
    }

    @classmethod
    def create(cls, model_name: str, hyperparams: Dict[str, Any] = None) -> Any:
        """
        Create a model instance by name and hyperparameters.

        Args:
            model_name: Name of the model ("LogisticRegression", "RandomForest", etc.)
            hyperparams: Dictionary of hyperparameters for the model

        Returns:
            Configured model instance

        Raises:
            ValueError: If model_name is not recognized
        """
        if model_name not in cls.MODEL_CONSTRUCTORS:
            raise ValueError(f"Unknown model: {model_name}. Options: {list(cls.MODEL_CONSTRUCTORS.keys())}")

        constructor_name = cls.MODEL_CONSTRUCTORS[model_name]
        constructor = getattr(cls, constructor_name)
        
        if hyperparams is None:
            hyperparams = {}
        
        return constructor(**hyperparams)

    @staticmethod
    def create_logistic_regression(C: float = 1.0, penalty: str = "l2",
                                  solver: str = "lbfgs", max_iter: int = 1000,
                                  **kwargs) -> LogisticRegression:
        """
        Create LogisticRegression with given hyperparameters.

        Args:
            C: Inverse regularization strength
            penalty: Regularization type ('l2', 'l1')
            solver: Optimization algorithm ('lbfgs', 'liblinear', 'saga')
            max_iter: Maximum iterations
            **kwargs: Additional sklearn parameters (ignored)

        Returns:
            Configured LogisticRegression instance
        """
        return LogisticRegression(
            C=C,
            penalty=penalty,
            solver=solver,
            max_iter=max_iter,
            random_state=42,
            verbose=0,
            n_jobs=-1,
        )

    @staticmethod
    def create_random_forest(n_estimators: int = 100, max_depth: int = None,
                            min_samples_split: int = 2, class_weight: str = None,
                            **kwargs) -> RandomForestClassifier:
        """
        Create RandomForest with given hyperparameters.

        Args:
            n_estimators: Number of trees
            max_depth: Maximum tree depth
            min_samples_split: Minimum samples to split node
            class_weight: "balanced" to weight by class frequency
            **kwargs: Additional sklearn parameters (ignored)

        Returns:
            Configured RandomForestClassifier instance
        """
        return RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            class_weight=class_weight,
            random_state=42,
            n_jobs=-1,
            verbose=0,
        )

    @staticmethod
    def create_xgboost(n_estimators: int = 100, max_depth: int = 5,
                      learning_rate: float = 0.1, scale_pos_weight: float = 1.0,
                      **kwargs) -> xgb.XGBClassifier:
        """
        Create XGBoost with given hyperparameters.

        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Shrinkage factor (eta)
            scale_pos_weight: Weight for positive class (for imbalance)
            **kwargs: Additional xgboost parameters (ignored)

        Returns:
            Configured XGBClassifier instance
        """
        return xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
            eval_metric="logloss",
        )

    @staticmethod
    def create_lightgbm(n_estimators: int = 100, max_depth: int = 5,
                       learning_rate: float = 0.1, is_unbalance: bool = False,
                       **kwargs) -> lgb.LGBMClassifier:
        """
        Create LightGBM with given hyperparameters.

        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Shrinkage factor
            is_unbalance: Whether to enable imbalance handling
            **kwargs: Additional lightgbm parameters (ignored)

        Returns:
            Configured LGBMClassifier instance
        """
        return lgb.LGBMClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            is_unbalance=is_unbalance,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

    @staticmethod
    def get_model_info(model_name: str) -> Dict[str, str]:
        """
        Get information about a model.

        Args:
            model_name: Name of the model

        Returns:
            Dictionary with model info (description, best_for, etc.)
        """
        info = {
            "LogisticRegression": {
                "description": "Linear classifier with regularization",
                "best_for": "Interpretability, fast training, baseline comparison",
                "complexity": "Low",
                "training_time": "Fast",
            },
            "RandomForest": {
                "description": "Ensemble of decision trees",
                "best_for": "Non-linear patterns, handles imbalance via class weights",
                "complexity": "Medium",
                "training_time": "Medium",
            },
            "XGBoost": {
                "description": "Gradient boosting with regularization",
                "best_for": "State-of-the-art performance, handles imbalance via scale_pos_weight",
                "complexity": "High",
                "training_time": "Slow (but scalable)",
            },
            "LightGBM": {
                "description": "Fast gradient boosting with leaf-wise growth",
                "best_for": "Large datasets, production deployment, imbalance handling",
                "complexity": "High",
                "training_time": "Very fast",
            },
        }
        
        return info.get(model_name, {})
