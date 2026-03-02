"""
Unit tests for model_factory module.
"""

import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb

from src.model_factory import ModelFactory


class TestModelFactory:
    """Tests for ModelFactory class."""

    def test_create_logistic_regression_default(self):
        """Test creating LogisticRegression with defaults."""
        model = ModelFactory.create("LogisticRegression")
        
        assert isinstance(model, LogisticRegression)
        assert model.C == 1.0
        assert model.penalty == "l2"

    def test_create_logistic_regression_custom(self):
        """Test creating LogisticRegression with custom params."""
        model = ModelFactory.create("LogisticRegression", {
            "C": 0.1,
            "penalty": "l2",
        })
        
        assert isinstance(model, LogisticRegression)
        assert model.C == 0.1

    def test_create_random_forest_default(self):
        """Test creating RandomForest with defaults."""
        model = ModelFactory.create("RandomForest")
        
        assert isinstance(model, RandomForestClassifier)
        assert model.n_estimators == 100

    def test_create_random_forest_custom(self):
        """Test creating RandomForest with custom params."""
        model = ModelFactory.create("RandomForest", {
            "n_estimators": 50,
            "max_depth": 10,
            "class_weight": "balanced",
        })
        
        assert isinstance(model, RandomForestClassifier)
        assert model.n_estimators == 50
        assert model.max_depth == 10
        assert model.class_weight == "balanced"

    def test_create_xgboost_default(self):
        """Test creating XGBoost with defaults."""
        model = ModelFactory.create("XGBoost")
        
        assert isinstance(model, xgb.XGBClassifier)
        assert model.n_estimators == 100
        assert model.max_depth == 5

    def test_create_xgboost_custom(self):
        """Test creating XGBoost with custom params."""
        model = ModelFactory.create("XGBoost", {
            "n_estimators": 200,
            "max_depth": 7,
            "learning_rate": 0.05,
            "scale_pos_weight": 100,
        })
        
        assert isinstance(model, xgb.XGBClassifier)
        assert model.n_estimators == 200
        assert model.max_depth == 7

    def test_create_lightgbm_default(self):
        """Test creating LightGBM with defaults."""
        model = ModelFactory.create("LightGBM")
        
        assert isinstance(model, lgb.LGBMClassifier)
        assert model.n_estimators == 100

    def test_create_lightgbm_custom(self):
        """Test creating LightGBM with custom params."""
        model = ModelFactory.create("LightGBM", {
            "n_estimators": 150,
            "max_depth": 8,
            "is_unbalance": True,
        })
        
        assert isinstance(model, lgb.LGBMClassifier)
        assert model.n_estimators == 150
        assert model.is_unbalance is True

    def test_create_unknown_model(self):
        """Test error handling for unknown model."""
        with pytest.raises(ValueError):
            ModelFactory.create("UnknownModel")

    def test_create_with_none_hyperparams(self):
        """Test creating model with None hyperparams."""
        model = ModelFactory.create("RandomForest", None)
        
        assert isinstance(model, RandomForestClassifier)

    def test_model_info_logistic_regression(self):
        """Test getting model info."""
        info = ModelFactory.get_model_info("LogisticRegression")
        
        assert "description" in info
        assert "best_for" in info
        assert "complexity" in info

    def test_model_info_all_models(self):
        """Test getting model info for all supported models."""
        for model_name in ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM"]:
            info = ModelFactory.get_model_info(model_name)
            assert len(info) > 0
            assert "description" in info

    def test_model_info_unknown(self):
        """Test getting model info for unknown model."""
        info = ModelFactory.get_model_info("UnknownModel")
        
        assert info == {}
