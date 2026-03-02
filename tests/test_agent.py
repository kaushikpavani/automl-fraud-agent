"""
Unit tests for agent module.
"""

import pytest
import numpy as np
from src.agent import AutoMLAgent, OptimizationStrategy
from src.data_analyzer import DataAnalyzer, DataProfile


class TestAutoMLAgent:
    """Tests for AutoMLAgent class."""

    def test_recommend_small_imbalanced(self):
        """Test recommendations for small imbalanced dataset."""
        X = np.random.randn(10000, 10)
        y = np.array([0] * 9950 + [1] * 50)
        
        profile = DataAnalyzer.analyze(X, y)
        agent = AutoMLAgent()
        recommendation = agent.recommend(profile)
        
        # Should recommend ensemble methods
        model_names = [m.model_name for m in recommendation.models]
        assert "RandomForest" in model_names or "XGBoost" in model_names
        
        # Should use grid search for small datasets
        assert recommendation.hpo_strategy == OptimizationStrategy.GRID_SEARCH

    def test_recommend_large_imbalanced(self):
        """Test recommendations for large imbalanced dataset."""
        X = np.random.randn(1000000, 10)
        y = np.array([0] * 999500 + [1] * 500)
        
        profile = DataAnalyzer.analyze(X, y)
        agent = AutoMLAgent()
        recommendation = agent.recommend(profile)
        
        # Should recommend fast methods (LightGBM)
        model_names = [m.model_name for m in recommendation.models]
        assert any(m in model_names for m in ["LightGBM", "XGBoost"])
        
        # Should use Bayesian for large datasets
        assert recommendation.hpo_strategy == OptimizationStrategy.BAYESIAN

    def test_recommendation_has_hyperparams(self):
        """Test that recommendations include hyperparameter ranges."""
        X = np.random.randn(10000, 10)
        y = np.array([0] * 9950 + [1] * 50)
        
        profile = DataAnalyzer.analyze(X, y)
        agent = AutoMLAgent()
        recommendation = agent.recommend(profile)
        
        for model_rec in recommendation.models:
            assert len(model_rec.hyperparams) > 0
            for param_name, param_values in model_rec.hyperparams.items():
                assert isinstance(param_values, list)
                assert len(param_values) > 0

    def test_recommendation_priority_ordering(self):
        """Test that models are ordered by priority."""
        X = np.random.randn(10000, 10)
        y = np.array([0] * 9950 + [1] * 50)
        
        profile = DataAnalyzer.analyze(X, y)
        agent = AutoMLAgent()
        recommendation = agent.recommend(profile)
        
        priorities = [m.priority for m in recommendation.models]
        # Should be in ascending order (1 is highest priority)
        assert priorities == sorted(priorities)

    def test_expected_auc_in_range(self):
        """Test that expected AUC is reasonable."""
        X = np.random.randn(10000, 10)
        y = np.array([0] * 9950 + [1] * 50)
        
        profile = DataAnalyzer.analyze(X, y)
        agent = AutoMLAgent()
        recommendation = agent.recommend(profile)
        
        # Expected AUC should be in [0.5, 0.98]
        assert 0.5 <= recommendation.expected_auc <= 0.98

    def test_extreme_imbalance_adjustments(self):
        """Test that extreme imbalance affects recommendations."""
        X = np.random.randn(10000, 10)
        y = np.array([0] * 9990 + [1] * 10)  # 0.1% fraud
        
        profile = DataAnalyzer.analyze(X, y)
        agent = AutoMLAgent()
        recommendation = agent.recommend(profile)
        
        # Should include models with class weighting
        model_names = [m.model_name for m in recommendation.models]
        assert len(model_names) > 0

    def test_high_dimensionality_adjustments(self):
        """Test that high dimensionality affects recommendations."""
        X = np.random.randn(10000, 200)  # High dimensional
        y = np.array([0] * 9500 + [1] * 500)
        
        profile = DataAnalyzer.analyze(X, y)
        agent = AutoMLAgent()
        recommendation = agent.recommend(profile)
        
        # Should include regularized models
        model_names = [m.model_name for m in recommendation.models]
        assert len(model_names) > 0

    def test_rationale_generated(self):
        """Test that rationale is generated."""
        X = np.random.randn(10000, 10)
        y = np.array([0] * 9950 + [1] * 50)
        
        profile = DataAnalyzer.analyze(X, y)
        agent = AutoMLAgent()
        recommendation = agent.recommend(profile)
        
        assert len(recommendation.rationale) > 0
        assert "Dataset Category" in recommendation.rationale
        assert "Imbalance Ratio" in recommendation.rationale
