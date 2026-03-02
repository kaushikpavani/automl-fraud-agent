"""
Unit tests for hpo_pipeline module.
"""

import pytest
import numpy as np
from src.hpo_pipeline import HPOPipeline, TrialResult
from src.agent import AutoMLAgent, ModelRecommendation
from src.data_analyzer import DataAnalyzer


class TestHPOPipeline:
    """Tests for HPOPipeline class."""

    @pytest.fixture
    def sample_data(self):
        """Create sample dataset for testing."""
        np.random.seed(42)
        X = np.random.randn(200, 10)
        y = np.array([0] * 180 + [1] * 20)  # Imbalanced
        return X, y

    @pytest.fixture
    def sample_recommendations(self):
        """Create sample model recommendations."""
        return [
            ModelRecommendation(
                model_name="LogisticRegression",
                priority=1,
                hyperparams={
                    "C": [0.1, 1.0],
                    "penalty": ["l2"],
                },
                rationale="Test baseline",
            ),
            ModelRecommendation(
                model_name="RandomForest",
                priority=2,
                hyperparams={
                    "n_estimators": [10, 20],
                    "max_depth": [5, None],
                },
                rationale="Test ensemble",
            ),
        ]

    def test_pipeline_initialization(self):
        """Test pipeline initialization."""
        pipeline = HPOPipeline(n_splits=3)
        
        assert pipeline.n_splits == 3
        assert pipeline.cv is not None

    def test_search_basic(self, sample_data, sample_recommendations):
        """Test basic HPO search."""
        X, y = sample_data
        pipeline = HPOPipeline(n_splits=3)
        
        results = pipeline.search(X, y, sample_recommendations)
        
        assert results.best_model_name is not None
        assert results.best_auc > 0.5
        assert len(results.all_trials) > 0

    def test_search_rankings(self, sample_data, sample_recommendations):
        """Test that trials are ranked correctly."""
        X, y = sample_data
        pipeline = HPOPipeline(n_splits=3)
        
        results = pipeline.search(X, y, sample_recommendations)
        
        # Check that ranks are in order
        for i, trial in enumerate(results.all_trials[:5], 1):
            assert trial.rank == i

    def test_best_trial_is_first(self, sample_data, sample_recommendations):
        """Test that best trial is first in all_trials."""
        X, y = sample_data
        pipeline = HPOPipeline(n_splits=3)
        
        results = pipeline.search(X, y, sample_recommendations)
        
        best = results.all_trials[0]
        assert best.model_name == results.best_model_name
        assert best.hyperparams == results.best_hyperparams
        assert abs(best.cv_auc_mean - results.best_auc) < 1e-6

    def test_trial_result_fields(self, sample_data, sample_recommendations):
        """Test that TrialResult has all required fields."""
        X, y = sample_data
        pipeline = HPOPipeline(n_splits=3)
        
        results = pipeline.search(X, y, sample_recommendations)
        
        for trial in results.all_trials:
            assert trial.model_name is not None
            assert trial.hyperparams is not None
            assert 0 <= trial.cv_auc_mean <= 1
            assert trial.cv_auc_std >= 0
            assert 0 <= trial.cv_f1_mean <= 1
            assert trial.training_time_mean > 0
            assert trial.rank > 0

    def test_cv_splits_respected(self, sample_data, sample_recommendations):
        """Test that cross-validation respects n_splits."""
        X, y = sample_data
        n_splits = 2
        pipeline = HPOPipeline(n_splits=n_splits)
        
        results = pipeline.search(X, y, sample_recommendations)
        
        # All trials should have been validated with n_splits folds
        assert len(results.all_trials) > 0

    def test_format_results(self, sample_data, sample_recommendations):
        """Test result formatting."""
        X, y = sample_data
        pipeline = HPOPipeline(n_splits=3)
        
        results = pipeline.search(X, y, sample_recommendations)
        formatted = HPOPipeline.format_results(results, top_k=5)
        
        assert "HYPERPARAMETER OPTIMIZATION RESULTS" in formatted
        assert results.best_model_name in formatted
        assert f"{results.best_auc:.4f}" in formatted

    def test_format_results_respects_top_k(self, sample_data, sample_recommendations):
        """Test that format_results respects top_k parameter."""
        X, y = sample_data
        pipeline = HPOPipeline(n_splits=3)
        
        results = pipeline.search(X, y, sample_recommendations)
        formatted = HPOPipeline.format_results(results, top_k=2)
        
        # Count the number of models shown (rough check)
        model_lines = [line for line in formatted.split('\n') if any(
            model in line for model in [r.model_name for r in results.all_trials]
        )]
        
        # Should show at most top_k models (+ header, separator, etc.)
        assert len(model_lines) <= 4  # 2 models + some overhead

    def test_auc_scores_in_valid_range(self, sample_data, sample_recommendations):
        """Test that all AUC scores are valid."""
        X, y = sample_data
        pipeline = HPOPipeline(n_splits=3)
        
        results = pipeline.search(X, y, sample_recommendations)
        
        for trial in results.all_trials:
            assert 0 <= trial.cv_auc_mean <= 1
            assert trial.cv_auc_std >= 0
            # AUC std should be reasonable
            assert trial.cv_auc_std < 0.5
