"""
Unit tests for data_analyzer module.
"""

import pytest
import numpy as np
from src.data_analyzer import DataAnalyzer, DataProfile


class TestDataAnalyzer:
    """Tests for DataAnalyzer class."""

    def test_analyze_basic(self):
        """Test basic dataset analysis."""
        X = np.random.randn(100, 5)
        y = np.array([0] * 95 + [1] * 5)
        
        profile = DataAnalyzer.analyze(X, y)
        
        assert profile.n_samples == 100
        assert profile.n_features == 5
        assert profile.imbalance_ratio == 0.05  # 5/100
        assert profile.class_distribution == {0: 95, 1: 5}

    def test_analyze_with_feature_names(self):
        """Test analysis with custom feature names."""
        X = np.random.randn(50, 3)
        y = np.array([0] * 40 + [1] * 10)
        feature_names = ["feat_a", "feat_b", "feat_c"]
        
        profile = DataAnalyzer.analyze(X, y, feature_names)
        
        assert "feat_a" in profile.feature_scales
        assert "feat_b" in profile.feature_scales
        assert "feat_c" in profile.feature_scales

    def test_analyze_invalid_shape(self):
        """Test error handling for invalid X shape."""
        X = np.random.randn(100)  # 1D instead of 2D
        y = np.random.randint(0, 2, 100)
        
        with pytest.raises(ValueError):
            DataAnalyzer.analyze(X, y)

    def test_analyze_mismatched_sizes(self):
        """Test error handling for mismatched X and y."""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 50)
        
        with pytest.raises(ValueError):
            DataAnalyzer.analyze(X, y)

    def test_analyze_mismatched_feature_names(self):
        """Test error handling for wrong number of feature names."""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        feature_names = ["a", "b", "c"]  # Only 3, but X has 5 features
        
        with pytest.raises(ValueError):
            DataAnalyzer.analyze(X, y, feature_names)

    def test_feature_scales(self):
        """Test feature scale computation."""
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y = np.array([0, 0, 1])
        
        profile = DataAnalyzer.analyze(X, y, ["f1", "f2"])
        
        assert profile.feature_scales["f1"] == (1.0, 5.0)
        assert profile.feature_scales["f2"] == (2.0, 6.0)

    def test_missing_values(self):
        """Test missing value tracking (currently expects none)."""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        profile = DataAnalyzer.analyze(X, y)
        
        # Should report 0 missing values (no NaN handling yet)
        for count in profile.missing_values.values():
            assert count == 0

    def test_feature_correlations(self):
        """Test feature correlation computation."""
        # Create correlated features
        X = np.column_stack([
            np.array([1, 2, 3, 4, 5], dtype=float),
            np.array([2, 4, 6, 8, 10], dtype=float),  # Highly correlated
            np.random.randn(5)  # Random
        ])
        y = np.array([0, 0, 1, 1, 1])
        
        profile = DataAnalyzer.analyze(X, y)
        
        # Should have correlations in [0, 1]
        for corr in profile.feature_correlations.values():
            assert 0 <= corr <= 1

    def test_summarize_profile(self):
        """Test profile summary generation."""
        X = np.random.randn(100, 5)
        y = np.array([0] * 95 + [1] * 5)
        
        profile = DataAnalyzer.analyze(X, y)
        summary = DataAnalyzer.summarize_profile(profile)
        
        assert "DATA PROFILE" in summary
        assert "100" in summary
        assert "0.0500" in summary

    def test_classify_dataset_small_imbalanced(self):
        """Test dataset classification: small + imbalanced."""
        X = np.random.randn(10000, 10)
        y = np.array([0] * 9950 + [1] * 50)  # 0.5% fraud
        
        profile = DataAnalyzer.analyze(X, y)
        category = DataAnalyzer.classify_dataset(profile)
        
        assert category == "small_imbalanced"

    def test_classify_dataset_small_balanced(self):
        """Test dataset classification: small + balanced."""
        X = np.random.randn(10000, 10)
        y = np.array([0] * 5000 + [1] * 5000)  # 50% fraud
        
        profile = DataAnalyzer.analyze(X, y)
        category = DataAnalyzer.classify_dataset(profile)
        
        assert category == "small_balanced"

    def test_classify_dataset_large_imbalanced(self):
        """Test dataset classification: large + imbalanced."""
        X = np.random.randn(1000000, 10)
        y = np.array([0] * 999500 + [1] * 500)  # 0.05% fraud
        
        profile = DataAnalyzer.analyze(X, y)
        category = DataAnalyzer.classify_dataset(profile)
        
        assert category == "large_imbalanced"

    def test_classify_dataset_large_balanced(self):
        """Test dataset classification: large + balanced."""
        X = np.random.randn(1000000, 10)
        y = np.array([0] * 500000 + [1] * 500000)  # 50% fraud
        
        profile = DataAnalyzer.analyze(X, y)
        category = DataAnalyzer.classify_dataset(profile)
        
        assert category == "large_balanced"
