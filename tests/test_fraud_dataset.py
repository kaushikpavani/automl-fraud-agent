"""
Unit tests for fraud_dataset module.
"""

import pytest
import numpy as np
from src.fraud_dataset import FraudDatasetGenerator


class TestFraudDatasetGenerator:
    """Tests for FraudDatasetGenerator class."""

    def test_generator_initialization(self):
        """Test generator initialization."""
        gen = FraudDatasetGenerator(random_state=42)
        
        assert gen.random_state == 42
        assert gen.rng is not None

    def test_generate_basic(self):
        """Test basic dataset generation."""
        gen = FraudDatasetGenerator()
        X, y = gen.generate(n_samples=1000, fraud_rate=0.01, n_features=10)
        
        assert X.shape == (1000, 10)
        assert y.shape == (1000,)
        assert np.sum(y) == 10  # Should have ~10 fraud samples (1% of 1000)

    def test_generate_fraud_rate(self):
        """Test that fraud_rate is respected."""
        gen = FraudDatasetGenerator()
        X, y = gen.generate(n_samples=10000, fraud_rate=0.005, n_features=10)
        
        actual_rate = np.sum(y) / len(y)
        # Allow ±1 sample deviation
        expected_fraud = int(10000 * 0.005)
        assert abs(np.sum(y) - expected_fraud) <= 1

    def test_generate_features(self):
        """Test that feature counts are correct."""
        gen = FraudDatasetGenerator()
        
        for n_features in [5, 10, 20, 50]:
            X, y = gen.generate(n_samples=100, fraud_rate=0.01, n_features=n_features)
            assert X.shape[1] == n_features

    def test_generate_with_noise(self):
        """Test dataset generation with label noise."""
        gen = FraudDatasetGenerator()
        X_clean, y_clean = gen.generate(n_samples=1000, fraud_rate=0.01, 
                                       n_features=10, noise_level=0.0)
        X_noisy, y_noisy = gen.generate(n_samples=1000, fraud_rate=0.01, 
                                        n_features=10, noise_level=0.1)
        
        # Noisy version should have some flipped labels
        diffs = np.sum(y_clean != y_noisy)
        assert diffs > 0  # Should have some different labels

    def test_generate_invalid_fraud_rate_too_low(self):
        """Test error handling for invalid fraud_rate."""
        gen = FraudDatasetGenerator()
        
        with pytest.raises(ValueError):
            gen.generate(n_samples=100, fraud_rate=0.0, n_features=10)

    def test_generate_invalid_fraud_rate_too_high(self):
        """Test error handling for fraud_rate >= 1."""
        gen = FraudDatasetGenerator()
        
        with pytest.raises(ValueError):
            gen.generate(n_samples=100, fraud_rate=1.0, n_features=10)

    def test_generate_invalid_n_features(self):
        """Test error handling for too few features."""
        gen = FraudDatasetGenerator()
        
        with pytest.raises(ValueError):
            gen.generate(n_samples=100, fraud_rate=0.01, n_features=2)

    def test_generate_deterministic(self):
        """Test that same seed produces same dataset."""
        gen1 = FraudDatasetGenerator(random_state=42)
        X1, y1 = gen1.generate(n_samples=100, fraud_rate=0.01, n_features=10)
        
        gen2 = FraudDatasetGenerator(random_state=42)
        X2, y2 = gen2.generate(n_samples=100, fraud_rate=0.01, n_features=10)
        
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_generate_different_seeds(self):
        """Test that different seeds produce different datasets."""
        gen1 = FraudDatasetGenerator(random_state=42)
        X1, y1 = gen1.generate(n_samples=100, fraud_rate=0.01, n_features=10)
        
        gen2 = FraudDatasetGenerator(random_state=43)
        X2, y2 = gen2.generate(n_samples=100, fraud_rate=0.01, n_features=10)
        
        # Should be different (with very high probability)
        assert not np.array_equal(X1, X2)

    def test_feature_names_count(self):
        """Test feature name generation."""
        names = FraudDatasetGenerator.get_feature_names(15)
        
        assert len(names) == 15
        # Should have some semantic names and some generic names
        assert "transaction_amount" in names
        assert "feature_" in names[-1]

    def test_feature_names_basic(self):
        """Test feature names for basic count."""
        names = FraudDatasetGenerator.get_feature_names(5)
        
        assert len(names) == 5
        assert names[0] == "transaction_amount"

    def test_feature_names_max(self):
        """Test feature names with many features."""
        names = FraudDatasetGenerator.get_feature_names(50)
        
        assert len(names) == 50
        # Should have both semantic and generic names
        assert "transaction_amount" in names
        assert any("feature_" in name for name in names)

    def test_fraud_vs_legitimate_characteristics(self):
        """Test that fraud and legitimate samples have different characteristics."""
        gen = FraudDatasetGenerator()
        X, y = gen.generate(n_samples=10000, fraud_rate=0.01, n_features=12)
        
        X_legit = X[y == 0]
        X_fraud = X[y == 1]
        
        # Fraudulent transactions should have higher average amounts (feature 0)
        assert np.mean(X_fraud[:, 0]) > np.mean(X_legit[:, 0])
        
        # Fraudulent transactions should have higher merchant risk (feature 1)
        assert np.mean(X_fraud[:, 1]) > np.mean(X_legit[:, 1])

    def test_generate_samples_count(self):
        """Test that generated datasets have correct sample count."""
        gen = FraudDatasetGenerator()
        
        for n_samples in [100, 1000, 10000]:
            X, y = gen.generate(n_samples=n_samples, fraud_rate=0.01, n_features=10)
            assert X.shape[0] == n_samples
            assert y.shape[0] == n_samples

    def test_labels_are_binary(self):
        """Test that labels are binary (0 or 1)."""
        gen = FraudDatasetGenerator()
        X, y = gen.generate(n_samples=1000, fraud_rate=0.01, n_features=10)
        
        unique_labels = np.unique(y)
        assert set(unique_labels) == {0, 1}

    def test_features_are_numeric(self):
        """Test that features are numeric."""
        gen = FraudDatasetGenerator()
        X, y = gen.generate(n_samples=100, fraud_rate=0.01, n_features=10)
        
        assert X.dtype in [np.float64, np.float32]
