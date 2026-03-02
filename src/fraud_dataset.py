"""
Fraud Dataset Generator: Create synthetic fraud datasets with realistic properties.

Generates balanced and imbalanced datasets for testing fraud detection systems.
Features include:
- Transaction amounts
- Time-based features (hour, day of week)
- Merchant risk scores
- Behavioral patterns
- Label noise
"""

import numpy as np
from typing import Tuple, Optional


class FraudDatasetGenerator:
    """Generate synthetic fraud datasets for AutoML benchmarking."""

    def __init__(self, random_state: int = 42):
        """
        Initialize generator.

        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)

    def generate(self, n_samples: int = 10000, fraud_rate: float = 0.005,
                n_features: int = 20, noise_level: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic fraud dataset.

        Args:
            n_samples: Number of samples to generate
            fraud_rate: Fraction of samples that are fraud (e.g., 0.005 = 0.5%)
            n_features: Number of features to generate
            noise_level: Label noise level (fraction of labels flipped)

        Returns:
            Tuple of (X, y) where X is feature matrix and y is binary labels
        """
        if fraud_rate <= 0 or fraud_rate >= 1:
            raise ValueError(f"fraud_rate must be in (0, 1), got {fraud_rate}")
        if n_features < 5:
            raise ValueError(f"n_features must be >= 5, got {n_features}")
        
        n_fraud = int(n_samples * fraud_rate)
        n_legitimate = n_samples - n_fraud
        
        # Generate legitimate transactions
        X_legit = self._generate_legitimate(n_legitimate, n_features)
        y_legit = np.zeros(n_legitimate, dtype=int)
        
        # Generate fraudulent transactions
        X_fraud = self._generate_fraud(n_fraud, n_features)
        y_fraud = np.ones(n_fraud, dtype=int)
        
        # Combine
        X = np.vstack([X_legit, X_fraud])
        y = np.concatenate([y_legit, y_fraud])
        
        # Shuffle
        idx = self.rng.permutation(n_samples)
        X = X[idx]
        y = y[idx]
        
        # Add label noise
        if noise_level > 0:
            n_noise = int(n_samples * noise_level)
            noise_idx = self.rng.choice(n_samples, n_noise, replace=False)
            y[noise_idx] = 1 - y[noise_idx]
        
        return X, y

    def _generate_legitimate(self, n_samples: int, n_features: int) -> np.ndarray:
        """
        Generate legitimate transaction features.

        Features:
        - Transaction amount (typically small, log-normal)
        - Merchant risk score (typically low)
        - Time-based features (hour, day of week)
        - Customer history (repeating patterns)
        - Location consistency
        """
        X = np.zeros((n_samples, n_features))
        
        # Transaction amount (log-normal: most small, some large)
        X[:, 0] = np.exp(self.rng.normal(3.0, 1.0, n_samples))
        
        # Merchant risk score (low for legitimate)
        X[:, 1] = self.rng.uniform(0.0, 0.3, n_samples)
        
        # Transaction hour (24-hour cycle)
        X[:, 2] = self.rng.uniform(0, 24, n_samples)
        
        # Day of week (0-6)
        X[:, 3] = self.rng.uniform(0, 7, n_samples)
        
        # Days since last transaction (regular patterns)
        X[:, 4] = np.abs(self.rng.normal(7, 5, n_samples))
        
        # Number of transactions this month (recurring customers)
        X[:, 5] = np.abs(self.rng.normal(5, 2, n_samples))
        
        # Geographic consistency (0 = same state, 1 = cross-country)
        X[:, 6] = self.rng.uniform(0.0, 0.2, n_samples)
        
        # Device consistency (0 = same device, 1 = new device)
        X[:, 7] = self.rng.uniform(0.0, 0.15, n_samples)
        
        # Velocity: transactions in last hour
        X[:, 8] = np.abs(self.rng.normal(0.5, 0.5, n_samples))
        
        # Velocity: transactions in last day
        X[:, 9] = np.abs(self.rng.normal(3, 2, n_samples))
        
        # Customer tenure (months)
        X[:, 10] = np.abs(self.rng.normal(24, 12, n_samples))
        
        # Amount vs. customer average (0 = close to average)
        X[:, 11] = np.abs(self.rng.normal(0.0, 0.2, n_samples))
        
        # Fill remaining features with random patterns
        X[:, 12:] = self.rng.normal(0, 0.3, (n_samples, n_features - 12))
        
        return X

    def _generate_fraud(self, n_samples: int, n_features: int) -> np.ndarray:
        """
        Generate fraudulent transaction features.

        Features differ from legitimate:
        - Large amounts
        - High-risk merchants
        - Unusual times
        - Rapid velocity
        - Cross-country/new device
        """
        X = np.zeros((n_samples, n_features))
        
        # Transaction amount (fraudsters try large amounts)
        X[:, 0] = np.exp(self.rng.normal(4.5, 1.2, n_samples))
        
        # Merchant risk score (high-risk merchants)
        X[:, 1] = self.rng.uniform(0.5, 1.0, n_samples)
        
        # Transaction hour (unusual times)
        X[:, 2] = self.rng.uniform(0, 24, n_samples)
        
        # Day of week (random, no pattern)
        X[:, 3] = self.rng.uniform(0, 7, n_samples)
        
        # Days since last transaction (irregular)
        X[:, 4] = np.abs(self.rng.normal(3, 3, n_samples))
        
        # Number of transactions this month (unusual patterns)
        X[:, 5] = np.abs(self.rng.normal(10, 5, n_samples))
        
        # Geographic consistency (distant locations)
        X[:, 6] = self.rng.uniform(0.5, 1.0, n_samples)
        
        # Device consistency (new devices)
        X[:, 7] = self.rng.uniform(0.7, 1.0, n_samples)
        
        # Velocity: transactions in last hour (rapid)
        X[:, 8] = np.abs(self.rng.normal(3, 2, n_samples))
        
        # Velocity: transactions in last day (high)
        X[:, 9] = np.abs(self.rng.normal(10, 5, n_samples))
        
        # Customer tenure (short history)
        X[:, 10] = np.abs(self.rng.normal(4, 3, n_samples))
        
        # Amount vs. customer average (very different)
        X[:, 11] = np.abs(self.rng.normal(0.8, 0.3, n_samples))
        
        # Fill remaining features with random patterns
        X[:, 12:] = self.rng.normal(0, 0.5, (n_samples, n_features - 12))
        
        return X

    @staticmethod
    def get_feature_names(n_features: int) -> list:
        """
        Get interpretable feature names.

        Args:
            n_features: Number of features

        Returns:
            List of feature names
        """
        base_names = [
            "transaction_amount",
            "merchant_risk_score",
            "hour_of_day",
            "day_of_week",
            "days_since_last_txn",
            "txns_this_month",
            "geographic_consistency",
            "device_consistency",
            "velocity_1h",
            "velocity_1d",
            "customer_tenure_months",
            "amount_vs_average",
        ]
        
        feature_names = base_names[:min(len(base_names), n_features)]
        
        # Add generic names for remaining features
        for i in range(len(base_names), n_features):
            feature_names.append(f"feature_{i}")
        
        return feature_names
