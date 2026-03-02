"""
Data Analyzer: Profile and characterize datasets for AutoML decision-making.

Computes dataset statistics (size, imbalance, feature types, distributions)
to inform model selection and hyperparameter optimization strategy.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


@dataclass
class DataProfile:
    """Statistical profile of a dataset."""
    n_samples: int
    n_features: int
    imbalance_ratio: float  # fraction of minority class
    class_distribution: Dict[int, int]  # {class: count}
    feature_types: Dict[str, int]  # {type: count}
    feature_scales: Dict[str, Tuple[float, float]]  # {feature: (min, max)}
    missing_values: Dict[str, int]  # {feature: count}
    feature_correlations: Dict[str, float]  # max absolute correlation with target


class DataAnalyzer:
    """Analyze datasets to extract profiles for AutoML recommendations."""

    @staticmethod
    def analyze(X: np.ndarray, y: np.ndarray, feature_names: List[str] = None) -> DataProfile:
        """
        Analyze dataset and return comprehensive profile.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target vector (n_samples,)
            feature_names: Optional feature names (default: feature_0, feature_1, ...)

        Returns:
            DataProfile containing dataset statistics
        """
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X and y must have same n_samples: {X.shape[0]} vs {y.shape[0]}")

        n_samples, n_features = X.shape
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]
        if len(feature_names) != n_features:
            raise ValueError(f"feature_names length {len(feature_names)} != n_features {n_features}")

        # Class distribution
        unique, counts = np.unique(y, return_counts=True)
        class_dist = {int(k): int(v) for k, v in zip(unique, counts)}
        minority_class = min(class_dist, key=class_dist.get)
        minority_count = class_dist[minority_class]
        imbalance_ratio = minority_count / n_samples

        # Feature types (assume numeric for now, can extend for categorical)
        feature_types = {"numeric": n_features}  # Placeholder for simplicity

        # Feature scales
        feature_scales = {}
        for i, fname in enumerate(feature_names):
            feature_scales[fname] = (float(np.min(X[:, i])), float(np.max(X[:, i])))

        # Missing values (assuming no NaN in input)
        missing_values = {fname: 0 for fname in feature_names}

        # Feature correlations with target
        feature_correlations = {}
        for i, fname in enumerate(feature_names):
            corr = np.abs(np.corrcoef(X[:, i], y)[0, 1])
            if not np.isnan(corr):
                feature_correlations[fname] = float(corr)
            else:
                feature_correlations[fname] = 0.0

        return DataProfile(
            n_samples=n_samples,
            n_features=n_features,
            imbalance_ratio=imbalance_ratio,
            class_distribution=class_dist,
            feature_types=feature_types,
            feature_scales=feature_scales,
            missing_values=missing_values,
            feature_correlations=feature_correlations,
        )

    @staticmethod
    def summarize_profile(profile: DataProfile) -> str:
        """
        Return human-readable summary of dataset profile.

        Args:
            profile: DataProfile object

        Returns:
            Formatted string summary
        """
        lines = [
            "=== DATA PROFILE ===",
            f"Samples: {profile.n_samples}",
            f"Features: {profile.n_features}",
            f"Imbalance Ratio: {profile.imbalance_ratio:.4f}",
            f"Class Distribution: {profile.class_distribution}",
            f"Feature Types: {profile.feature_types}",
        ]
        
        # Top correlations
        top_corr = sorted(profile.feature_correlations.items(), key=lambda x: x[1], reverse=True)[:5]
        lines.append(f"Top 5 Feature Correlations: {top_corr}")
        
        return "\n".join(lines)

    @staticmethod
    def classify_dataset(profile: DataProfile) -> str:
        """
        Classify dataset into complexity category.

        Args:
            profile: DataProfile object

        Returns:
            Category: "small_balanced", "small_imbalanced", "large_balanced", "large_imbalanced"
        """
        small = profile.n_samples < 100000
        imbalanced = profile.imbalance_ratio < 0.1  # Less than 10% minority class

        if small and imbalanced:
            return "small_imbalanced"
        elif small:
            return "small_balanced"
        elif imbalanced:
            return "large_imbalanced"
        else:
            return "large_balanced"
