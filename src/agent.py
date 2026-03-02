"""
Agentic Reasoner: Rule-based LLM-like agent for AutoML decisions.

Takes dataset profiles and recommends:
- Best model architectures for the data characteristics
- Hyperparameter search ranges
- Optimization strategy (grid vs. Bayesian)
- Expected performance ballpark
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
from enum import Enum

from src.data_analyzer import DataProfile


class OptimizationStrategy(Enum):
    """HPO search strategy."""
    GRID_SEARCH = "grid_search"
    BAYESIAN = "bayesian"


@dataclass
class ModelRecommendation:
    """Recommendation for a single model."""
    model_name: str
    priority: int  # 1=highest, higher number=lower priority
    hyperparams: Dict[str, List]  # param_name: [list of values to search]
    rationale: str


@dataclass
class AutoMLRecommendation:
    """Complete AutoML recommendation from agent."""
    models: List[ModelRecommendation]
    hpo_strategy: OptimizationStrategy
    expected_auc: float  # Ballpark expectation
    rationale: str


class AutoMLAgent:
    """Rule-based agent for AutoML recommendations."""

    def recommend(self, profile: DataProfile) -> AutoMLRecommendation:
        """
        Recommend models and HPO strategy based on dataset profile.

        Args:
            profile: DataProfile from DataAnalyzer

        Returns:
            AutoMLRecommendation with prioritized models and HPO params
        """
        # Classify dataset
        category = self._classify_dataset(profile)
        
        # Get base recommendations by category
        recommendations = self._get_category_recommendations(category)
        
        # Adjust for specific characteristics
        recommendations = self._adjust_for_imbalance(recommendations, profile.imbalance_ratio)
        recommendations = self._adjust_for_dimensionality(recommendations, profile.n_features)
        
        # Determine HPO strategy
        hpo_strategy = self._choose_hpo_strategy(profile.n_samples)
        
        # Estimate expected performance
        expected_auc = self._estimate_performance(profile.imbalance_ratio, category)
        
        # Build rationale
        rationale = self._build_rationale(profile, category, recommendations, hpo_strategy)
        
        return AutoMLRecommendation(
            models=recommendations,
            hpo_strategy=hpo_strategy,
            expected_auc=expected_auc,
            rationale=rationale,
        )

    @staticmethod
    def _classify_dataset(profile: DataProfile) -> str:
        """Classify dataset into category."""
        from src.data_analyzer import DataAnalyzer
        return DataAnalyzer.classify_dataset(profile)

    @staticmethod
    def _get_category_recommendations(category: str) -> List[ModelRecommendation]:
        """Get base model recommendations for dataset category."""
        if category == "small_imbalanced":
            # Small + imbalanced: focus on class-weight balancing
            return [
                ModelRecommendation(
                    model_name="RandomForest",
                    priority=1,
                    hyperparams={
                        "n_estimators": [50, 100, 200],
                        "max_depth": [5, 10, 15, None],
                        "min_samples_split": [2, 5, 10],
                        "class_weight": ["balanced", "balanced_subsample"],
                    },
                    rationale="Tree-based, handles imbalance well via class weights",
                ),
                ModelRecommendation(
                    model_name="XGBoost",
                    priority=2,
                    hyperparams={
                        "n_estimators": [50, 100, 200],
                        "max_depth": [3, 5, 7],
                        "learning_rate": [0.01, 0.05, 0.1],
                        "scale_pos_weight": [10, 100, 200],  # For imbalance
                    },
                    rationale="Gradient boosting with positive class weighting for imbalance",
                ),
                ModelRecommendation(
                    model_name="LightGBM",
                    priority=3,
                    hyperparams={
                        "n_estimators": [50, 100, 200],
                        "max_depth": [3, 5, 7],
                        "learning_rate": [0.01, 0.05, 0.1],
                        "is_unbalance": [True],
                    },
                    rationale="Fast boosting with built-in imbalance handling",
                ),
            ]
        
        elif category == "small_balanced":
            # Small + balanced: standard models
            return [
                ModelRecommendation(
                    model_name="LogisticRegression",
                    priority=1,
                    hyperparams={
                        "C": [0.001, 0.01, 0.1, 1.0, 10.0],
                        "penalty": ["l2"],
                        "solver": ["lbfgs"],
                    },
                    rationale="Simple, interpretable linear baseline",
                ),
                ModelRecommendation(
                    model_name="RandomForest",
                    priority=2,
                    hyperparams={
                        "n_estimators": [50, 100, 200],
                        "max_depth": [5, 10, 15, None],
                        "min_samples_split": [2, 5, 10],
                    },
                    rationale="Non-linear patterns, robust to scaling",
                ),
                ModelRecommendation(
                    model_name="XGBoost",
                    priority=3,
                    hyperparams={
                        "n_estimators": [50, 100, 200],
                        "max_depth": [3, 5, 7],
                        "learning_rate": [0.01, 0.05, 0.1],
                    },
                    rationale="State-of-the-art boosting algorithm",
                ),
            ]
        
        elif category == "large_imbalanced":
            # Large + imbalanced: fast, scalable methods
            return [
                ModelRecommendation(
                    model_name="LightGBM",
                    priority=1,
                    hyperparams={
                        "n_estimators": [100, 200, 500],
                        "max_depth": [5, 7, 10],
                        "learning_rate": [0.01, 0.05, 0.1],
                        "is_unbalance": [True],
                    },
                    rationale="Fast, memory-efficient, production-ready with imbalance handling",
                ),
                ModelRecommendation(
                    model_name="XGBoost",
                    priority=2,
                    hyperparams={
                        "n_estimators": [100, 200, 500],
                        "max_depth": [5, 7, 10],
                        "learning_rate": [0.01, 0.05, 0.1],
                        "scale_pos_weight": [100, 500, 1000],
                    },
                    rationale="Robust gradient boosting for large-scale imbalanced data",
                ),
            ]
        
        else:  # large_balanced
            return [
                ModelRecommendation(
                    model_name="XGBoost",
                    priority=1,
                    hyperparams={
                        "n_estimators": [100, 200, 500],
                        "max_depth": [5, 7, 10],
                        "learning_rate": [0.001, 0.01, 0.05],
                    },
                    rationale="State-of-the-art for large balanced datasets",
                ),
                ModelRecommendation(
                    model_name="LightGBM",
                    priority=2,
                    hyperparams={
                        "n_estimators": [100, 200, 500],
                        "max_depth": [5, 7, 10],
                        "learning_rate": [0.001, 0.01, 0.05],
                    },
                    rationale="Fast alternative with similar performance",
                ),
            ]

    @staticmethod
    def _adjust_for_imbalance(recommendations: List[ModelRecommendation], 
                             imbalance_ratio: float) -> List[ModelRecommendation]:
        """Adjust recommendations for extreme imbalance."""
        if imbalance_ratio < 0.01:  # Very imbalanced (< 1% minority)
            # Prioritize XGBoost/LightGBM with strong class weighting
            # Demote linear models
            for rec in recommendations:
                if rec.model_name == "LogisticRegression":
                    rec.priority += 2  # Lower priority
        
        return recommendations

    @staticmethod
    def _adjust_for_dimensionality(recommendations: List[ModelRecommendation],
                                  n_features: int) -> List[ModelRecommendation]:
        """Adjust recommendations for high dimensionality."""
        if n_features > 100:
            # High dimensions: prefer regularized models
            for rec in recommendations:
                if rec.model_name == "LogisticRegression":
                    rec.priority -= 1  # Higher priority (lower number)
        
        return recommendations

    @staticmethod
    def _choose_hpo_strategy(n_samples: int) -> OptimizationStrategy:
        """Choose HPO strategy based on dataset size."""
        if n_samples < 10000:
            return OptimizationStrategy.GRID_SEARCH  # Small: exhaustive grid
        else:
            return OptimizationStrategy.BAYESIAN  # Large: efficient Bayesian

    @staticmethod
    def _estimate_performance(imbalance_ratio: float, category: str) -> float:
        """Estimate expected AUC based on dataset properties."""
        # Base expectation
        base_auc = 0.85
        
        # Adjust for imbalance
        if imbalance_ratio < 0.01:
            base_auc -= 0.05  # Very imbalanced is harder
        elif imbalance_ratio < 0.05:
            base_auc -= 0.03  # Moderately imbalanced
        
        # Adjust for category
        if "large" in category:
            base_auc += 0.02  # More data helps
        
        return max(0.5, min(0.98, base_auc))  # Clamp to [0.5, 0.98]

    @staticmethod
    def _build_rationale(profile: DataProfile, category: str, 
                        recommendations: List[ModelRecommendation],
                        hpo_strategy: OptimizationStrategy) -> str:
        """Build human-readable rationale for recommendations."""
        lines = [
            f"Dataset Category: {category}",
            f"Imbalance Ratio: {profile.imbalance_ratio:.4f}",
            f"Size: {profile.n_samples} samples × {profile.n_features} features",
            "",
            "Model Recommendations (in priority order):",
        ]
        
        for rec in sorted(recommendations, key=lambda r: r.priority):
            lines.append(f"  {rec.priority}. {rec.model_name}: {rec.rationale}")
        
        lines.extend([
            "",
            f"HPO Strategy: {hpo_strategy.value}",
            f"Rationale: {'Grid search for small datasets (exhaustive)', 'Bayesian for large datasets (efficient)' if hpo_strategy == OptimizationStrategy.GRID_SEARCH else ''}",
        ])
        
        return "\n".join(lines)
