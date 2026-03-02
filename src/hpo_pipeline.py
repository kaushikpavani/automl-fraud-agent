"""
HPO Pipeline: Hyperparameter optimization with cross-validation.

Runs grid search over recommended hyperparameters, tracks performance,
and returns best model + hyperparameters.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

from src.model_factory import ModelFactory


@dataclass
class TrialResult:
    """Result of a single HPO trial."""
    model_name: str
    hyperparams: Dict[str, Any]
    cv_auc_mean: float
    cv_auc_std: float
    cv_f1_mean: float
    training_time_mean: float  # seconds
    rank: int  # 1 = best


@dataclass
class HPOResults:
    """Complete HPO results."""
    best_model_name: str
    best_hyperparams: Dict[str, Any]
    best_auc: float
    all_trials: List[TrialResult]


class HPOPipeline:
    """Run hyperparameter optimization with cross-validation."""

    def __init__(self, n_splits: int = 5, random_state: int = 42):
        """
        Initialize HPO pipeline.

        Args:
            n_splits: Number of cross-validation splits
            random_state: Random seed for reproducibility
        """
        self.n_splits = n_splits
        self.random_state = random_state
        self.cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    def search(self, X: np.ndarray, y: np.ndarray,
              model_recommendations: List[Any]) -> HPOResults:
        """
        Run grid search over recommended hyperparameters.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target vector (n_samples,)
            model_recommendations: List of ModelRecommendation objects from agent

        Returns:
            HPOResults with best model and hyperparameters
        """
        all_trials = []
        
        for recommendation in model_recommendations:
            # Grid search for this model
            trials = self._grid_search_model(
                X, y,
                recommendation.model_name,
                recommendation.hyperparams
            )
            all_trials.extend(trials)
        
        # Rank all trials by AUC
        all_trials.sort(key=lambda t: t.cv_auc_mean, reverse=True)
        for i, trial in enumerate(all_trials, 1):
            trial.rank = i
        
        # Return best trial
        best = all_trials[0]
        
        return HPOResults(
            best_model_name=best.model_name,
            best_hyperparams=best.hyperparams,
            best_auc=best.cv_auc_mean,
            all_trials=all_trials,
        )

    def _grid_search_model(self, X: np.ndarray, y: np.ndarray,
                          model_name: str,
                          hyperparam_ranges: Dict[str, List]) -> List[TrialResult]:
        """
        Grid search over hyperparameter combinations for one model.

        Args:
            X: Feature matrix
            y: Target vector
            model_name: Name of the model
            hyperparam_ranges: Dict of param_name: [list of values]

        Returns:
            List of TrialResult for each hyperparameter combination
        """
        trials = []
        
        # Generate all hyperparameter combinations
        param_names = sorted(hyperparam_ranges.keys())
        param_lists = [hyperparam_ranges[name] for name in param_names]
        
        # Cartesian product of hyperparameters
        import itertools
        param_combinations = list(itertools.product(*param_lists))
        
        for combo in param_combinations:
            hyperparams = {name: value for name, value in zip(param_names, combo)}
            
            # Create model
            try:
                model = ModelFactory.create(model_name, hyperparams)
            except Exception as e:
                # Skip invalid hyperparameter combinations
                continue
            
            # Cross-validate
            cv_results = cross_validate(
                model, X, y,
                cv=self.cv,
                scoring={"auc": "roc_auc", "f1": "f1"},
                n_jobs=-1,
                return_train_score=False,
            )
            
            # Extract metrics
            cv_auc_scores = cv_results["test_auc"]
            cv_f1_scores = cv_results["test_f1"]
            training_times = cv_results["fit_time"]
            
            trial = TrialResult(
                model_name=model_name,
                hyperparams=hyperparams.copy(),
                cv_auc_mean=float(np.mean(cv_auc_scores)),
                cv_auc_std=float(np.std(cv_auc_scores)),
                cv_f1_mean=float(np.mean(cv_f1_scores)),
                training_time_mean=float(np.mean(training_times)),
                rank=0,  # Will be set later
            )
            
            trials.append(trial)
        
        return trials

    @staticmethod
    def format_results(hpo_results: HPOResults, top_k: int = 10) -> str:
        """
        Format HPO results for display.

        Args:
            hpo_results: HPOResults object
            top_k: Number of top trials to display

        Returns:
            Formatted string with results
        """
        lines = [
            "=== HYPERPARAMETER OPTIMIZATION RESULTS ===",
            "",
            f"Best Model: {hpo_results.best_model_name}",
            f"Best AUC: {hpo_results.best_auc:.4f}",
            f"Best Hyperparameters: {hpo_results.best_hyperparams}",
            "",
            f"Top {min(top_k, len(hpo_results.all_trials))} Trials:",
            "-" * 100,
            f"{'Rank':<6} {'Model':<15} {'AUC':<8} {'AUC Std':<10} {'F1':<8} {'Time (s)':<10}",
            "-" * 100,
        ]
        
        for trial in hpo_results.all_trials[:top_k]:
            lines.append(
                f"{trial.rank:<6} {trial.model_name:<15} "
                f"{trial.cv_auc_mean:<8.4f} {trial.cv_auc_std:<10.4f} "
                f"{trial.cv_f1_mean:<8.4f} {trial.training_time_mean:<10.2f}"
            )
        
        lines.append("-" * 100)
        
        return "\n".join(lines)
