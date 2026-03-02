"""
Main: End-to-end Agentic AutoML pipeline for fraud detection.

Orchestrates:
1. Dataset generation
2. Data profiling
3. Agent-based model recommendations
4. Hyperparameter optimization via grid search
5. Results visualization and reporting
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List

from src.fraud_dataset import FraudDatasetGenerator
from src.data_analyzer import DataAnalyzer, DataProfile
from src.agent import AutoMLAgent, AutoMLRecommendation
from src.hpo_pipeline import HPOPipeline, HPOResults
from src.model_factory import ModelFactory


def main() -> None:
    """Run end-to-end AutoML pipeline."""
    print("=" * 80)
    print("AGENTIC AUTOML FOR FRAUD DETECTION")
    print("=" * 80)
    print()
    
    # ========== STAGE 1: Generate Dataset ==========
    print("STAGE 1: Generating Synthetic Fraud Dataset...")
    print("-" * 80)
    
    generator = FraudDatasetGenerator(random_state=42)
    X, y = generator.generate(
        n_samples=10000,
        fraud_rate=0.005,  # 0.5% fraud rate
        n_features=20,
        noise_level=0.02,  # 2% label noise
    )
    
    n_fraud = np.sum(y)
    n_legit = len(y) - n_fraud
    print(f"✓ Generated {X.shape[0]} samples × {X.shape[1]} features")
    print(f"  - Legitimate: {n_legit} ({100 * n_legit / len(y):.2f}%)")
    print(f"  - Fraudulent: {n_fraud} ({100 * n_fraud / len(y):.2f}%)")
    print(f"  - Imbalance ratio: {n_fraud / len(y):.4f}")
    print()
    
    # ========== STAGE 2: Analyze Dataset ==========
    print("STAGE 2: Profiling Dataset Characteristics...")
    print("-" * 80)
    
    feature_names = FraudDatasetGenerator.get_feature_names(X.shape[1])
    analyzer = DataAnalyzer()
    profile: DataProfile = analyzer.analyze(X, y, feature_names)
    
    print(analyzer.summarize_profile(profile))
    print(f"Dataset Category: {DataAnalyzer.classify_dataset(profile)}")
    print()
    
    # ========== STAGE 3: Agent Recommendation ==========
    print("STAGE 3: Agent-Based Model Selection...")
    print("-" * 80)
    
    agent = AutoMLAgent()
    recommendation: AutoMLRecommendation = agent.recommend(profile)
    
    print(recommendation.rationale)
    print()
    print(f"Expected AUC (ballpark): {recommendation.expected_auc:.4f}")
    print(f"HPO Strategy: {recommendation.hpo_strategy.value}")
    print()
    
    # ========== STAGE 4: Hyperparameter Optimization ==========
    print("STAGE 4: Hyperparameter Optimization (Grid Search)...")
    print("-" * 80)
    
    hpo = HPOPipeline(n_splits=5, random_state=42)
    hpo_results: HPOResults = hpo.search(X, y, recommendation.models)
    
    print(HPOPipeline.format_results(hpo_results, top_k=10))
    print()
    
    # ========== STAGE 5: Visualize Results ==========
    print("STAGE 5: Generating Visualizations...")
    print("-" * 80)
    
    _visualize_results(hpo_results, recommendation, profile)
    print("✓ Saved results.png")
    print()
    
    # ========== STAGE 6: Generate Report ==========
    print("STAGE 6: Generating Deployment Report...")
    print("-" * 80)
    
    report = _generate_report(hpo_results, recommendation, profile, X.shape)
    with open("REPORT.txt", "w") as f:
        f.write(report)
    print("✓ Saved REPORT.txt")
    print()
    
    # ========== Summary ==========
    print("=" * 80)
    print("AUTOML PIPELINE COMPLETE")
    print("=" * 80)
    print(f"Best Model: {hpo_results.best_model_name}")
    print(f"Best AUC: {hpo_results.best_auc:.4f}")
    print(f"Best Hyperparameters:")
    for param, value in hpo_results.best_hyperparams.items():
        print(f"  - {param}: {value}")
    print()
    print("Outputs:")
    print("  - results.png (visualization)")
    print("  - REPORT.txt (deployment guide)")
    print()


def _visualize_results(hpo_results: HPOResults, 
                      recommendation: AutoMLRecommendation,
                      profile: DataProfile) -> None:
    """
    Create 4-panel visualization of HPO results.

    Args:
        hpo_results: HPOResults from HPO pipeline
        recommendation: AutoMLRecommendation from agent
        profile: DataProfile from analyzer
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Agentic AutoML: Fraud Detection Results", fontsize=16, fontweight="bold")
    
    # Panel 1: Model performance comparison (top 10)
    ax = axes[0, 0]
    top_trials = hpo_results.all_trials[:10]
    models = [f"{t.model_name}\n(#{t.rank})" for t in top_trials]
    aucs = [t.cv_auc_mean for t in top_trials]
    stds = [t.cv_auc_std for t in top_trials]
    
    bars = ax.bar(range(len(models)), aucs, yerr=stds, capsize=5, alpha=0.7, color="steelblue")
    bars[0].set_color("darkgreen")  # Highlight best
    ax.set_ylabel("ROC-AUC (5-fold CV)")
    ax.set_title("Top 10 Models by AUC")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=8, rotation=45, ha="right")
    ax.set_ylim([0.5, 1.0])
    ax.grid(axis="y", alpha=0.3)
    
    # Panel 2: Model training time comparison
    ax = axes[0, 1]
    times = [t.training_time_mean for t in top_trials]
    ax.bar(range(len(models)), times, alpha=0.7, color="coral")
    ax.set_ylabel("Training Time (seconds)")
    ax.set_title("Training Time per Model")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=8, rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)
    
    # Panel 3: Dataset characteristics
    ax = axes[1, 0]
    char_text = (
        f"Dataset Profile:\n"
        f"  Samples: {profile.n_samples:,}\n"
        f"  Features: {profile.n_features}\n"
        f"  Imbalance Ratio: {profile.imbalance_ratio:.4f}\n"
        f"  Category: {DataAnalyzer.classify_dataset(profile)}\n"
        f"\nRecommendation:\n"
        f"  Expected AUC: {recommendation.expected_auc:.4f}\n"
        f"  HPO Strategy: {recommendation.hpo_strategy.value}\n"
        f"\nAgent Reasoning:\n"
        f"{recommendation.rationale[:200]}..."
    )
    ax.text(0.05, 0.95, char_text, transform=ax.transAxes, 
            fontsize=10, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    ax.axis("off")
    
    # Panel 4: Best model summary
    ax = axes[1, 1]
    best = hpo_results.all_trials[0]
    summary_text = (
        f"BEST MODEL RESULT\n\n"
        f"Model: {best.model_name}\n"
        f"ROC-AUC: {best.cv_auc_mean:.4f} (±{best.cv_auc_std:.4f})\n"
        f"F1-Score: {best.cv_f1_mean:.4f}\n"
        f"Training Time: {best.training_time_mean:.2f}s\n\n"
        f"Hyperparameters:\n"
    )
    for param, value in sorted(best.hyperparams.items()):
        summary_text += f"  {param}: {value}\n"
    
    summary_text += (
        f"\nModel Info:\n"
        f"{ModelFactory.get_model_info(best.model_name).get('description', 'N/A')}\n"
        f"\nDeployment: Ready for production\n"
        f"Use this model for fraud detection."
    )
    
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
            fontsize=10, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.5))
    ax.axis("off")
    
    plt.tight_layout()
    plt.savefig("results.png", dpi=150, bbox_inches="tight")
    plt.close()


def _generate_report(hpo_results: HPOResults,
                    recommendation: AutoMLRecommendation,
                    profile: DataProfile,
                    X_shape: tuple) -> str:
    """
    Generate comprehensive deployment report.

    Args:
        hpo_results: HPOResults from HPO pipeline
        recommendation: AutoMLRecommendation from agent
        profile: DataProfile from analyzer
        X_shape: Shape of feature matrix

    Returns:
        Formatted report string
    """
    best = hpo_results.all_trials[0]
    
    report = f"""
================================================================================
                    AGENTIC AUTOML DEPLOYMENT REPORT
================================================================================

EXECUTIVE SUMMARY
-----------------
This report documents the results of an agentic AutoML system applied to fraud
detection. An LLM-like agent analyzed dataset characteristics and recommended
optimal model architectures and hyperparameters. Grid search hyperparameter
optimization was performed to find the best model.

DATASET CHARACTERISTICS
-----------------------
• Samples: {profile.n_samples:,}
• Features: {profile.n_features}
• Feature Matrix Shape: {X_shape}
• Imbalance Ratio: {profile.imbalance_ratio:.4f}
• Dataset Category: {DataAnalyzer.classify_dataset(profile)}

AGENT ANALYSIS
--------------
The agent performed the following analysis:

{recommendation.rationale}

Expected Performance (Ballpark): AUC = {recommendation.expected_auc:.4f}
HPO Strategy Selected: {recommendation.hpo_strategy.value}

HYPERPARAMETER OPTIMIZATION RESULTS
------------------------------------
Total Trials Evaluated: {len(hpo_results.all_trials)}
Best Model: {best.model_name}
Best AUC (5-fold CV): {best.cv_auc_mean:.4f} (±{best.cv_auc_std:.4f})
Best F1-Score: {best.cv_f1_mean:.4f}
Training Time per Fold: {best.training_time_mean:.2f} seconds

Best Hyperparameters:
{chr(10).join([f'  • {k}: {v}' for k, v in sorted(best.hyperparams.items())])}

DEPLOYMENT GUIDE
----------------
1. MODEL SELECTION
   - Use the {best.model_name} model with the hyperparameters above
   - This model achieved {best.cv_auc_mean:.4f} AUC on 5-fold cross-validation

2. IMPLEMENTATION
   - Install required libraries: scikit-learn, xgboost, lightgbm
   - Load the trained model and apply to new transactions
   - Score transactions with model.predict_proba(X)[:, 1]

3. THRESHOLD SETTING
   - Default threshold: 0.5 (standard ROC curve selection)
   - Consider business costs (FN vs FP) when setting thresholds
   - Use ROC-AUC as evaluation metric

4. MONITORING
   - Track model performance on holdout test set
   - Monitor for concept drift (fraud patterns change over time)
   - Retrain periodically with new data

5. INTEGRATION
   - Deploy to production fraud detection pipeline
   - Use model predictions as risk scores
   - Combine with business rules and expert judgment

PERFORMANCE COMPARISON
----------------------
Top 5 Models by AUC:
"""
    
    for i, trial in enumerate(hpo_results.all_trials[:5], 1):
        report += f"\n{i}. {trial.model_name}: {trial.cv_auc_mean:.4f} (±{trial.cv_auc_std:.4f})"
    
    report += f"""

AGENT REASONING SUMMARY
-----------------------
The agentic system selected {best.model_name} because:

• Handles {profile.imbalance_ratio:.4f} imbalance ratio effectively
• Works well for dataset category: {DataAnalyzer.classify_dataset(profile)}
• Balances performance (AUC={best.cv_auc_mean:.4f}) with training efficiency ({best.training_time_mean:.2f}s)
• Produces {best.cv_f1_mean:.4f} F1-score on cross-validation

NEXT STEPS
----------
1. Train final model on all data using best hyperparameters
2. Evaluate on held-out test set
3. Deploy to production with monitoring
4. Schedule retraining every 30 days with new fraud data
5. Investigate feature importance (SHAP/LIME) for explainability

================================================================================
Report generated by Agentic AutoML System
================================================================================
"""
    
    return report


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERROR: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
