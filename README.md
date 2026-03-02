# Agentic AutoML for Fraud Detection

An LLM-based AutoML system that analyzes dataset characteristics and recommends optimal model architectures and hyperparameters for fraud detection tasks.

## Overview

This system demonstrates **Agentic AutoML**: an LLM agent analyzes your dataset and makes intelligent recommendations about which models to use and how to tune them, rather than requiring manual experimentation.

**Key Components:**
- **Data Analyzer**: Profiles datasets (size, imbalance, feature types) to classify complexity
- **AutoML Agent**: Rules-based agent that reasons about data characteristics and recommends models
- **Model Factory**: Flexible constructors for Logistic Regression, Random Forest, XGBoost, LightGBM
- **HPO Pipeline**: Grid search with cross-validation to find optimal hyperparameters
- **Visualization**: Results dashboard with model performance, training times, and recommendations

## Architecture

```
Input Dataset
    ↓
Data Analyzer (characterize)
    ↓
AutoML Agent (recommend models + HPO params)
    ↓
Model Factory (construct models)
    ↓
HPO Pipeline (grid search + cross-validation)
    ↓
Best Model + Hyperparameters
    ↓
Visualization + Deployment Report
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run End-to-End Pipeline

```bash
python main.py
```

This will:
1. Generate a synthetic fraud dataset (10K transactions, 0.5% fraud rate)
2. Analyze dataset characteristics
3. Get agent recommendations for models
4. Run hyperparameter optimization
5. Save visualizations to `results.png`
6. Generate deployment report in `REPORT.txt`

### Example Output

```
AGENTIC AUTOML FOR FRAUD DETECTION
================================================================================

STAGE 1: Generating Synthetic Fraud Dataset...
✓ Generated 10000 samples × 20 features
  - Legitimate: 9950 (99.50%)
  - Fraudulent: 50 (0.50%)
  - Imbalance ratio: 0.0050

STAGE 2: Profiling Dataset Characteristics...
Dataset Category: small_imbalanced
Imbalance Ratio: 0.0050

STAGE 3: Agent-Based Model Selection...
Dataset Category: small_imbalanced
Imbalance Ratio: 0.0050
[Agent recommends: RandomForest (priority 1), XGBoost (priority 2), LightGBM (priority 3)]

STAGE 4: Hyperparameter Optimization (Grid Search)...
Top 10 Models by AUC:
Rank   Model         AUC      AUC Std    F1       Time (s)
1      RandomForest  0.9245   0.0156     0.7891   2.34
2      XGBoost       0.9108   0.0187     0.7654   3.12
3      LightGBM      0.8967   0.0201     0.7421   1.56
...

STAGE 5: Generating Visualizations...
✓ Saved results.png

AUTOML PIPELINE COMPLETE
Best Model: RandomForest
Best AUC: 0.9245
Best Hyperparameters:
  - n_estimators: 100
  - max_depth: 10
  - min_samples_split: 5
  - class_weight: balanced
```

## How the Agent Works

The AutoML agent uses **rule-based reasoning** to make model recommendations:

### 1. Dataset Classification

Classifies datasets into 4 categories:
- **small_imbalanced**: < 100K samples, < 10% minority class
  - Recommendation: RandomForest, XGBoost, LightGBM with class weighting
- **small_balanced**: < 100K samples, >= 10% minority class
  - Recommendation: Logistic Regression, RandomForest, XGBoost
- **large_imbalanced**: >= 100K samples, < 10% minority class
  - Recommendation: LightGBM, XGBoost with fast tuning
- **large_balanced**: >= 100K samples, >= 10% minority class
  - Recommendation: XGBoost, LightGBM

### 2. Hyperparameter Ranges

For each recommended model, the agent suggests reasonable hyperparameter ranges:

**RandomForest (small_imbalanced):**
```python
{
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [2, 5, 10],
    "class_weight": ["balanced", "balanced_subsample"]
}
```

**XGBoost (small_imbalanced):**
```python
{
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "scale_pos_weight": [10, 100, 200]  # For imbalance
}
```

### 3. Optimization Strategy Selection

- **Grid Search** for small datasets (< 10K): Exhaustive search over all hyperparameter combinations
- **Bayesian Optimization** for large datasets: Efficient sequential search

### 4. Performance Estimation

Estimates expected AUC based on:
- Imbalance ratio (more imbalanced = harder)
- Dataset category (more data = easier)
- Model complexity (boosting > trees > linear)

## Datasets

### Synthetic Fraud Dataset

The included dataset generator creates realistic fraud patterns:

**Legitimate Transaction Features:**
- Small amounts (log-normal distribution)
- Low merchant risk scores
- Regular transaction patterns
- High geographic consistency
- Same device usage
- Moderate velocity (transactions/hour)

**Fraudulent Transaction Features:**
- Large amounts
- High-risk merchants
- Irregular patterns
- Cross-country transactions
- New devices
- High velocity (rapid-fire transactions)

### Using Your Own Data

To run HPO on your dataset:

```python
import numpy as np
from src.data_analyzer import DataAnalyzer
from src.agent import AutoMLAgent
from src.hpo_pipeline import HPOPipeline

# Load your data
X = np.load("your_features.npy")
y = np.load("your_labels.npy")

# Profile dataset
analyzer = DataAnalyzer()
profile = analyzer.analyze(X, y)

# Get agent recommendations
agent = AutoMLAgent()
recommendation = agent.recommend(profile)

# Run HPO
hpo = HPOPipeline(n_splits=5)
results = hpo.search(X, y, recommendation.models)

# Best model
print(f"Best: {results.best_model_name}")
print(f"AUC: {results.best_auc:.4f}")
print(f"Hyperparams: {results.best_hyperparams}")
```

## Models

### Supported Models

1. **Logistic Regression**
   - Fast training, interpretable
   - Good for baseline comparison
   - Works well for balanced, low-dimensional data

2. **Random Forest**
   - Non-linear patterns
   - Built-in feature importance
   - Good at handling class imbalance via `class_weight`
   - Medium training time

3. **XGBoost**
   - State-of-the-art boosting
   - Handles imbalance via `scale_pos_weight`
   - Slow but very accurate
   - Good for small-to-medium datasets

4. **LightGBM**
   - Fast gradient boosting
   - Built-in `is_unbalance` parameter
   - Very memory-efficient
   - Best for large datasets and production

## Hyperparameter Optimization

The HPO pipeline runs **stratified K-fold cross-validation** (default: 5 folds) to evaluate each hyperparameter combination.

**Metrics Tracked:**
- **ROC-AUC**: Primary metric (standard for fraud detection)
- **F1-Score**: Weighted average of precision and recall
- **Training Time**: Total time across all folds

**Grid Search Strategy:**
- Evaluates all combinations of hyperparameters
- Stratified splits preserve class balance in each fold
- Reports mean and std of each metric

## Results & Interpretation

### Output Files

1. **results.png** - 4-panel visualization:
   - Panel 1: Top 10 models by AUC
   - Panel 2: Training time comparison
   - Panel 3: Dataset profile and agent reasoning
   - Panel 4: Best model summary and hyperparameters

2. **REPORT.txt** - Deployment guide:
   - Executive summary
   - Dataset characteristics
   - Agent analysis and reasoning
   - Top 5 models by performance
   - Hyperparameter optimization results
   - Deployment recommendations
   - Next steps for production

### Interpreting Results

**High AUC (> 0.85):**
- Model captures fraud patterns well
- Ready for testing on hold-out data

**Large AUC Std (> 0.05):**
- Performance varies across folds
- May indicate overfitting or data leakage
- Consider regularization or feature engineering

**Slow Training Time:**
- XGBoost with many iterations or deep trees
- May need to reduce `n_estimators` or `max_depth` for production
- LightGBM usually faster for large datasets

## Testing

Run the unit test suite:

```bash
pytest tests/ -v
```

Test coverage:
- **test_data_analyzer.py**: Dataset profiling and classification
- **test_agent.py**: Model recommendations and reasoning
- **test_model_factory.py**: Model construction and hyperparameters
- **test_hpo_pipeline.py**: Grid search and cross-validation
- **test_fraud_dataset.py**: Dataset generation and feature distributions

## Production Deployment

### 1. Train Final Model

```python
from src.model_factory import ModelFactory

# Create final model with best hyperparams
model = ModelFactory.create("RandomForest", {
    "n_estimators": 100,
    "max_depth": 10,
    "class_weight": "balanced"
})

# Train on all available data
model.fit(X_train, y_train)

# Save to disk
import pickle
with open("fraud_model.pkl", "wb") as f:
    pickle.dump(model, f)
```

### 2. Score Transactions

```python
# Load model
with open("fraud_model.pkl", "rb") as f:
    model = pickle.load(f)

# Score new transactions
fraud_scores = model.predict_proba(X_new)[:, 1]  # Class 1 probability
```

### 3. Monitoring

- **Performance Tracking**: Compare model predictions on new data to known labels
- **Concept Drift**: Monitor if fraud patterns change over time
- **Feature Drift**: Track if feature distributions shift
- **Retraining Schedule**: Retrain model every 30 days with new fraud data

## Future Extensions

1. **Feature Engineering**: Add derived features (ratios, interactions, time-series)
2. **Explainability**: SHAP/LIME for feature importance and decision explanations
3. **Adversarial Robustness**: Stress-test model against adversarial fraud patterns
4. **Real Datasets**: Evaluate on Kaggle fraud detection datasets
5. **Cost-Sensitive Learning**: Optimize for business metrics (cost of FN vs FP)
6. **Ensemble Methods**: Combine multiple models for improved robustness
7. **Federated Learning**: Train models on distributed data without centralization

## References

- **AutoML-Agent** (ICML 2025): Multi-agent LLM framework for full-pipeline AutoML
- **XGBoost**: Chen & Guestrin, 2016 - Gradient Boosting Decision Trees
- **LightGBM**: Ke et al., 2017 - A Fast and Accurate Decision Tree Boosting
- **Fraud Detection**: Classic task in anomaly detection and imbalanced learning

## License

MIT License - See LICENSE file for details.

## Contact

For questions or contributions, please open an issue on GitHub.
