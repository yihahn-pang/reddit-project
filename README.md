# Sarcastic Reddit Comment Detection

Trained a logistic regression model on 700K Reddit comments to detect sarcasm, reaching 0.76 AUC with 5-fold cross-validation.

**Tech:** Python · scikit-learn · Pandas · Jupyter

## Overview

An end-to-end workflow for training a logistic regression classifier that detects sarcasm in Reddit comments. The dataset has about 700,000 samples with over 5,000 features after preprocessing.

## Results

- **AUC:** 0.7604 (5-fold cross-validation)
- **Best model:** logistic regression, L2 penalty, C = 10, `max_iter = 2500`

| Iteration | Objective | Key Outcome |
|---|---|---|
| 1 | Evaluate performance across training data fractions | AUC plateaus after about 50–75% of the data |
| 2 | Hyperparameter tuning on a 10% subset | Best model: L2 penalty, C = 10 |
| 3 | Train on the full dataset (`max_iter = 1000`) | AUC = 0.7582 |
| 4 | Extend iterations to ensure convergence (`max_iter = 2500`) | Final AUC = 0.7604 |

## Repository Structure

```
├─ Logistic_Regression_Model_Training.ipynb   # Training, tuning and evaluation workflow
└─ models/                                    # Saved .pkl models and tuning summary from each iteration
```

## Getting Started

1. Install dependencies:
   ```bash
   pip install scikit-learn pandas jupyter
   ```
2. Open `Logistic_Regression_Model_Training.ipynb` in Jupyter and run the cells in order.

## Context

Course: CS3244 Machine Learning, National University of Singapore.
