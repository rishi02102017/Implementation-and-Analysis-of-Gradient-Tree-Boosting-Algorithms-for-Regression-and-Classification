# Implementation and Analysis of Gradient Tree Boosting Algorithms for Regression and Classification

**Course:** CSL7530 — Advanced Machine Learning, IIT Jodhpur  
**Reference:** Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2nd edition), Chapter 10  
**Author:** Jyotishman Das (M24CSA013)

---

## Abstract

This repository presents a complete from-scratch implementation of **Algorithm 10.3** (Gradient Tree Boosting for Regression) and **Algorithm 10.4** (Gradient Tree Boosting for K-class Classification) as described in *The Elements of Statistical Learning*. Every component — including the CART regression tree base learner, five loss functions with analytical gradients and line-search optimal terminal-node updates, and the full boosting loop — is implemented in pure Python/NumPy without relying on any existing gradient boosting library.

The algorithms are demonstrated on three benchmark datasets: **California Housing** (regression), **Breast Cancer Wisconsin** (binary classification), and **Wine** (multi-class classification). A systematic hyperparameter study examines the effects of the number of boosting iterations, learning rate, tree depth, stochastic subsampling fraction, and minimum leaf size. Results are validated against scikit-learn's highly optimised reference implementation, confirming the correctness and competitiveness of the from-scratch approach.

---

## Table of Contents

- [Theoretical Background](#theoretical-background)
  - [Algorithm 10.3 — Gradient Tree Boosting (Regression)](#algorithm-103--gradient-tree-boosting-regression)
  - [Algorithm 10.4 — Gradient Tree Boosting for K-class Classification](#algorithm-104--gradient-tree-boosting-for-k-class-classification)
  - [Loss Functions](#loss-functions)
- [Implementation Architecture](#implementation-architecture)
- [Datasets](#datasets)
- [Experimental Results](#experimental-results)
  - [Regression — California Housing](#regression--california-housing)
  - [Binary Classification — Breast Cancer Wisconsin](#binary-classification--breast-cancer-wisconsin)
  - [Multi-class Classification — Wine](#multi-class-classification--wine)
- [Hyperparameter Analysis](#hyperparameter-analysis)
- [Comparison with scikit-learn](#comparison-with-scikit-learn)
- [Project Structure](#project-structure)
- [Installation and Reproducibility](#installation-and-reproducibility)
- [Usage](#usage)
- [References](#references)

---

## Theoretical Background

Gradient boosting machines construct an additive model of weak learners (regression trees) by performing gradient descent in function space. At each iteration, a tree is fit to the negative gradient (pseudo-residuals) of a differentiable loss function, and a line search determines the optimal contribution of each terminal region.

### Algorithm 10.3 — Gradient Tree Boosting (Regression)

Given a differentiable loss function L(y, f(x)) and training data {(x_i, y_i)}:

1. **Initialise** with a constant: f_0(x) = argmin_gamma sum L(y_i, gamma)
2. **For** m = 1 to M:
   - (a) Compute **pseudo-residuals**: r_im = -[dL(y_i, f(x_i)) / df(x_i)] evaluated at f = f_{m-1}
   - (b) Fit a **regression tree** to targets {r_im} giving terminal regions R_jm
   - (c) For each terminal region, compute the **line-search optimal** update: gamma_jm = argmin_gamma sum_{x_i in R_jm} L(y_i, f_{m-1}(x_i) + gamma)
   - (d) **Update**: f_m(x) = f_{m-1}(x) + nu * sum_j gamma_jm * 1(x in R_jm)
3. **Output** f_hat(x) = f_M(x)

### Algorithm 10.4 — Gradient Tree Boosting for K-class Classification

For K-class classification, K score functions F_k(x) are maintained with class probabilities via softmax: p_k(x) = exp(F_k(x)) / sum_l exp(F_l(x)).

1. **Initialise** F_{k,0} = log(prior_k) for k = 1, ..., K
2. **For** m = 1 to M:
   - Compute class probabilities p_k(x_i) via softmax
   - **For** k = 1 to K:
     - Pseudo-residuals: r_ikm = y_ik - p_k(x_i)
     - Fit regression tree to {r_ikm} giving terminal regions R_jkm
     - Newton-Raphson leaf update: gamma_jkm = (K-1)/K * [sum r_ikm] / [sum |r_ikm| * (1 - |r_ikm|)]
     - Update: F_{k,m}(x) = F_{k,m-1}(x) + nu * sum_j gamma_jkm * 1(x in R_jkm)
3. **Output** f_hat_k(x) = F_{k,M}(x) for k = 1, ..., K

**Binary special case (K = 2):** A single function f(x) models the log-odds with binomial deviance loss. The leaf update simplifies to gamma_j = sum(y_i - p_i) / sum(p_i * (1 - p_i)), where p_i = sigmoid(f(x_i)).

### Loss Functions

| Loss | Formula | Negative Gradient | Initial Estimate | Use Case |
|------|---------|-------------------|------------------|----------|
| **Least Squares (L2)** | 0.5 * (y - f)^2 | y - f | mean(y) | Standard regression |
| **LAD (L1)** | \|y - f\| | sign(y - f) | median(y) | Robust regression |
| **Huber** | Quadratic for small residuals, linear for large | Clipped residual | median(y) | Outlier-robust regression |
| **Binomial Deviance** | -[y*f - log(1 + e^f)] | y - sigmoid(f) | log(p / (1-p)) | Binary classification |
| **Multinomial Deviance** | -sum y_k * log(p_k) | y_k - p_k | log(prior_k) | Multi-class classification |

---

## Implementation Architecture

The entire implementation is in pure Python/NumPy. No gradient boosting library is used at any point. The code is organised as a clean Python package:

```
gradient_boosting/
    __init__.py              # Public API exports
    decision_tree.py         # CART regression tree (base learner)
    losses.py                # 5 loss functions with gradients & optimal leaf updates
    gbm_regressor.py         # Algorithm 10.3 — Gradient Boosted Regression Trees
    gbm_classifier.py        # Algorithm 10.4 — Gradient Boosted Classification Trees
```

**CART Regression Tree** (`decision_tree.py`):
- Greedy binary splitting using variance reduction as the impurity criterion with O(n) cumulative-sum evaluation per feature per node.
- Regularisation via `max_depth`, `min_samples_split`, and `min_samples_leaf`.
- Feature subsampling (`max_features`) for stochastic feature selection.
- In-place leaf-value updates (`update_leaf_values()`) — required by the boosting outer loop to replace initial mean-of-residuals with the line-search optimal gamma.
- Leaf assignment (`apply()`) for efficient terminal-region grouping during the line search.
- Aggregated feature importance computation across all internal nodes.

**Gradient Boosting Regressor** (`gbm_regressor.py`):
- Implements Algorithm 10.3 exactly as specified in ESL.
- Stochastic gradient boosting (Friedman, 2002): when `subsample < 1`, a random fraction of training rows is sampled per iteration.
- The tree is fit on the subsample, but optimal gamma is computed on the full training set.
- `staged_predict()` generator for learning-curve analysis.

**Gradient Boosting Classifier** (`gbm_classifier.py`):
- Implements Algorithm 10.4 with automatic dispatch based on the number of unique labels.
- Binary case: single log-odds function with binomial deviance loss and Newton-Raphson leaf updates.
- Multi-class case: K softmax score functions with the (K-1)/K correction factor.
- Provides `predict_proba()`, `staged_predict()`, and `staged_predict_proba()`.

---

## Datasets

Three standard benchmark datasets from scikit-learn are used:

| Dataset | Task | Samples | Features | Classes | Target |
|---------|------|---------|----------|---------|--------|
| **California Housing** | Regression | 20,640 | 8 | — | Median house value ($100k) |
| **Breast Cancer Wisconsin** | Binary classification | 569 | 30 | 2 | Malignant / Benign |
| **Wine** | Multi-class classification | 178 | 13 | 3 | Cultivar (class 0, 1, 2) |

**Preprocessing:** 80/20 train-test split (stratified for classification), features standardised to zero mean and unit variance via StandardScaler fit on the training set only.

### Data Exploration — California Housing

<p align="center">
  <img src="figures/reg_distributions.png" width="85%" alt="Feature and target distributions">
</p>
<p align="center"><em>Feature and target distributions for the California Housing dataset.</em></p>

<p align="center">
  <img src="figures/reg_correlation.png" width="55%" alt="Correlation matrix">
</p>
<p align="center"><em>Correlation matrix showing the relationship between features and the target variable. Median income (MedInc) exhibits the strongest positive correlation with house value.</em></p>

---

## Experimental Results

### Regression — California Housing

**Configuration:** 200 trees, learning rate 0.1, max depth 4, min samples per leaf 5, subsample 0.8, least squares loss.

| Metric | Train | Test |
|--------|-------|------|
| **MSE** | 0.0887 | 0.2393 |
| **MAE** | 0.2076 | 0.3352 |
| **R-squared** | 0.9323 | 0.8174 |

<p align="center">
  <img src="figures/reg_pred_vs_actual.png" width="85%" alt="Predicted vs actual and residual distribution">
</p>
<p align="center"><em>Left: Predicted vs. actual median house values on the test set. The red dashed line is the identity. Right: Residual distribution centred near zero with slight right skew due to target clipping at $5.0.</em></p>

<p align="center">
  <img src="figures/reg_staged_mse.png" width="55%" alt="Staged train vs test MSE">
</p>
<p align="center"><em>Staged MSE across boosting iterations. Training error decreases monotonically while test error stabilises after approximately 150 iterations, indicating mild overfitting.</em></p>

#### Loss Function Comparison

<p align="center">
  <img src="figures/reg_loss_comparison.png" width="75%" alt="Loss function comparison">
</p>
<p align="center"><em>Test-set performance across three regression loss functions. Least Squares achieves the lowest MSE (directly optimised), LAD achieves the best MAE, and Huber offers a robust compromise.</em></p>

#### Feature Importance

<p align="center">
  <img src="figures/reg_feature_importance.png" width="50%" alt="Feature importances">
</p>
<p align="center"><em>Aggregate feature importances from the GBM regressor. MedInc (median income) dominates, consistent with its known strong correlation with housing prices.</em></p>

### Binary Classification — Breast Cancer Wisconsin

**Configuration:** 200 trees, learning rate 0.1, max depth 3, min samples per leaf 5, subsample 0.8, binomial deviance loss.

| Metric | Value |
|--------|-------|
| **Accuracy** | 0.956 |
| **ROC-AUC** | 0.991 |
| **Precision (malignant)** | 0.93 |
| **Recall (malignant)** | 0.93 |
| **F1 (malignant)** | 0.93 |

<p align="center">
  <img src="figures/clf_binary_cm_roc.png" width="80%" alt="Confusion matrix and ROC curve">
</p>
<p align="center"><em>Left: Confusion matrix for binary classification showing 3 false negatives and 2 false positives. Right: ROC curve achieving AUC = 0.991, indicating near-perfect class discrimination.</em></p>

<p align="center">
  <img src="figures/clf_binary_staged_acc.png" width="55%" alt="Staged accuracy binary">
</p>
<p align="center"><em>Staged accuracy for binary classification. Both training and test accuracy converge rapidly, with test accuracy stabilising above 95% within approximately 50 iterations.</em></p>

### Multi-class Classification — Wine

**Configuration:** 200 trees, learning rate 0.1, max depth 3, min samples per leaf 3, subsample 0.8, multinomial deviance loss.

| Metric | Value |
|--------|-------|
| **Accuracy** | 1.000 |
| **Macro F1** | 1.000 |

<p align="center">
  <img src="figures/clf_multi_cm_staged.png" width="80%" alt="Multi-class confusion matrix and staged accuracy">
</p>
<p align="center"><em>Left: Perfect confusion matrix on the Wine test set. Right: Staged accuracy converging to 100% within approximately 30 boosting iterations.</em></p>

---

## Hyperparameter Analysis

A systematic study of five key hyperparameters was conducted, varying each individually while holding the others at their defaults. Results are reported for both regression (California Housing) and binary classification (Breast Cancer).

### Number of Trees (n_estimators, M)

More trees always reduce training loss, but the test error saturates or worsens beyond a point, motivating early stopping in practice.

<p align="center">
  <img src="figures/hp_reg_n_estimators.png" width="48%" alt="HP: n_estimators regression">
  <img src="figures/hp_clf_n_estimators.png" width="48%" alt="HP: n_estimators classification">
</p>
<p align="center"><em>Effect of the number of boosting iterations on regression (left) and classification (right). Training error decreases monotonically; test error eventually plateaus.</em></p>

### Learning Rate (nu, shrinkage)

Smaller learning rates regularise more aggressively and tend to generalise better, but require proportionally more trees to compensate. The optimal range is typically 0.05--0.2 for a fixed budget of 100--200 trees.

<p align="center">
  <img src="figures/hp_reg_learning_rate.png" width="48%" alt="HP: learning rate regression">
  <img src="figures/hp_clf_learning_rate.png" width="48%" alt="HP: learning rate classification">
</p>
<p align="center"><em>Effect of learning rate. Very small values underfit (insufficient budget), while large values overfit.</em></p>

### Tree Depth (max_depth, interaction order J)

Tree depth controls the maximum order of feature interactions captured by each base learner. Depth-1 stumps model only main effects and severely underfit. Depth 3--5 typically provides the best bias-variance trade-off for tabular data.

<p align="center">
  <img src="figures/hp_reg_max_depth.png" width="48%" alt="HP: max depth regression">
  <img src="figures/hp_clf_max_depth.png" width="48%" alt="HP: max depth classification">
</p>
<p align="center"><em>Effect of tree depth. Shallow trees underfit; very deep trees (depth >= 7) tend to overfit.</em></p>

### Subsampling Fraction (subsample)

Subsampling below 1.0 implements Stochastic Gradient Boosting (Friedman, 2002), which introduces beneficial variance reduction. Values around 0.6--0.8 often improve generalisation.

<p align="center">
  <img src="figures/hp_reg_subsample.png" width="48%" alt="HP: subsample regression">
  <img src="figures/hp_clf_subsample.png" width="48%" alt="HP: subsample classification">
</p>
<p align="center"><em>Effect of row subsampling fraction. Moderate stochasticity (0.6--0.8) acts as effective regularisation.</em></p>

### Minimum Samples per Leaf (min_samples_leaf)

This parameter constrains the minimum number of training samples in each leaf node. Larger values prevent overly specific splits, acting as a form of regularisation.

<p align="center">
  <img src="figures/hp_reg_min_samples_leaf.png" width="48%" alt="HP: min samples leaf regression">
  <img src="figures/hp_clf_min_samples_leaf.png" width="48%" alt="HP: min samples leaf classification">
</p>
<p align="center"><em>Effect of minimum leaf size. Small values (1--3) allow fitting noise; very large values lose fine-grained patterns.</em></p>

### Learning Rate x Number of Trees Interaction

A fundamental insight from Friedman (2001): lower learning rates paired with more trees consistently yield better generalisation, even when the total "shrinkage budget" (nu x M) is held approximately constant.

<p align="center">
  <img src="figures/hp_reg_lr_nest_interaction.png" width="65%" alt="LR x n_estimators interaction">
</p>
<p align="center"><em>Test MSE for different learning rate / number of trees combinations. The configuration nu=0.03, M=600 outperforms nu=0.5, M=50 despite similar computational budgets.</em></p>

### Summary of Hyperparameter Effects

| Hyperparameter | Key Finding | Recommended Range |
|---|---|---|
| **n_estimators** | More trees reduce training error monotonically; test error plateaus then increases | 100--300 (with early stopping) |
| **learning_rate** | Smaller values generalise better but need more trees | 0.05--0.2 |
| **max_depth** | Controls interaction depth; stumps underfit, deep trees overfit | 3--5 |
| **subsample** | Stochastic subsampling acts as regularisation | 0.6--0.8 |
| **min_samples_leaf** | Prevents overly specific splits | 5--15 |

---

## Comparison with scikit-learn

To validate the correctness of our from-scratch implementation, we compare against scikit-learn's `GradientBoostingRegressor` and `GradientBoostingClassifier` using identical hyperparameters.

### Regression — California Housing

| Implementation | MSE | MAE | R-squared |
|---|---|---|---|
| **Ours** | 0.2393 | 0.3352 | 0.8174 |
| **scikit-learn** | 0.2216 | 0.3197 | 0.8309 |

### Binary Classification — Breast Cancer

| Implementation | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| **Ours** | 0.9561 | 0.9653 | 0.9911 |
| **scikit-learn** | 0.9649 | 0.9722 | 0.9935 |

### Multi-class Classification — Wine

| Implementation | Accuracy | Macro F1 |
|---|---|---|
| **Ours** | 1.0000 | 1.0000 |
| **scikit-learn** | 0.9722 | 0.9728 |

<p align="center">
  <img src="figures/comparison_regression.png" width="42%" alt="Prediction correlation">
</p>
<p align="center"><em>Scatter plot of test-set predictions from our implementation vs. scikit-learn for the regression task. Points cluster tightly around the identity line, confirming algorithmic agreement.</em></p>

**Discussion:** Our implementation achieves comparable performance across all three tasks. The small numerical differences arise from implementation-level details in tree splitting (tie-breaking, traversal order, floating-point precision) rather than algorithmic differences. scikit-learn achieves faster wall-clock times due to its Cython-optimised tree-building internals.

---

## Project Structure

```
AML-Assignment1/
    gradient_boosting/               # From-scratch implementation (core package)
        __init__.py                  # Public API exports
        decision_tree.py             # CART regression tree base learner
        losses.py                    # Loss functions with gradients & optimal leaf updates
        gbm_regressor.py             # Algorithm 10.3 — Gradient Boosted Regression Trees
        gbm_classifier.py            # Algorithm 10.4 — Gradient Boosted Classification Trees
    figures/                         # Generated figures (PDF + PNG)
    AML_Assignment1.ipynb            # Interactive Jupyter notebook with full analysis
    generate_figures.py              # Script to regenerate all report figures
    report.tex                       # LaTeX source for the technical report
    report.pdf                       # Compiled technical report
    iitj_logo.png                    # Institute logo (used in the report cover page)
    requirements.txt                 # Python dependencies
    README.md                        # This file
```

---

## Installation and Reproducibility

### Prerequisites

- Python 3.10 or later
- pip (Python package manager)

### Setup

```bash
# Clone the repository
git clone https://github.com/<username>/AML-Assignment1.git
cd AML-Assignment1

# Create and activate a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

```
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
jupyter>=1.0.0
```

scikit-learn is used **only** for dataset loading, evaluation metrics, and the final comparison. No gradient boosting implementation from any library is used.

### Reproducibility Notes

- All random operations use a fixed seed (`random_state = 42`).
- Datasets are loaded directly from scikit-learn (no external downloads required).
- The Jupyter notebook takes approximately 10--15 minutes to execute end-to-end on a modern machine.
- Tested on Python 3.10+ / macOS (Apple Silicon).

---

## Usage

### Running the Jupyter Notebook

```bash
jupyter notebook AML_Assignment1.ipynb
```

The notebook contains the complete analysis: data exploration, model training, evaluation, hyperparameter sweeps, and scikit-learn comparison, with all outputs and visualisations pre-generated.

### Regenerating Report Figures

```bash
python3 generate_figures.py
```

This produces all 21 publication-quality figures in the `figures/` directory (both PDF and PNG formats).

### Compiling the Technical Report

```bash
# Using tectonic (recommended — single-command, auto-downloads packages)
tectonic report.tex

# Or using a standard LaTeX distribution
pdflatex report.tex && pdflatex report.tex
```

### Using the Package Programmatically

```python
import numpy as np
from gradient_boosting import GradientBoostingRegressor, GradientBoostingClassifier

# Regression
model = GradientBoostingRegressor(
    n_estimators=200, learning_rate=0.1, max_depth=4,
    subsample=0.8, loss="ls", random_state=42,
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Binary Classification
clf = GradientBoostingClassifier(
    n_estimators=200, learning_rate=0.1, max_depth=3,
    subsample=0.8, random_state=42,
)
clf.fit(X_train, y_train)
probabilities = clf.predict_proba(X_test)
labels = clf.predict(X_test)

# Multi-class Classification (automatic dispatch for K >= 3)
clf_multi = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1)
clf_multi.fit(X_train, y_train)  # y_train has 3+ unique classes
labels = clf_multi.predict(X_test)
```

---

## References

1. J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *The Annals of Statistics*, vol. 29, no. 5, pp. 1189--1232, 2001.

2. J. H. Friedman, "Stochastic gradient boosting," *Computational Statistics & Data Analysis*, vol. 38, no. 4, pp. 367--378, 2002.

3. T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed. New York: Springer, 2009.

4. L. Breiman, J. Friedman, C. J. Stone, and R. A. Olshen, *Classification and Regression Trees*. CRC Press, 1984.

5. L. Mason, J. Baxter, P. Bartlett, and M. Frean, "Boosting algorithms as gradient descent," in *Advances in Neural Information Processing Systems (NeurIPS)*, 1999.

6. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825--2830, 2011.

---

*Department of Computer Science and Engineering, Indian Institute of Technology Jodhpur*
