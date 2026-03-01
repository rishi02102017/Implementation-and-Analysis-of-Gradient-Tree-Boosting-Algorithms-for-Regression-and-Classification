"""
Generate all publication-quality figures for the AML Assignment 1 report.

Usage:
    python3 generate_figures.py

Outputs PDF figures into the figures/ directory.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, f1_score, confusion_matrix, roc_auc_score, roc_curve,
    classification_report,
)
from sklearn.ensemble import (
    GradientBoostingRegressor as SKLearnGBR,
    GradientBoostingClassifier as SKLearnGBC,
)
from gradient_boosting import GradientBoostingRegressor, GradientBoostingClassifier

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.0)

FIGDIR = "figures"
SEED = 42
np.random.seed(SEED)


def savefig(name):
    path = os.path.join(FIGDIR, name)
    plt.savefig(path)
    plt.close()
    print(f"  -> {path}")


# ===================================================================
# 1. Load datasets & prepare splits
# ===================================================================
print("Loading datasets ...")

# Regression
housing = fetch_california_housing()
X_reg, y_reg = housing.data, housing.target
X_reg_tr, X_reg_te, y_reg_tr, y_reg_te = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=SEED
)
sc_reg = StandardScaler()
X_reg_tr_sc = sc_reg.fit_transform(X_reg_tr)
X_reg_te_sc = sc_reg.transform(X_reg_te)

# Binary classification
bc = load_breast_cancer()
X_bc, y_bc = bc.data, bc.target
X_bc_tr, X_bc_te, y_bc_tr, y_bc_te = train_test_split(
    X_bc, y_bc, test_size=0.2, stratify=y_bc, random_state=SEED
)
sc_bc = StandardScaler()
X_bc_tr_sc = sc_bc.fit_transform(X_bc_tr)
X_bc_te_sc = sc_bc.transform(X_bc_te)

# Multiclass
wine = load_wine()
X_w, y_w = wine.data, wine.target
X_w_tr, X_w_te, y_w_tr, y_w_te = train_test_split(
    X_w, y_w, test_size=0.2, stratify=y_w, random_state=SEED
)
sc_w = StandardScaler()
X_w_tr_sc = sc_w.fit_transform(X_w_tr)
X_w_te_sc = sc_w.transform(X_w_te)

# Sweep subset for regression (efficiency)
rng = np.random.RandomState(SEED)
SWEEP_N = 4000
sweep_idx = rng.choice(len(y_reg_tr), SWEEP_N, replace=False)
X_sw_tr, y_sw_tr = X_reg_tr_sc[sweep_idx], y_reg_tr[sweep_idx]

# ===================================================================
# 2. Train default models
# ===================================================================
print("Training default models ...")

gbr = GradientBoostingRegressor(
    n_estimators=200, learning_rate=0.1, max_depth=4,
    min_samples_leaf=5, subsample=0.8, loss="ls", random_state=SEED,
)
gbr.fit(X_reg_tr_sc, y_reg_tr)

gbc = GradientBoostingClassifier(
    n_estimators=200, learning_rate=0.1, max_depth=3,
    min_samples_leaf=5, subsample=0.8, random_state=SEED,
)
gbc.fit(X_bc_tr_sc, y_bc_tr)

gbc_w = GradientBoostingClassifier(
    n_estimators=200, learning_rate=0.1, max_depth=3,
    min_samples_leaf=3, subsample=0.8, random_state=SEED,
)
gbc_w.fit(X_w_tr_sc, y_w_tr)

# ===================================================================
# Figure: Feature distributions — California Housing
# ===================================================================
print("Generating figures ...")

df_reg = pd.DataFrame(housing.data, columns=housing.feature_names)
df_reg["MedHouseVal"] = housing.target

fig, axes = plt.subplots(3, 3, figsize=(10, 8))
for i, col in enumerate(df_reg.columns):
    ax = axes[i // 3, i % 3]
    ax.hist(df_reg[col], bins=50, edgecolor="k", alpha=0.7, linewidth=0.5)
    ax.set_title(col, fontsize=9)
    ax.tick_params(labelsize=7)
plt.suptitle("Feature and Target Distributions — California Housing", fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.96])
savefig("reg_distributions.pdf")

# ===================================================================
# Figure: Correlation matrix
# ===================================================================
fig, ax = plt.subplots(figsize=(7, 5.5))
corr = df_reg.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax, annot_kws={"size": 7})
ax.set_title("Correlation Matrix — California Housing")
ax.tick_params(labelsize=7)
plt.tight_layout()
savefig("reg_correlation.pdf")

# ===================================================================
# Figure: Predicted vs Actual + Residuals
# ===================================================================
y_pred_te = gbr.predict(X_reg_te_sc)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(y_reg_te, y_pred_te, alpha=0.25, s=6, edgecolors="none")
axes[0].plot([0, 5.5], [0, 5.5], "r--", lw=1.2)
axes[0].set_xlabel("Actual")
axes[0].set_ylabel("Predicted")
axes[0].set_title("Predicted vs. Actual (Test)")

residuals = y_reg_te - y_pred_te
axes[1].hist(residuals, bins=50, edgecolor="k", alpha=0.7, linewidth=0.5)
axes[1].axvline(0, color="r", ls="--", lw=1.2)
axes[1].set_xlabel("Residual")
axes[1].set_title("Residual Distribution (Test)")
plt.tight_layout()
savefig("reg_pred_vs_actual.pdf")

# ===================================================================
# Figure: Staged train vs test MSE
# ===================================================================
train_mse = [mean_squared_error(y_reg_tr, yp) for yp in gbr.staged_predict(X_reg_tr_sc)]
test_mse = [mean_squared_error(y_reg_te, yp) for yp in gbr.staged_predict(X_reg_te_sc)]

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(train_mse, label="Train MSE", lw=1.3)
ax.plot(test_mse, label="Test MSE", lw=1.3)
best_it = np.argmin(test_mse)
ax.axvline(best_it, color="gray", ls="--", alpha=0.5, label=f"Best iter = {best_it}")
ax.set_xlabel("Boosting Iteration")
ax.set_ylabel("MSE")
ax.set_title("Staged Train vs. Test MSE (Regression)")
ax.legend()
plt.tight_layout()
savefig("reg_staged_mse.pdf")

# ===================================================================
# Figure: Loss function comparison
# ===================================================================
loss_res = {}
for lname in ["ls", "lad", "huber"]:
    m = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.1, max_depth=4,
        min_samples_leaf=5, subsample=0.8, loss=lname, random_state=SEED,
    )
    m.fit(X_reg_tr_sc, y_reg_tr)
    yp = m.predict(X_reg_te_sc)
    loss_res[lname.upper()] = {
        "MSE": mean_squared_error(y_reg_te, yp),
        "MAE": mean_absolute_error(y_reg_te, yp),
        "R²": r2_score(y_reg_te, yp),
    }
df_loss = pd.DataFrame(loss_res).T

fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for i, metric in enumerate(["MSE", "MAE", "R²"]):
    axes[i].bar(df_loss.index, df_loss[metric], edgecolor="k", linewidth=0.5)
    axes[i].set_title(metric)
    axes[i].set_ylabel(metric)
    for j, v in enumerate(df_loss[metric]):
        axes[i].text(j, v + 0.002 * max(df_loss[metric]), f"{v:.4f}",
                     ha="center", fontsize=8)
plt.suptitle("Test Performance by Loss Function", fontsize=11)
plt.tight_layout(rect=[0, 0, 1, 0.93])
savefig("reg_loss_comparison.pdf")

# ===================================================================
# Figure: Feature importance
# ===================================================================
importances = gbr.feature_importances()
idx = np.argsort(importances)

fig, ax = plt.subplots(figsize=(6, 4))
ax.barh(np.array(housing.feature_names)[idx], importances[idx], edgecolor="k", linewidth=0.5)
ax.set_xlabel("Relative Importance")
ax.set_title("Feature Importances — GBM Regressor")
plt.tight_layout()
savefig("reg_feature_importance.pdf")

# ===================================================================
# Helper: Sweep functions
# ===================================================================

def sweep_regression(param_name, param_values, base_kw=None):
    if base_kw is None:
        base_kw = dict(
            n_estimators=100, learning_rate=0.1, max_depth=4,
            min_samples_leaf=5, subsample=0.8, loss="ls", random_state=SEED,
        )
    rows = []
    for v in param_values:
        kw = {**base_kw, param_name: v}
        m = GradientBoostingRegressor(**kw)
        m.fit(X_sw_tr, y_sw_tr)
        rows.append({
            param_name: v,
            "Train MSE": mean_squared_error(y_sw_tr, m.predict(X_sw_tr)),
            "Test MSE": mean_squared_error(y_reg_te, m.predict(X_reg_te_sc)),
        })
    return pd.DataFrame(rows)


def sweep_classification(param_name, param_values, X_tr, y_tr, X_te, y_te, base_kw=None):
    if base_kw is None:
        base_kw = dict(
            n_estimators=200, learning_rate=0.1, max_depth=3,
            min_samples_leaf=5, subsample=0.8, random_state=SEED,
        )
    rows = []
    for v in param_values:
        kw = {**base_kw, param_name: v}
        m = GradientBoostingClassifier(**kw)
        m.fit(X_tr, y_tr)
        rows.append({
            param_name: v,
            "Train Acc": accuracy_score(y_tr, m.predict(X_tr)),
            "Test Acc": accuracy_score(y_te, m.predict(X_te)),
        })
    return pd.DataFrame(rows)


def plot_sweep_reg(df, param_name, fname):
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.plot(df[param_name], df["Train MSE"], "o-", ms=4, lw=1.2, label="Train MSE")
    ax.plot(df[param_name], df["Test MSE"], "s-", ms=4, lw=1.2, label="Test MSE")
    best = df.loc[df["Test MSE"].idxmin()]
    ax.axvline(best[param_name], color="gray", ls="--", alpha=0.5)
    ax.set_xlabel(param_name)
    ax.set_ylabel("MSE")
    ax.legend()
    plt.tight_layout()
    savefig(fname)


def plot_sweep_clf(df, param_name, fname):
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.plot(df[param_name], df["Train Acc"], "o-", ms=4, lw=1.2, label="Train Acc")
    ax.plot(df[param_name], df["Test Acc"], "s-", ms=4, lw=1.2, label="Test Acc")
    best = df.loc[df["Test Acc"].idxmax()]
    ax.axvline(best[param_name], color="gray", ls="--", alpha=0.5)
    ax.set_xlabel(param_name)
    ax.set_ylabel("Accuracy")
    ax.legend()
    plt.tight_layout()
    savefig(fname)


# ===================================================================
# Figures: Regression hyperparameter sweeps
# ===================================================================
print("Regression hyperparameter sweeps ...")

df = sweep_regression("n_estimators", [10, 25, 50, 75, 100, 150, 200, 300])
plot_sweep_reg(df, "n_estimators", "hp_reg_n_estimators.pdf")

df = sweep_regression("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5])
plot_sweep_reg(df, "learning_rate", "hp_reg_learning_rate.pdf")

df = sweep_regression("max_depth", [1, 2, 3, 4, 5, 6, 7, 8])
plot_sweep_reg(df, "max_depth", "hp_reg_max_depth.pdf")

df = sweep_regression("subsample", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
plot_sweep_reg(df, "subsample", "hp_reg_subsample.pdf")

df = sweep_regression("min_samples_leaf", [1, 3, 5, 10, 20, 30, 50])
plot_sweep_reg(df, "min_samples_leaf", "hp_reg_min_samples_leaf.pdf")

# LR × n_est interaction
pairs = [(0.5, 50), (0.3, 80), (0.2, 100), (0.1, 200), (0.05, 400), (0.03, 600)]
rows = []
for lr, ne in pairs:
    m = GradientBoostingRegressor(
        n_estimators=ne, learning_rate=lr, max_depth=4,
        min_samples_leaf=5, subsample=0.8, loss="ls", random_state=SEED,
    )
    m.fit(X_sw_tr, y_sw_tr)
    rows.append({"Config": f"ν={lr}, M={ne}", "Test MSE": mean_squared_error(y_reg_te, m.predict(X_reg_te_sc))})
df_pair = pd.DataFrame(rows)

fig, ax = plt.subplots(figsize=(7, 3.5))
bars = ax.bar(df_pair["Config"], df_pair["Test MSE"], edgecolor="k", linewidth=0.5)
ax.set_ylabel("Test MSE")
ax.set_title("Learning Rate × Number of Trees Trade-off")
plt.xticks(rotation=25, ha="right", fontsize=8)
for bar, val in zip(bars, df_pair["Test MSE"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f"{val:.3f}", ha="center", fontsize=7)
plt.tight_layout()
savefig("hp_reg_lr_nest_interaction.pdf")

# ===================================================================
# Figures: Binary classification results
# ===================================================================
print("Classification figures ...")

y_bc_pred = gbc.predict(X_bc_te_sc)
y_bc_proba = gbc.predict_proba(X_bc_te_sc)[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))

cm = confusion_matrix(y_bc_te, y_bc_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=bc.target_names, yticklabels=bc.target_names, ax=axes[0])
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
axes[0].set_title("Confusion Matrix (Binary)")

fpr, tpr, _ = roc_curve(y_bc_te, y_bc_proba)
auc_val = roc_auc_score(y_bc_te, y_bc_proba)
axes[1].plot(fpr, tpr, lw=1.5, label=f"AUC = {auc_val:.3f}")
axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curve (Binary)")
axes[1].legend()
plt.tight_layout()
savefig("clf_binary_cm_roc.pdf")

# Staged accuracy (binary)
tr_acc = [accuracy_score(y_bc_tr, yp) for yp in gbc.staged_predict(X_bc_tr_sc)]
te_acc = [accuracy_score(y_bc_te, yp) for yp in gbc.staged_predict(X_bc_te_sc)]

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(tr_acc, label="Train", lw=1.3)
ax.plot(te_acc, label="Test", lw=1.3)
ax.set_xlabel("Boosting Iteration")
ax.set_ylabel("Accuracy")
ax.set_title("Staged Accuracy — Binary Classification")
ax.legend()
plt.tight_layout()
savefig("clf_binary_staged_acc.pdf")

# ===================================================================
# Figures: Multiclass classification results
# ===================================================================
y_w_pred = gbc_w.predict(X_w_te_sc)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))

cm_w = confusion_matrix(y_w_te, y_w_pred)
sns.heatmap(cm_w, annot=True, fmt="d", cmap="Blues",
            xticklabels=wine.target_names, yticklabels=wine.target_names, ax=axes[0])
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
axes[0].set_title("Confusion Matrix (Multi-class)")

tr_acc_w = [accuracy_score(y_w_tr, yp) for yp in gbc_w.staged_predict(X_w_tr_sc)]
te_acc_w = [accuracy_score(y_w_te, yp) for yp in gbc_w.staged_predict(X_w_te_sc)]
axes[1].plot(tr_acc_w, label="Train", lw=1.3)
axes[1].plot(te_acc_w, label="Test", lw=1.3)
axes[1].set_xlabel("Boosting Iteration")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Staged Accuracy — Multi-class")
axes[1].legend()
plt.tight_layout()
savefig("clf_multi_cm_staged.pdf")

# ===================================================================
# Figures: Classification hyperparameter sweeps
# ===================================================================
print("Classification hyperparameter sweeps ...")

df = sweep_classification("n_estimators", [25, 50, 100, 150, 200, 300, 400],
                          X_bc_tr_sc, y_bc_tr, X_bc_te_sc, y_bc_te)
plot_sweep_clf(df, "n_estimators", "hp_clf_n_estimators.pdf")

df = sweep_classification("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5],
                          X_bc_tr_sc, y_bc_tr, X_bc_te_sc, y_bc_te)
plot_sweep_clf(df, "learning_rate", "hp_clf_learning_rate.pdf")

df = sweep_classification("max_depth", [1, 2, 3, 4, 5, 6, 7, 8],
                          X_bc_tr_sc, y_bc_tr, X_bc_te_sc, y_bc_te)
plot_sweep_clf(df, "max_depth", "hp_clf_max_depth.pdf")

df = sweep_classification("subsample", [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                          X_bc_tr_sc, y_bc_tr, X_bc_te_sc, y_bc_te)
plot_sweep_clf(df, "subsample", "hp_clf_subsample.pdf")

df = sweep_classification("min_samples_leaf", [1, 3, 5, 10, 15, 20, 30],
                          X_bc_tr_sc, y_bc_tr, X_bc_te_sc, y_bc_te)
plot_sweep_clf(df, "min_samples_leaf", "hp_clf_min_samples_leaf.pdf")

# ===================================================================
# Figures: sklearn comparison
# ===================================================================
print("sklearn comparison figures ...")

common = dict(n_estimators=200, learning_rate=0.1, max_depth=4,
              min_samples_leaf=5, subsample=0.8, random_state=SEED)
sk_reg = SKLearnGBR(**common, loss="squared_error")
sk_reg.fit(X_reg_tr_sc, y_reg_tr)
ours_pred = gbr.predict(X_reg_te_sc)
sk_pred = sk_reg.predict(X_reg_te_sc)

fig, ax = plt.subplots(figsize=(5, 4.5))
ax.scatter(ours_pred, sk_pred, alpha=0.25, s=6, edgecolors="none")
lims = [min(ours_pred.min(), sk_pred.min()) - 0.1,
        max(ours_pred.max(), sk_pred.max()) + 0.1]
ax.plot(lims, lims, "r--", lw=1.2)
ax.set_xlabel("Our Predictions")
ax.set_ylabel("sklearn Predictions")
ax.set_title("Prediction Correlation (Regression)")
plt.tight_layout()
savefig("comparison_regression.pdf")

print("\nAll figures generated successfully.")
