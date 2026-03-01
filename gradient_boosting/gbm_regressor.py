"""
Algorithm 10.3  —  Gradient Tree Boosting for Regression
(Hastie, Tibshirani, Friedman — *The Elements of Statistical Learning*)

Algorithm
---------
1. Initialise  f₀(x) = argmin_γ Σ L(yᵢ, γ)
2. For m = 1 … M:
   (a) rᵢₘ = −[∂L(yᵢ, f(xᵢ)) / ∂f(xᵢ)]_{f=f_{m−1}}   (pseudo-residuals)
   (b) Fit a regression tree to {rᵢₘ} → terminal regions R_{jm}
   (c) γ_{jm} = argmin_γ  Σ_{xᵢ∈R_{jm}} L(yᵢ, f_{m−1}(xᵢ)+γ)
   (d) f_m(x) = f_{m−1}(x) + ν · Σ_j γ_{jm} 𝟙(x ∈ R_{jm})
3. Output  f̂(x) = f_M(x)

Supported loss functions: 'ls' (L2), 'lad' (L1), 'huber'.
"""

import numpy as np

from .decision_tree import DecisionTreeRegressor
from .losses import (
    LeastSquaresLoss,
    LeastAbsoluteDeviationLoss,
    HuberLoss,
)


_LOSS_MAP = {
    "ls": LeastSquaresLoss,
    "lad": LeastAbsoluteDeviationLoss,
    "huber": HuberLoss,
}


class GradientBoostingRegressor:
    """
    Gradient Boosted Regression Trees (Algorithm 10.3, ESL).

    Parameters
    ----------
    n_estimators : int
        Number of boosting rounds (M).
    learning_rate : float
        Shrinkage parameter (ν).  Smaller values need more trees but
        tend to generalise better.
    max_depth : int
        Maximum depth of each regression tree.
    min_samples_split : int
        Minimum samples to split an internal node.
    min_samples_leaf : int
        Minimum samples in each leaf.
    subsample : float in (0, 1]
        Fraction of training rows sampled per iteration
        (stochastic gradient boosting when < 1).
    loss : str
        Loss function — 'ls', 'lad', or 'huber'.
    max_features : int, float, or None
        Features to consider per split (see DecisionTreeRegressor).
    huber_alpha : float
        Quantile for Huber loss δ.  Ignored for other losses.
    random_state : int or None
        Seed for reproducibility.
    """

    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
        subsample=1.0,
        loss="ls",
        max_features=None,
        huber_alpha=0.9,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.loss_name = loss
        self.max_features = max_features
        self.huber_alpha = huber_alpha
        self.random_state = random_state

        self.trees_ = []
        self.f0_ = None
        self.train_loss_ = []
        self.loss_fn_ = None

    # ------------------------------------------------------------------
    # Fitting (Algorithm 10.3)
    # ------------------------------------------------------------------

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rng = np.random.RandomState(self.random_state)

        self.loss_fn_ = self._make_loss()
        n = len(y)

        # Step 1 — initial constant model
        self.f0_ = self.loss_fn_.initial_estimate(y)
        f = np.full(n, self.f0_)

        self.trees_ = []
        self.train_loss_ = []

        for _ in range(self.n_estimators):
            self.train_loss_.append(float(self.loss_fn_(y, f)))

            # Step 2a — pseudo-residuals
            residuals = self.loss_fn_.negative_gradient(y, f)

            # Stochastic subsampling
            if self.subsample < 1.0:
                k = max(1, int(n * self.subsample))
                bag = rng.choice(n, k, replace=False)
            else:
                bag = np.arange(n)

            # Step 2b — fit tree to pseudo-residuals
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
            )
            tree.fit(X[bag], residuals[bag])

            # Step 2c — line-search optimal γ per leaf
            leaf_ids = tree.apply(X)
            unique_leaves = np.unique(leaf_ids)
            gamma = {}
            for lid in unique_leaves:
                mask = leaf_ids == lid
                gamma[lid] = self.loss_fn_.optimal_terminal_value(
                    y, f, np.where(mask)[0]
                )
            tree.update_leaf_values(gamma)

            # Step 2d — update model
            f += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)

        self.train_loss_.append(float(self.loss_fn_(y, f)))
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        f = np.full(X.shape[0], self.f0_)
        for tree in self.trees_:
            f += self.learning_rate * tree.predict(X)
        return f

    def staged_predict(self, X):
        """Yield predictions after each boosting round."""
        X = np.asarray(X, dtype=np.float64)
        f = np.full(X.shape[0], self.f0_)
        for tree in self.trees_:
            f = f + self.learning_rate * tree.predict(X)
            yield f.copy()

    # ------------------------------------------------------------------
    # Feature importance (aggregated over all trees)
    # ------------------------------------------------------------------

    def feature_importances(self):
        total = np.zeros(self.trees_[0].n_features_)
        for tree in self.trees_:
            total += tree.feature_importances()
        s = total.sum()
        return total / s if s > 0 else total

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _make_loss(self):
        if self.loss_name == "huber":
            return HuberLoss(alpha=self.huber_alpha)
        cls = _LOSS_MAP.get(self.loss_name)
        if cls is None:
            raise ValueError(
                f"Unknown loss '{self.loss_name}'. Choose from {list(_LOSS_MAP)}"
            )
        return cls()
