"""
Algorithm 10.4  —  Gradient Tree Boosting for Classification
(Hastie, Tibshirani, Friedman — *The Elements of Statistical Learning*)

Binary case (K = 2)
-------------------
Uses a single set of trees with binomial deviance (logistic loss).
f(x) models the log-odds;  p(x) = σ(f(x)).

Terminal-node update (Newton–Raphson one-step):
    γ_j = Σ rᵢ / Σ pᵢ(1−pᵢ)       i ∈ R_j
    rᵢ  = yᵢ − pᵢ

Multi-class case (K ≥ 3)
-------------------------
Maintains K score functions  F_k(x),  k = 1…K.
p_k(x) = exp(F_k) / Σ_l exp(F_l)   (softmax).

Terminal-node update for class k:
    γ_{jk} = (K−1)/K · Σ r_{ik} / Σ |r_{ik}|(1−|r_{ik}|)
    r_{ik} = y_{ik} − p_k(xᵢ)
"""

import numpy as np

from .decision_tree import DecisionTreeRegressor
from .losses import BinomialDevianceLoss, MultinomialDevianceLoss, _sigmoid, _softmax


class GradientBoostingClassifier:
    """
    Gradient Boosted Classification Trees (Algorithm 10.4, ESL).

    Automatically dispatches to binary or multi-class logic based on
    the number of unique labels seen during fit().

    Parameters
    ----------
    n_estimators : int
        Number of boosting rounds.
    learning_rate : float
        Shrinkage factor (ν).
    max_depth : int
        Max depth of each tree.
    min_samples_split : int
        Min samples to create a split.
    min_samples_leaf : int
        Min samples per leaf.
    subsample : float in (0, 1]
        Row subsampling fraction per iteration.
    max_features : int, float, or None
        Feature subsampling per split.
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
        max_features=None,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_features = max_features
        self.random_state = random_state

        self.classes_ = None
        self.n_classes_ = None
        self.trees_ = []
        self.train_loss_ = []
        self.f0_ = None

    # ==================================================================
    # Public API
    # ==================================================================

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)

        if self.n_classes_ < 2:
            raise ValueError("Need at least 2 classes.")

        if self.n_classes_ == 2:
            return self._fit_binary(X, y)
        return self._fit_multiclass(X, y)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.n_classes_ == 2:
            return self._predict_proba_binary(X)
        return self._predict_proba_multi(X)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def staged_predict(self, X):
        """Yield hard predictions after each boosting round."""
        X = np.asarray(X, dtype=np.float64)
        if self.n_classes_ == 2:
            yield from self._staged_binary(X)
        else:
            yield from self._staged_multi(X)

    def staged_predict_proba(self, X):
        """Yield probability predictions after each boosting round."""
        X = np.asarray(X, dtype=np.float64)
        if self.n_classes_ == 2:
            yield from self._staged_proba_binary(X)
        else:
            yield from self._staged_proba_multi(X)

    def feature_importances(self):
        if self.n_classes_ == 2:
            total = np.zeros(self.trees_[0].n_features_)
            for t in self.trees_:
                total += t.feature_importances()
        else:
            nf = self.trees_multi_[0][0].n_features_
            total = np.zeros(nf)
            for round_trees in self.trees_multi_:
                for t in round_trees:
                    total += t.feature_importances()
        s = total.sum()
        return total / s if s > 0 else total

    # ==================================================================
    # Binary classification
    # ==================================================================

    def _fit_binary(self, X, y):
        loss = BinomialDevianceLoss()
        rng = np.random.RandomState(self.random_state)
        y_enc = (y == self.classes_[1]).astype(np.float64)
        n = len(y_enc)

        self.f0_ = loss.initial_estimate(y_enc)
        f = np.full(n, self.f0_)

        self.trees_ = []
        self.train_loss_ = []

        for _ in range(self.n_estimators):
            self.train_loss_.append(float(loss(y_enc, f)))

            p = _sigmoid(f)
            residuals = y_enc - p

            bag = self._subsample(n, rng)

            tree = self._make_tree()
            tree.fit(X[bag], residuals[bag])

            # Newton–Raphson optimal leaf values
            leaf_ids = tree.apply(X)
            new_vals = {}
            for lid in np.unique(leaf_ids):
                idx = np.where(leaf_ids == lid)[0]
                r = residuals[idx]
                p_leaf = p[idx]
                denom = np.sum(p_leaf * (1 - p_leaf))
                new_vals[lid] = np.sum(r) / denom if denom > 1e-12 else 0.0
            tree.update_leaf_values(new_vals)

            f += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)

        self.train_loss_.append(float(loss(y_enc, f)))
        self._loss_binary = loss
        return self

    def _predict_proba_binary(self, X):
        f = np.full(X.shape[0], self.f0_)
        for t in self.trees_:
            f += self.learning_rate * t.predict(X)
        p = _sigmoid(f)
        return np.column_stack([1 - p, p])

    def _staged_binary(self, X):
        f = np.full(X.shape[0], self.f0_)
        for t in self.trees_:
            f = f + self.learning_rate * t.predict(X)
            p = _sigmoid(f)
            yield self.classes_[(p >= 0.5).astype(int)]

    def _staged_proba_binary(self, X):
        f = np.full(X.shape[0], self.f0_)
        for t in self.trees_:
            f = f + self.learning_rate * t.predict(X)
            p = _sigmoid(f)
            yield np.column_stack([1 - p, p])

    # ==================================================================
    # Multi-class classification (Algorithm 10.4)
    # ==================================================================

    def _fit_multiclass(self, X, y):
        loss = MultinomialDevianceLoss()
        rng = np.random.RandomState(self.random_state)
        n = len(y)
        K = self.n_classes_

        # One-hot encode
        Y = np.zeros((n, K))
        for k, cls in enumerate(self.classes_):
            Y[:, k] = (y == cls).astype(np.float64)

        # Initialise with log-prior
        self.f0_multi_ = loss.initial_estimate(Y)
        F = np.tile(self.f0_multi_, (n, 1))

        self.trees_multi_ = []
        self.train_loss_ = []

        for _ in range(self.n_estimators):
            P = _softmax(F)
            self.train_loss_.append(float(loss(Y, F)))

            round_trees = []
            for k in range(K):
                r_k = Y[:, k] - P[:, k]

                bag = self._subsample(n, rng)

                tree = self._make_tree()
                tree.fit(X[bag], r_k[bag])

                leaf_ids = tree.apply(X)
                new_vals = {}
                for lid in np.unique(leaf_ids):
                    idx = np.where(leaf_ids == lid)[0]
                    new_vals[lid] = loss.optimal_terminal_value(r_k, K, idx)
                tree.update_leaf_values(new_vals)

                F[:, k] += self.learning_rate * tree.predict(X)
                round_trees.append(tree)

            self.trees_multi_.append(round_trees)

        P = _softmax(F)
        self.train_loss_.append(float(loss(Y, F)))
        self._loss_multi = loss
        return self

    def _predict_proba_multi(self, X):
        n = X.shape[0]
        F = np.tile(self.f0_multi_, (n, 1))
        for round_trees in self.trees_multi_:
            for k, t in enumerate(round_trees):
                F[:, k] += self.learning_rate * t.predict(X)
        return _softmax(F)

    def _staged_multi(self, X):
        n = X.shape[0]
        F = np.tile(self.f0_multi_, (n, 1))
        for round_trees in self.trees_multi_:
            for k, t in enumerate(round_trees):
                F[:, k] += self.learning_rate * t.predict(X)
            yield self.classes_[np.argmax(_softmax(F), axis=1)]

    def _staged_proba_multi(self, X):
        n = X.shape[0]
        F = np.tile(self.f0_multi_, (n, 1))
        for round_trees in self.trees_multi_:
            for k, t in enumerate(round_trees):
                F[:, k] += self.learning_rate * t.predict(X)
            yield _softmax(F).copy()

    # ==================================================================
    # Helpers
    # ==================================================================

    def _subsample(self, n, rng):
        if self.subsample < 1.0:
            k = max(1, int(n * self.subsample))
            return rng.choice(n, k, replace=False)
        return np.arange(n)

    def _make_tree(self):
        return DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
        )
