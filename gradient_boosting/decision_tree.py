"""
CART Regression Tree — implemented from scratch.

This serves as the base learner for the Gradient Boosted Trees algorithms
(Algorithms 10.3 and 10.4 from Hastie, Tibshirani, Friedman — ESL).

The tree uses greedy recursive binary splitting to minimize the sum of
squared residuals within each partition. It supports:
  - max_depth, min_samples_split, min_samples_leaf as regularization
  - max_features for random feature subspace (used in stochastic boosting)
  - Leaf value updates (required by the gradient boosting outer loop to
    replace initial mean-of-residuals with the line-search optimal γ_jm)
"""

import numpy as np


class Node:
    """A node in the decision tree (internal or leaf)."""

    __slots__ = [
        "feature_idx",
        "threshold",
        "left",
        "right",
        "value",
        "leaf_id",
        "n_samples",
    ]

    def __init__(
        self,
        feature_idx=None,
        threshold=None,
        left=None,
        right=None,
        value=None,
        leaf_id=None,
        n_samples=0,
    ):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.leaf_id = leaf_id
        self.n_samples = n_samples

    def is_leaf(self):
        return self.value is not None


class DecisionTreeRegressor:
    """
    Minimal CART regression tree built from scratch.

    Parameters
    ----------
    max_depth : int
        Maximum depth of the tree.
    min_samples_split : int
        Minimum number of samples required to split an internal node.
    min_samples_leaf : int
        Minimum number of samples required in each leaf.
    max_features : int, float, or None
        Number of features to consider for each split.
        - int: exact count
        - float in (0, 1]: fraction of total features
        - None: use all features
    """

    def __init__(
        self, max_depth=3, min_samples_split=2, min_samples_leaf=1, max_features=None
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.root = None
        self.n_features_ = None
        self.max_features_ = None
        self._leaf_counter = 0

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, X, y):
        """Build the regression tree on training data (X, y)."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        self.n_features_ = X.shape[1]
        self.max_features_ = self._resolve_max_features()
        self._leaf_counter = 0

        indices = np.arange(len(y))
        self.root = self._build(X, y, indices, depth=0)
        return self

    def _resolve_max_features(self):
        mf = self.max_features
        if mf is None:
            return self.n_features_
        if isinstance(mf, float):
            return max(1, int(mf * self.n_features_))
        return min(int(mf), self.n_features_)

    def _build(self, X, y, indices, depth):
        n = len(indices)
        node_value = np.mean(y[indices])

        if (
            depth >= self.max_depth
            or n < self.min_samples_split
            or n < 2 * self.min_samples_leaf
            or np.ptp(y[indices]) < 1e-12
        ):
            return self._make_leaf(node_value, n)

        feat, thresh, gain = self._best_split(X, y, indices)

        if feat is None:
            return self._make_leaf(node_value, n)

        left_mask = X[indices, feat] <= thresh
        left_idx = indices[left_mask]
        right_idx = indices[~left_mask]

        if len(left_idx) < self.min_samples_leaf or len(right_idx) < self.min_samples_leaf:
            return self._make_leaf(node_value, n)

        return Node(
            feature_idx=feat,
            threshold=thresh,
            left=self._build(X, y, left_idx, depth + 1),
            right=self._build(X, y, right_idx, depth + 1),
            n_samples=n,
        )

    def _make_leaf(self, value, n_samples):
        leaf_id = self._leaf_counter
        self._leaf_counter += 1
        return Node(value=value, leaf_id=leaf_id, n_samples=n_samples)

    # ------------------------------------------------------------------
    # Finding the best binary split (greedy, variance-reduction)
    # ------------------------------------------------------------------

    def _best_split(self, X, y, indices):
        n = len(indices)
        best_gain = -np.inf
        best_feat = None
        best_thresh = None

        features = self._sample_features()

        parent_sum = np.sum(y[indices])
        parent_sq = np.sum(y[indices] ** 2)
        parent_var = parent_sq - parent_sum ** 2 / n

        for feat in features:
            vals = X[indices, feat]
            order = np.argsort(vals)
            sorted_vals = vals[order]
            sorted_y = y[indices[order]]

            # Cumulative sums for efficient split evaluation
            cum_sum = np.cumsum(sorted_y)
            cum_sq = np.cumsum(sorted_y ** 2)

            # Only consider splits between distinct values
            valid = np.where(np.diff(sorted_vals) > 1e-12)[0]
            if len(valid) == 0:
                continue

            for pos in valid:
                nl = pos + 1
                nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue

                left_sum = cum_sum[pos]
                right_sum = parent_sum - left_sum
                left_sq = cum_sq[pos]
                right_sq = parent_sq - left_sq

                gain = parent_var - (left_sq - left_sum ** 2 / nl) - (right_sq - right_sum ** 2 / nr)

                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = 0.5 * (sorted_vals[pos] + sorted_vals[pos + 1])

        if best_gain <= 0:
            return None, None, None
        return best_feat, best_thresh, best_gain

    def _sample_features(self):
        if self.max_features_ >= self.n_features_:
            return np.arange(self.n_features_)
        return np.random.choice(self.n_features_, self.max_features_, replace=False)

    # ------------------------------------------------------------------
    # Prediction & leaf assignment
    # ------------------------------------------------------------------

    def predict(self, X):
        """Return predicted values for each row of X."""
        X = np.asarray(X, dtype=np.float64)
        return np.array([self._traverse(self.root, x) for x in X])

    def apply(self, X):
        """Return the leaf_id for each row of X."""
        X = np.asarray(X, dtype=np.float64)
        return np.array([self._traverse_id(self.root, x) for x in X], dtype=np.intp)

    @staticmethod
    def _traverse(node, x):
        while not node.is_leaf():
            node = node.left if x[node.feature_idx] <= node.threshold else node.right
        return node.value

    @staticmethod
    def _traverse_id(node, x):
        while not node.is_leaf():
            node = node.left if x[node.feature_idx] <= node.threshold else node.right
        return node.leaf_id

    # ------------------------------------------------------------------
    # Leaf-value updates (needed by the boosting outer loop)
    # ------------------------------------------------------------------

    def update_leaf_values(self, new_values):
        """
        Replace leaf values in-place.

        Parameters
        ----------
        new_values : dict
            Mapping  leaf_id -> new scalar value.
        """
        self._update(self.root, new_values)

    def _update(self, node, new_values):
        if node.is_leaf():
            if node.leaf_id in new_values:
                node.value = new_values[node.leaf_id]
            return
        self._update(node.left, new_values)
        self._update(node.right, new_values)

    # ------------------------------------------------------------------
    # Feature importance (impurity-based)
    # ------------------------------------------------------------------

    def feature_importances(self):
        """Compute normalised feature importances (variance reduction)."""
        importances = np.zeros(self.n_features_)
        self._accumulate_importance(self.root, importances)
        total = importances.sum()
        if total > 0:
            importances /= total
        return importances

    def _accumulate_importance(self, node, importances):
        if node.is_leaf():
            return
        importances[node.feature_idx] += node.n_samples
        self._accumulate_importance(node.left, importances)
        self._accumulate_importance(node.right, importances)
