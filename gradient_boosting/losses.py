"""
Loss functions for Gradient Boosted Trees.

Each loss provides:
  - __call__(y, f)           : compute the mean loss
  - negative_gradient(y, f)  : pseudo-residuals  (−∂L/∂f)
  - initial_estimate(y)      : f₀ = argmin_γ Σ L(yᵢ, γ)
  - optimal_terminal_value(y, f, idx) : γ_jm for one leaf region

Regression losses:
  - LeastSquaresLoss       (L2)
  - LeastAbsoluteDeviationLoss (L1)
  - HuberLoss              (robust, tunable δ)

Classification losses:
  - BinomialDevianceLoss   (binary, y ∈ {0, 1})
  - MultinomialDevianceLoss (K-class, one-hot y)
"""

import numpy as np
from abc import ABC, abstractmethod


# ======================================================================
# Abstract base
# ======================================================================


class Loss(ABC):
    @abstractmethod
    def __call__(self, y, f):
        ...

    @abstractmethod
    def negative_gradient(self, y, f):
        ...

    @abstractmethod
    def initial_estimate(self, y):
        ...

    @abstractmethod
    def optimal_terminal_value(self, y, f, indices):
        ...


# ======================================================================
# Regression losses
# ======================================================================


class LeastSquaresLoss(Loss):
    """½·(y − f)²   — standard squared-error loss."""

    def __call__(self, y, f):
        return 0.5 * np.mean((y - f) ** 2)

    def negative_gradient(self, y, f):
        return y - f

    def initial_estimate(self, y):
        return np.mean(y)

    def optimal_terminal_value(self, y, f, indices):
        return np.mean(y[indices] - f[indices])


class LeastAbsoluteDeviationLoss(Loss):
    """|y − f|   — median regression (L1)."""

    def __call__(self, y, f):
        return np.mean(np.abs(y - f))

    def negative_gradient(self, y, f):
        return np.sign(y - f)

    def initial_estimate(self, y):
        return np.median(y)

    def optimal_terminal_value(self, y, f, indices):
        return np.median(y[indices] - f[indices])


class HuberLoss(Loss):
    """
    Huber loss — quadratic for small residuals, linear for large ones.

    The transition point δ is set to the α-quantile of |rᵢ| at each
    boosting iteration (ESL §10.10.2).

    Parameters
    ----------
    alpha : float in (0, 1)
        Quantile used to set δ.  Default 0.9.
    """

    def __init__(self, alpha=0.9):
        self.alpha = alpha
        self.delta = None

    def __call__(self, y, f):
        r = np.abs(y - f)
        if self.delta is None:
            self.delta = np.quantile(r, self.alpha)
        d = self.delta
        return np.mean(np.where(r <= d, 0.5 * r ** 2, d * (r - d / 2)))

    def negative_gradient(self, y, f):
        r = y - f
        abs_r = np.abs(r)
        self.delta = np.quantile(abs_r, self.alpha)
        d = self.delta
        return np.where(abs_r <= d, r, d * np.sign(r))

    def initial_estimate(self, y):
        return np.median(y)

    def optimal_terminal_value(self, y, f, indices):
        r = y[indices] - f[indices]
        med = np.median(r)
        # ESL eq. 10.23: median + mean of clipped deviations from the median
        return med + np.mean(
            np.sign(r - med) * np.minimum(np.abs(r - med), self.delta)
        )


# ======================================================================
# Classification losses
# ======================================================================


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _softmax(F):
    """Row-wise softmax of (n, K) array."""
    e = np.exp(F - F.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class BinomialDevianceLoss(Loss):
    """
    Negative binomial log-likelihood (logistic loss).

    y ∈ {0, 1},  f is the log-odds.

    L = −[ y·f − log(1 + eᶠ) ]
    −∂L/∂f = y − σ(f)

    Optimal terminal node value (Newton–Raphson single step):
        γ_j = Σ rᵢ / Σ pᵢ(1−pᵢ)     for i ∈ R_j
    where rᵢ = yᵢ − pᵢ,  pᵢ = σ(f(xᵢ)).
    """

    def __call__(self, y, f):
        return -np.mean(y * f - np.logaddexp(0, f))

    def negative_gradient(self, y, f):
        return y - _sigmoid(f)

    def initial_estimate(self, y):
        p = np.clip(np.mean(y), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def optimal_terminal_value(self, y, f, indices):
        p = _sigmoid(f[indices])
        r = y[indices] - p
        denom = np.sum(p * (1 - p))
        if denom < 1e-12:
            return 0.0
        return np.sum(r) / denom


class MultinomialDevianceLoss:
    """
    Multinomial deviance for K-class classification (Algorithm 10.4, ESL).

    Y is (n, K) one-hot;  F is (n, K) log-odds-like scores.

    Optimal terminal value for class k in region j:
        γ_jk = (K−1)/K · Σ r_ik / Σ |r_ik|·(1−|r_ik|)
    where r_ik = Y_ik − p_k(xᵢ).
    """

    def __call__(self, Y, F):
        P = _softmax(F)
        return -np.mean(np.sum(Y * np.log(np.clip(P, 1e-12, None)), axis=1))

    def negative_gradient_k(self, Y_k, P_k):
        return Y_k - P_k

    def initial_estimate(self, Y):
        priors = np.clip(Y.mean(axis=0), 1e-6, 1 - 1e-6)
        return np.log(priors)

    def optimal_terminal_value(self, r_k, n_classes, indices):
        r = r_k[indices]
        abs_r = np.abs(r)
        denom = np.sum(abs_r * (1 - abs_r))
        if denom < 1e-12:
            return 0.0
        return (n_classes - 1) / n_classes * np.sum(r) / denom

    @staticmethod
    def softmax(F):
        return _softmax(F)
