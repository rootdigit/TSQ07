# coding: utf-8
"""Custom training objectives for event meta-labeling.

Both objectives operate in RAW SCORE space (the engine hands custom
objectives the raw, pre-sigmoid scores). Pass instances via
``params={"objective": <instance>}`` to :func:`tsq07.train`. Remember that
with a custom objective ``Booster.predict`` returns raw scores: apply
:func:`sigmoid` yourself.
"""

from typing import Optional, Tuple

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


class AsymmetricBinaryLoss:
    """Asymmetrically weighted binary log-loss.

    ``L = -[ y*log(p) + alpha*(1-y)*log(1-p) ]`` with ``p = sigmoid(raw)``.

    ``alpha > 1`` makes confident scores on negative events (false positives:
    acting on an event whose outcome is negative) ``alpha`` times more costly
    than missed positives. This is the smooth, everywhere-twice-differentiable
    replacement for a thresholded piecewise-MSE penalty: the Hessian is
    ``(y + alpha*(1-y)) * p * (1-p) > 0``, so there is no zero-Hessian issue.

    Note: training with ``alpha != 1`` de-calibrates probabilities. Either
    recalibrate on a purged validation set before using probabilities for
    position sizing, or keep ``alpha`` modest and do the heavy lifting with
    an expected-value threshold (see ``validation.ev_threshold_curve``).
    """

    def __init__(self, alpha: float = 3.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = float(alpha)

    def pointwise_loss(self, raw: np.ndarray, y: np.ndarray, weight: Optional[np.ndarray] = None) -> np.ndarray:
        """Per-sample loss values (used for monitoring and gradient checks)."""
        p = np.clip(sigmoid(np.asarray(raw, dtype=np.float64)), 1e-15, 1.0 - 1e-15)
        y = np.asarray(y, dtype=np.float64)
        loss = -(y * np.log(p) + self.alpha * (1.0 - y) * np.log(1.0 - p))
        if weight is not None:
            loss = loss * weight
        return loss

    def __call__(self, preds: np.ndarray, dataset) -> Tuple[np.ndarray, np.ndarray]:
        """Engine hook: return (gradient, hessian) w.r.t. raw scores."""
        y = np.asarray(dataset.get_label(), dtype=np.float64)
        p = sigmoid(np.asarray(preds, dtype=np.float64))
        coef = y + self.alpha * (1.0 - y)
        grad = -y * (1.0 - p) + self.alpha * (1.0 - y) * p
        hess = np.maximum(coef * p * (1.0 - p), 1e-12)
        weight = dataset.get_weight()
        if weight is not None:
            w = np.asarray(weight, dtype=np.float64)
            grad = grad * w
            hess = hess * w
        return grad, hess

    def eval_metric(self, preds: np.ndarray, dataset) -> Tuple[str, float, bool]:
        """``feval``-compatible monitor of the mean asymmetric loss."""
        y = np.asarray(dataset.get_label(), dtype=np.float64)
        value = float(np.mean(self.pointwise_loss(preds, y, dataset.get_weight())))
        return f"asym_logloss@{self.alpha:g}", value, False


class MeanVarianceSurrogate:
    """Decomposable risk-adjusted objective (mean-variance surrogate of Sharpe).

    Position size ``pos = sigmoid(raw)`` in (0, 1); per-event PnL
    ``q_i = pos_i * r_i`` where ``r_i`` is the realized event return
    (R-multiple). The loss

        ``L_i = -q_i + lam * q_i**2``

    maximizes ``E[q] - lam * E[q^2]``, a per-instance mean-variance
    surrogate of the Sharpe objective that needs no batch coupling: unlike
    the true Sharpe ratio, gradients do not depend on other rows, and the
    Gauss-Newton Hessian ``2*lam*r^2*(pos*(1-pos))^2`` is non-negative.

    Intended use: FINE-TUNING on top of a log-loss pre-trained model via
    ``Dataset.set_init_score(base_raw_scores)``, never training from
    scratch. Final position = ``sigmoid(base_raw + finetune_raw)``.
    """

    def __init__(self, returns: np.ndarray, lam: float = 1.0, hessian_floor: float = 1e-6):
        if lam < 0:
            raise ValueError("lam must be >= 0")
        self.returns = np.asarray(returns, dtype=np.float64)
        self.lam = float(lam)
        self.hessian_floor = float(hessian_floor)

    def pointwise_loss(self, raw: np.ndarray, *_args, weight: Optional[np.ndarray] = None) -> np.ndarray:
        pos = sigmoid(np.asarray(raw, dtype=np.float64))
        q = pos * self.returns
        loss = -q + self.lam * q * q
        if weight is not None:
            loss = loss * weight
        return loss

    def __call__(self, preds: np.ndarray, dataset) -> Tuple[np.ndarray, np.ndarray]:
        r = self.returns
        if len(r) != len(preds):
            raise ValueError(f"returns length {len(r)} != preds length {len(preds)}")
        pos = sigmoid(np.asarray(preds, dtype=np.float64))
        dpos = pos * (1.0 - pos)
        # dL/dpos = -r + 2*lam*r^2*pos ; chain rule through the sigmoid
        grad = (-r + 2.0 * self.lam * r * r * pos) * dpos
        # Gauss-Newton approximation keeps the Hessian positive
        hess = np.maximum(2.0 * self.lam * r * r * dpos * dpos, self.hessian_floor)
        weight = dataset.get_weight()
        if weight is not None:
            w = np.asarray(weight, dtype=np.float64)
            grad = grad * w
            hess = hess * w
        return grad, hess


def numerical_gradient_check(objective, raw: np.ndarray, dataset, eps: float = 1e-6) -> Tuple[float, float]:
    """Compare analytic gradient/Hessian against central differences.

    Returns (max_abs_grad_err, max_abs_hess_err) where the Hessian check
    differentiates the analytic gradient (so Gauss-Newton objectives should
    be checked on their gradient only).
    """
    raw = np.asarray(raw, dtype=np.float64)
    grad, _ = objective(raw, dataset)
    y = np.asarray(dataset.get_label(), dtype=np.float64)
    w = dataset.get_weight()
    num_grad = np.empty_like(raw)
    num_hess = np.empty_like(raw)
    for i in range(len(raw)):
        up = raw.copy()
        dn = raw.copy()
        up[i] += eps
        dn[i] -= eps
        lu = objective.pointwise_loss(up, y, weight=w)[i]
        ld = objective.pointwise_loss(dn, y, weight=w)[i]
        num_grad[i] = (lu - ld) / (2.0 * eps)
        gu, _ = objective(up, dataset)
        gd, _ = objective(dn, dataset)
        num_hess[i] = (gu[i] - gd[i]) / (2.0 * eps)
    _, hess = objective(raw, dataset)
    return float(np.max(np.abs(grad - num_grad))), float(np.max(np.abs(hess - num_hess)))
