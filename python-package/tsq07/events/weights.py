# coding: utf-8
"""Instance weighting: event uniqueness, causal volatility regimes, class balance."""

from typing import Optional

import numpy as np


def average_uniqueness(trigger_idx: np.ndarray, exit_idx: np.ndarray, n_bars: int) -> np.ndarray:
    """Average-uniqueness weights for overlapping events.

    Concurrency ``c[t]`` counts events whose [trigger, exit] window covers
    bar ``t``; an event's weight is the mean of ``1 / c[t]`` over its own
    lifespan. Two fully overlapping events get 0.5 each; a lone event gets
    1.0. Down-weights serially-correlated labels so purged CV stops
    overstating the effective sample size.
    """
    trigger_idx = np.asarray(trigger_idx, dtype=np.int64)
    exit_idx = np.asarray(exit_idx, dtype=np.int64)
    conc = np.zeros(n_bars + 1, dtype=np.float64)
    for t0, t1 in zip(trigger_idx, exit_idx):
        conc[t0 : t1 + 1] += 1.0
    uniq = np.empty(len(trigger_idx))
    for i, (t0, t1) in enumerate(zip(trigger_idx, exit_idx)):
        uniq[i] = float(np.mean(1.0 / conc[t0 : t1 + 1]))
    return uniq


def ewma_regime_weights(
    bar_returns: np.ndarray,
    trigger_idx: np.ndarray,
    lam: float = 0.94,
    power: float = 1.0,
    clip: tuple = (0.2, 3.0),
) -> np.ndarray:
    """Causal volatility-regime weights (Modification 6, GARCH-lite).

    A RiskMetrics EWMA variance (an IGARCH(1,1) special case) is computed
    strictly causally; the weight for an event triggered at bar ``t`` uses
    only the volatility state at ``t-1`` and the EXPANDING median of
    volatility up to ``t-1`` as its reference - nothing after the trigger
    can change the weight. Weight = ``(ref_vol / vol)**power``: jumpy
    periods train less, calm structural periods train more. Swap in a
    fitted GARCH(1,1)/Hawkes state series here later - fit it on EXPANDING
    windows only, for the same reason.
    """
    r = np.asarray(bar_returns, dtype=np.float64)
    n = len(r)
    warmup = min(20, max(n - 1, 1))
    var = np.empty(n)
    var[0] = np.var(r[: max(warmup, 2)]) if n >= 2 else 1.0
    for t in range(1, n):
        var[t] = lam * var[t - 1] + (1.0 - lam) * r[t] * r[t]
    vol = np.sqrt(np.maximum(var, 1e-18))
    idx = np.clip(np.asarray(trigger_idx, dtype=np.int64) - 1, 0, n - 1)
    w = np.empty(len(idx))
    for i, t in enumerate(idx):
        ref = np.median(vol[: max(int(t), warmup)])  # causal expanding reference
        w[i] = (ref / max(vol[t], 1e-12)) ** power
    return np.clip(w, clip[0], clip[1])


def class_balance_weights(y: np.ndarray) -> np.ndarray:
    """Inverse-frequency class weights (mean 1.0 overall)."""
    y = np.asarray(y)
    n = len(y)
    n_pos = max(int(y.sum()), 1)
    n_neg = max(n - n_pos, 1)
    w = np.where(y > 0, n / (2.0 * n_pos), n / (2.0 * n_neg))
    return w


def time_decay_weights(event_times: np.ndarray, halflife: float) -> np.ndarray:
    """Exponential recency weights: ``w = 0.5 ** ((t_max - t) / halflife)``.

    ``event_times`` and ``halflife`` share whatever unit you choose (bars,
    seconds, days). The newest event gets weight 1.0; an event one halflife
    older gets 0.5. Causal by construction - weights depend only on times.
    """
    t = np.asarray(event_times, dtype=np.float64)
    if halflife <= 0:
        raise ValueError("halflife must be positive")
    return np.power(0.5, (t.max() - t) / halflife)


def combine_weights(*weight_arrays: Optional[np.ndarray], normalize: bool = True) -> np.ndarray:
    """Multiply weight vectors elementwise; optionally rescale to mean 1.0.

    Remember that sample weights scale gradients AND Hessians, so retune
    ``min_sum_hessian_in_leaf`` after large weighting changes.
    """
    arrays = [np.asarray(w, dtype=np.float64) for w in weight_arrays if w is not None]
    if not arrays:
        raise ValueError("no weight arrays given")
    out = arrays[0].copy()
    for a in arrays[1:]:
        out *= a
    if normalize:
        out /= out.mean()
    return out
