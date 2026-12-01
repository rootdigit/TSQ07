# coding: utf-8
"""Prediction uncertainty and probability calibration.

Three tools that turn raw model scores into decision-grade quantities:

- ``virtual_ensemble_predict``: epistemic-uncertainty proxy from the
  disagreement between staged sub-ensembles of one trained booster - no
  retraining needed.
- ``platt_calibrate`` / ``apply_platt``: two-parameter logistic recalibration
  of raw scores into honest probabilities (fit on held-out data only).
- ``precision_guaranteed_threshold``: the smallest PASS threshold whose
  precision is guaranteed at a chosen confidence level via exact binomial
  (Clopper-Pearson) lower bounds, corrected for the search over
  thresholds - a promise, not a point estimate.
"""

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.stats import beta as _beta

from .objectives import sigmoid


def virtual_ensemble_predict(
    booster,
    X: np.ndarray,
    n_slices: int = 8,
    start_fraction: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Mean and spread of predictions across staged sub-ensembles.

    The booster's first ``start_fraction`` of iterations is treated as the
    common core; ``n_slices`` checkpoints between there and the full model
    each produce a prediction. Their mean is a smoothed estimate and their
    standard deviation is an epistemic-uncertainty proxy: regions where late
    boosting keeps revising the answer are regions the model is unsure about.

    Returns ``{"mean": ..., "std": ..., "iterations": [...]}``.
    """
    total_iter = booster.current_iteration()
    if total_iter < 2:
        raise ValueError("booster needs at least 2 iterations")
    start = max(1, int(np.floor(start_fraction * total_iter)))
    ks = np.unique(np.linspace(start, total_iter, num=min(n_slices, total_iter - start + 1),
                               dtype=int))
    preds = np.stack([booster.predict(X, num_iteration=int(k)) for k in ks])
    return {"mean": preds.mean(axis=0), "std": preds.std(axis=0),
            "iterations": ks.astype(int)}


def platt_calibrate(raw_scores: np.ndarray, y: np.ndarray, max_iter: int = 100,
                    tol: float = 1e-10) -> Tuple[float, float]:
    """Fit ``p = sigmoid(a * raw + b)`` by Newton iterations on the log-loss.

    Fit ONLY on data the model did not train on (a purged validation slice),
    then transform live scores with :func:`apply_platt`. Use whenever raw
    outputs are systematically over- or under-confident - e.g. after training
    with an asymmetric objective.
    """
    s_raw = np.asarray(raw_scores, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    # standardize internally so the Newton iteration starts in a sane regime
    mu, sd = float(s_raw.mean()), float(max(s_raw.std(), 1e-12))
    s = (s_raw - mu) / sd

    def loss(a_, b_):
        p_ = np.clip(sigmoid(a_ * s + b_), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(t * np.log(p_) + (1.0 - t) * np.log(1.0 - p_)))

    a, b = 1.0, 0.0
    cur = loss(a, b)
    for _ in range(max_iter):
        p = sigmoid(a * s + b)
        g = p - t
        w = np.maximum(p * (1.0 - p), 1e-12)
        g_a, g_b = float(np.dot(g, s)), float(g.sum())
        h_aa = float(np.dot(w, s * s)) + 1e-9
        h_ab = float(np.dot(w, s))
        h_bb = float(w.sum()) + 1e-9
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-18:
            break
        da = (g_a * h_bb - g_b * h_ab) / det
        db = (g_b * h_aa - g_a * h_ab) / det
        # backtracking line search keeps Newton from overshooting saturation
        step = 1.0
        for _bt in range(25):
            cand = loss(a - step * da, b - step * db)
            if cand <= cur:
                break
            step *= 0.5
        else:
            break
        a, b = a - step * da, b - step * db
        if cur - cand < tol:
            cur = cand
            break
        cur = cand
    # map back to the raw-score scale
    return float(a / sd), float(b - a * mu / sd)


def apply_platt(raw_scores: np.ndarray, a: float, b: float) -> np.ndarray:
    """Transform raw scores with fitted calibration parameters."""
    return sigmoid(a * np.asarray(raw_scores, dtype=np.float64) + b)


def precision_guaranteed_threshold(
    prob: np.ndarray,
    y: np.ndarray,
    target_precision: float,
    confidence: float = 0.9,
    min_taken: int = 20,
    *,
    n_candidates: int = 20,
) -> Optional[Dict[str, float]]:
    """Smallest threshold whose PASS precision is guaranteed, not estimated.

    Works on a CALIBRATION set (never training data). Up to ``n_candidates``
    thresholds are fixed in advance from the scores alone, evenly spaced in
    the number of events taken, from ``min_taken`` up to all of them. Each
    gets an exact binomial (Clopper-Pearson) lower bound on its precision at
    confidence ``1 - (1 - confidence) / n_candidates`` (Bonferroni), and the
    lowest threshold whose bound reaches ``target_precision`` is returned.
    Because of the correction, the chance of returning a threshold whose
    true precision is below the target is at most ``1 - confidence``.
    Without it, picking the best of many thresholds breaks the promise.

    The guarantee assumes future events resemble the calibration events
    (exchangeability); under regime change, recalibrate on recent data.

    Returns ``None`` when no threshold qualifies - which is itself the
    honest answer. Result: ``{"tau", "taken", "successes",
    "precision_lower_bound"}``.
    """
    prob = np.asarray(prob, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if n_candidates < 1:
        raise ValueError("n_candidates must be >= 1")
    n_total = len(y)
    min_taken = max(int(min_taken), 1)
    if n_total < min_taken:
        return None
    order = np.argsort(prob, kind="stable")[::-1]
    p_sorted = prob[order]
    successes = np.cumsum(y[order])
    # A threshold tau takes every event with prob >= tau, so with tied scores
    # only the last position of each tie group is a usable cut.
    cuts = np.flatnonzero(np.r_[p_sorted[1:] < p_sorted[:-1], True])
    cuts = cuts[cuts >= min_taken - 1]
    if len(cuts) == 0:
        return None
    # candidate counts depend only on n_total and min_taken; each is snapped
    # to the first usable cut at or after it, which depends only on the scores
    wanted = np.unique(np.round(np.linspace(min_taken, n_total, num=int(n_candidates))).astype(np.int64) - 1)
    at = np.searchsorted(cuts, wanted)
    candidates = np.unique(cuts[at[at < len(cuts)]])
    alpha = (1.0 - confidence) / int(n_candidates)
    best = None
    for i in candidates:
        s, n = int(successes[i]), int(i + 1)
        # exact one-sided lower bound on the binomial proportion
        lb = 0.0 if s == 0 else float(_beta.ppf(alpha, s, n - s + 1))
        if lb >= target_precision:
            best = {"tau": float(p_sorted[i]), "taken": n, "successes": s,
                    "precision_lower_bound": lb}
    return best
