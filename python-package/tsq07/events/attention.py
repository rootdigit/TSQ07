# coding: utf-8
"""Similarity attention over past resolved events.

The faithful port of attention to event-based meta-labeling: for each new
trigger, attend over the memory of PAST, FULLY RESOLVED events - weighting
each by feature-space similarity (Gaussian kernel) and recency - and
summarize what happened the last times the market looked like this. Strictly
causal: an event enters another event's memory only once its own barrier
outcome is known (``exit < trigger``), so overlapping-label leakage is
impossible by construction.
"""

from typing import List, Tuple

import numpy as np

ATTENTION_FEATURE_NAMES = ["attn_win_rate", "attn_mean_r", "attn_log_eff_n", "attn_edge"]


def attention_feature_names() -> List[str]:
    return list(ATTENTION_FEATURE_NAMES)


def similarity_attention_features(
    X_event: np.ndarray,
    label: np.ndarray,
    realized_r: np.ndarray,
    trigger_idx: np.ndarray,
    exit_idx: np.ndarray,
    bandwidth: float = 1.0,
    recency_halflife: int = 250,
    min_history: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """Attention-weighted memory features for each event.

    For event ``i`` with standardized feature vector ``z_i``, memory weights
    over resolved past events ``j`` are

        ``w_ij = exp(-||z_i - z_j||^2 / (2 * bandwidth^2 * d)) * 0.5^((i-j)/halflife)``

    and the outputs are the attention-weighted past win rate, mean realized R,
    log effective sample size ``log1p((sum w)^2 / sum w^2)``, and the edge of
    the attended win rate over the unconditional past base rate.
    Standardization uses expanding (past-only) moments. Events with fewer than
    ``min_history`` resolved predecessors get zero features (mask returned).
    """
    X_event = np.asarray(X_event, dtype=np.float64)
    label = np.asarray(label, dtype=np.float64)
    realized_r = np.asarray(realized_r, dtype=np.float64)
    trigger_idx = np.asarray(trigger_idx, dtype=np.int64)
    exit_idx = np.asarray(exit_idx, dtype=np.int64)
    n, d = X_event.shape
    order = np.argsort(trigger_idx, kind="stable")

    out = np.zeros((n, 4))
    has_memory = np.zeros(n, dtype=bool)

    # expanding standardization moments in trigger order
    csum = np.zeros(d)
    csq = np.zeros(d)
    seen = 0
    exp_mean = np.zeros((n, d))
    exp_std = np.ones((n, d))
    for pos, i in enumerate(order):
        if seen >= 2:
            m = csum / seen
            v = np.maximum(csq / seen - m * m, 1e-12)
            exp_mean[i] = m
            exp_std[i] = np.sqrt(v)
        csum += X_event[i]
        csq += X_event[i] * X_event[i]
        seen += 1

    inv_two_bw = 1.0 / (2.0 * bandwidth * bandwidth * d)
    log_half = np.log(0.5) / max(recency_halflife, 1)
    for pos, i in enumerate(order):
        past = order[:pos]
        resolved = past[exit_idx[past] < trigger_idx[i]]
        if len(resolved) < min_history:
            continue
        z_i = (X_event[i] - exp_mean[i]) / exp_std[i]
        Z = (X_event[resolved] - exp_mean[i]) / exp_std[i]
        diff = Z - z_i
        d2 = np.einsum("ij,ij->i", diff, diff)
        # recency by event age: number of events between j and i in trigger order
        age = pos - np.flatnonzero(np.isin(order[:pos], resolved))
        w = np.exp(-d2 * inv_two_bw + log_half * age)
        sw = w.sum()
        if sw <= 0:
            continue
        y_past = label[resolved]
        r_past = realized_r[resolved]
        attn_win = float(np.dot(w, y_past) / sw)
        attn_r = float(np.dot(w, r_past) / sw)
        eff_n = float(sw * sw / np.dot(w, w))
        base = float(y_past.mean())
        out[i] = (attn_win, attn_r, np.log1p(eff_n), attn_win - base)
        has_memory[i] = True
    return out, has_memory
