# coding: utf-8
"""Interpretable trend/seasonality basis features.

Boosting already performs residual stacking; what these features add is a
compact, interpretable description of the recent price window: orthogonal-
polynomial (Legendre) trend coefficients plus Fourier seasonality
coefficients, with the leftover residual energy. Pair them with the engine's
``linear_tree=True`` to get leaf-wise local basis regressions.
"""

from typing import List, Tuple

import numpy as np


def basis_feature_names(poly_degree: int = 3, n_harmonics: int = 3) -> List[str]:
    names = [f"leg_{d}" for d in range(poly_degree + 1)]
    names += [f"sin_{k}" for k in range(1, n_harmonics + 1)]
    names += [f"cos_{k}" for k in range(1, n_harmonics + 1)]
    names.append("basis_resid_rms")
    return names


def basis_features(
    close: np.ndarray,
    atr: np.ndarray,
    trigger_idx: np.ndarray,
    window: int = 32,
    poly_degree: int = 3,
    n_harmonics: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project each trigger's trailing window onto trend + seasonality bases.

    For a trigger at bar ``t`` the window is ``close[t-window : t]`` (ends at
    the last CLOSED bar ``t-1`` - strictly causal), shifted to start at zero
    and scaled by ``atr[t-1]`` so coefficients are regime-comparable. The
    joint least-squares fit uses Legendre polynomials up to ``poly_degree``
    and ``sin/cos(k*pi*x)`` for ``k = 1..n_harmonics`` on ``x in [-1, 1]``.

    Returns ``(X, valid)``: feature matrix (invalid rows zero-filled) and a
    mask marking triggers with enough history and finite ATR.
    """
    close = np.asarray(close, dtype=np.float64)
    atr = np.asarray(atr, dtype=np.float64)
    trigger_idx = np.asarray(trigger_idx, dtype=np.int64)

    x = np.linspace(-1.0, 1.0, window)
    design = [np.polynomial.legendre.legvander(x, poly_degree)]
    for k in range(1, n_harmonics + 1):
        design.append(np.sin(k * np.pi * x)[:, None])
    for k in range(1, n_harmonics + 1):
        design.append(np.cos(k * np.pi * x)[:, None])
    A = np.concatenate(design, axis=1)              # (window, n_coeff)
    P = np.linalg.pinv(A)                           # (n_coeff, window)

    n_ev = len(trigger_idx)
    n_coeff = A.shape[1]
    X = np.zeros((n_ev, n_coeff + 1))
    valid = (trigger_idx >= window) & np.isfinite(atr[np.clip(trigger_idx - 1, 0, len(atr) - 1)])
    valid &= atr[np.clip(trigger_idx - 1, 0, len(atr) - 1)] > 0
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return X, valid

    offsets = np.arange(-window, 0)
    W = close[trigger_idx[idx][:, None] + offsets[None, :]]      # (n_valid, window)
    scale = atr[trigger_idx[idx] - 1][:, None]
    Y = (W - W[:, :1]) / scale                                    # normalized windows
    C = Y @ P.T                                                   # coefficients
    resid = Y - C @ A.T
    X[idx, :n_coeff] = C
    X[idx, n_coeff] = np.sqrt(np.mean(resid * resid, axis=1))
    return X, valid
