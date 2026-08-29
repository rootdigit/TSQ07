# coding: utf-8
"""Purged walk-forward validation and expected-value threshold selection."""

from typing import Iterator, Optional, Tuple

import numpy as np


class PurgedTimeSeriesSplit:
    """K-fold split over EVENTS with purging and embargo.

    Events are ordered by trigger bar. Each fold takes one contiguous block
    as test; training keeps events on both sides EXCEPT any event whose
    [trigger, exit] window overlaps the test window (purge) or whose window
    starts inside the embargo zone of ``embargo_bars`` after the test window
    ends. Because the vertical barrier makes each label span an interval of
    time, overlap - not just chronological order - defines leakage, and both
    purging and the embargo are required for honest estimates.
    """

    def __init__(self, n_splits: int = 5, embargo_bars: int = 0):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
        self.embargo_bars = int(embargo_bars)

    def split(self, trigger_idx: np.ndarray, exit_idx: np.ndarray) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        trigger_idx = np.asarray(trigger_idx, dtype=np.int64)
        exit_idx = np.asarray(exit_idx, dtype=np.int64)
        order = np.argsort(trigger_idx, kind="stable")
        folds = np.array_split(order, self.n_splits)
        for test_ids in folds:
            if len(test_ids) == 0:
                continue
            t_start = trigger_idx[test_ids].min()
            t_end = exit_idx[test_ids].max()
            embargo_end = t_end + self.embargo_bars
            test_set = set(test_ids.tolist())
            keep = []
            for i in order:
                if int(i) in test_set:
                    continue
                # purge: any window overlap with the test window
                if trigger_idx[i] <= t_end and exit_idx[i] >= t_start:
                    continue
                # embargo: windows starting right after the test window
                if t_end < trigger_idx[i] <= embargo_end:
                    continue
                keep.append(i)
            yield np.asarray(keep, dtype=np.int64), np.asarray(test_ids, dtype=np.int64)


def precision_at(y: np.ndarray, prob: np.ndarray, tau: float) -> float:
    """Precision of the PASS decision at threshold ``tau`` (NaN if none taken)."""
    take = np.asarray(prob) >= tau
    if take.sum() == 0:
        return float("nan")
    return float(np.asarray(y)[take].mean())


def ev_per_event(realized_r: np.ndarray, take: Optional[np.ndarray] = None) -> float:
    """Mean realized R-multiple of taken events (NaN if none taken)."""
    r = np.asarray(realized_r, dtype=np.float64)
    if take is not None:
        r = r[np.asarray(take, dtype=bool)]
    return float(r.mean()) if len(r) else float("nan")


def ev_threshold_curve(
    prob: np.ndarray,
    realized_r: np.ndarray,
    taus: Optional[np.ndarray] = None,
    min_events: int = 20,
) -> dict:
    """Expected value per taken event as a function of the PASS threshold.

    Model selection metric for meta-labeling: pick the threshold that
    maximizes out-of-sample EV per event subject to a minimum event count,
    NOT accuracy or AUC. Returns the full curve plus the selected
    ``tau_star`` (falls back to the max-EV threshold ignoring ``min_events``
    if no threshold qualifies, and 0.5 if the curve is empty).
    """
    prob = np.asarray(prob, dtype=np.float64)
    realized_r = np.asarray(realized_r, dtype=np.float64)
    if taus is None:
        taus = np.round(np.arange(0.30, 0.81, 0.02), 4)
    rows = []
    for tau in taus:
        take = prob >= tau
        n = int(take.sum())
        ev = float(realized_r[take].mean()) if n else float("nan")
        rows.append((float(tau), n, ev))
    qual = [row for row in rows if row[1] >= min_events and np.isfinite(row[2])]
    if qual:
        tau_star = max(qual, key=lambda r: r[2])[0]
    else:
        finite = [row for row in rows if np.isfinite(row[2])]
        tau_star = max(finite, key=lambda r: r[2])[0] if finite else 0.5
    return {"taus": np.array([r[0] for r in rows]), "n_events": np.array([r[1] for r in rows]), "ev": np.array([r[2] for r in rows]), "tau_star": float(tau_star)}
