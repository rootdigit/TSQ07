# coding: utf-8
"""Purged cross-validation (k-fold or walk-forward) and expected-value threshold selection."""

from typing import Iterator, Optional, Tuple

import numpy as np


class PurgedTimeSeriesSplit:
    """Split EVENTS into contiguous test blocks, with purging and embargo.

    Events are ordered by trigger bar and cut into ``n_splits`` contiguous
    blocks; each block is the test set once. Because the vertical barrier
    makes each label span an interval of time, overlap - not just
    chronological order - defines leakage, so both purging and the embargo
    are required for honest estimates.

    ``walk_forward=False`` (default) is purged k-fold: training keeps events
    on BOTH sides of the test block, except any event whose [trigger, exit]
    window overlaps the test window (purge) or that starts inside the
    ``embargo_bars`` after it (embargo). Training on later events uses the
    future, so k-fold suits stable relationships and maximizes data use.

    ``walk_forward=True`` trains only on the past: events whose whole window
    ends before the test block starts. Nothing after the test block is used,
    so this matches how the model is deployed. The first block has no past
    and is skipped, so it yields ``n_splits - 1`` splits.
    """

    def __init__(self, n_splits: int = 5, embargo_bars: int = 0, walk_forward: bool = False):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
        self.embargo_bars = int(embargo_bars)
        self.walk_forward = bool(walk_forward)

    def split(self, trigger_idx: np.ndarray, exit_idx: np.ndarray) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_ids, test_ids)`` index arrays, test blocks in time order."""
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
            in_test = np.zeros(len(trigger_idx), dtype=bool)
            in_test[test_ids] = True
            trig, ext = trigger_idx[order], exit_idx[order]
            if self.walk_forward:
                # past only: the whole [trigger, exit] window ends before the test window
                keep = ~in_test[order] & (ext < t_start)
            else:
                overlaps = (trig <= t_end) & (ext >= t_start)        # purge
                embargoed = (trig > t_end) & (trig <= embargo_end)   # embargo
                keep = ~in_test[order] & ~overlaps & ~embargoed
            train_ids = order[keep]
            if self.walk_forward and len(train_ids) == 0:
                continue
            yield train_ids.astype(np.int64), np.asarray(test_ids, dtype=np.int64)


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
    maximizes EV per event subject to a minimum event count, NOT accuracy or
    AUC. Returns the full curve plus the selected ``tau_star`` (falls back to
    the max-EV threshold ignoring ``min_events`` if no threshold qualifies,
    and 0.5 if the curve is empty).

    Choose ``tau_star`` on one set of events and measure EV on another. The
    curve's maximum on the data that chose it is optimistic, because the
    threshold was fitted to those outcomes.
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
