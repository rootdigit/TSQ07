# coding: utf-8
"""End-to-end meta-labeling pipeline: trigger -> label -> weight -> purged CV -> threshold."""

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from .. import Dataset, train
from .labeling import triple_barrier_labels
from .objectives import AsymmetricBinaryLoss, sigmoid
from .validation import PurgedTimeSeriesSplit, ev_threshold_curve
from .weights import average_uniqueness, combine_weights, ewma_regime_weights


@dataclass
class MetaLabelConfig:
    """Configuration of the meta-labeling pipeline."""

    tp_mult: float = 1.5
    sl_mult: float = 1.0
    max_hold: int = 12
    spread: float = 0.0
    alpha: float = 1.0                 # asymmetric FP penalty (1.0 = symmetric)
    leaf_variance_penalty: float = 0.0  # native C++ leaf damping (nu)
    n_splits: int = 4
    embargo_bars: int = 24
    walk_forward: bool = False          # True: each fold trains on the past only
    min_events: int = 20
    use_regime_weights: bool = True
    num_boost_round: int = 120
    train_duration_model: bool = False  # also fit a model of holding time (bars)
    params: Dict = field(default_factory=lambda: {
        "num_leaves": 15,
        "learning_rate": 0.05,
        "min_data_in_leaf": 40,
        "feature_fraction": 0.9,
        "verbose": -1,
        "seed": 7,
        "deterministic": True,
        "num_threads": 1,
    })


class MetaLabelPipeline:
    """Secondary-model filter over a mechanical primary trigger rule.

    ``fit`` builds triple-barrier labels for the given triggers, weights
    events by uniqueness x volatility regime, runs purged cross-validation
    (k-fold, or walk-forward with ``walk_forward=True``) to obtain honest
    out-of-sample probabilities, selects the PASS threshold by expected value
    per event, and refits a final model on all events. ``decide`` then maps
    new feature rows to (probability, PASS/SKIP).

    ``oos_ev_filtered_`` is measured honestly: each fold's events are judged
    with a threshold chosen on OTHER folds' predictions (earlier folds only
    in walk-forward mode), so no fold picks its own threshold. ``tau_`` is
    then chosen on all out-of-sample predictions, for live use.
    """

    def __init__(self, config: Optional[MetaLabelConfig] = None):
        self.config = config or MetaLabelConfig()
        self.booster = None
        self.duration_booster = None
        self.tau_ = None
        self.oos_prob_ = None
        self.oos_ev_all_ = None
        self.oos_ev_filtered_ = None
        self.oos_tau_by_fold_ = None
        self.labels_ = None
        self._objective = None

    def _train_params(self) -> dict:
        cfg = self.config
        params = dict(cfg.params)
        if cfg.leaf_variance_penalty > 0:
            params["leaf_variance_penalty"] = cfg.leaf_variance_penalty
        if cfg.alpha != 1.0:
            self._objective = AsymmetricBinaryLoss(cfg.alpha)
            params["objective"] = self._objective
        else:
            self._objective = None
            params["objective"] = "binary"
        return params

    def _predict_prob(self, booster, X: np.ndarray) -> np.ndarray:
        raw = booster.predict(X)
        # with a custom objective the engine returns raw scores
        return sigmoid(raw) if self._objective is not None else raw

    def fit(self, bars: Dict[str, np.ndarray], atr: np.ndarray, trigger_idx: np.ndarray, X: np.ndarray,
            spread=None, side=1) -> "MetaLabelPipeline":
        cfg = self.config
        lab = triple_barrier_labels(
            bars["high"], bars["low"], bars["close"], trigger_idx, atr, side=side,
            tp_mult=cfg.tp_mult, sl_mult=cfg.sl_mult, max_hold=cfg.max_hold,
            spread=cfg.spread if spread is None else spread,
        )
        self.labels_ = lab
        X = np.asarray(X, dtype=np.float64)[lab["valid_mask"]]
        y = lab["label"].astype(np.float64)
        n_bars = len(bars["close"])

        w_uniq = average_uniqueness(lab["trigger"], lab["exit"], n_bars)
        weights = [w_uniq]
        if cfg.use_regime_weights and "returns" in bars:
            weights.append(ewma_regime_weights(bars["returns"], lab["trigger"]))
        w = combine_weights(*weights)

        params = self._train_params()
        splitter = PurgedTimeSeriesSplit(n_splits=cfg.n_splits, embargo_bars=cfg.embargo_bars,
                                         walk_forward=cfg.walk_forward)
        oos_prob = np.full(len(y), np.nan)
        fold_of = np.full(len(y), -1, dtype=np.int64)
        for fold, (train_ids, test_ids) in enumerate(splitter.split(lab["trigger"], lab["exit"])):
            if len(train_ids) < 50 or len(test_ids) == 0:
                continue
            d = Dataset(X[train_ids], label=y[train_ids], weight=w[train_ids])
            booster = train(params, d, num_boost_round=cfg.num_boost_round)
            oos_prob[test_ids] = self._predict_prob(booster, X[test_ids])
            fold_of[test_ids] = fold
        self.oos_prob_ = oos_prob

        r = lab["realized_r"]
        seen = np.isfinite(oos_prob)
        self.oos_ev_all_ = float(r[seen].mean()) if seen.any() else float("nan")

        # honest filtered EV: each fold is judged at a threshold chosen without its own outcomes
        taken_r = []
        self.oos_tau_by_fold_ = {}
        for fold in np.unique(fold_of[seen]):
            mine = fold_of == fold
            others = seen & ~mine & ((fold_of < fold) if cfg.walk_forward else True)
            if not others.any():
                continue
            tau_k = ev_threshold_curve(oos_prob[others], r[others], min_events=cfg.min_events)["tau_star"]
            self.oos_tau_by_fold_[int(fold)] = tau_k
            taken_r.append(r[mine & (oos_prob >= tau_k)])
        taken_r = np.concatenate(taken_r) if taken_r else np.empty(0)
        self.oos_ev_filtered_ = float(taken_r.mean()) if len(taken_r) else float("nan")

        # threshold for live use: chosen on all out-of-sample predictions
        curve = ev_threshold_curve(oos_prob[seen], r[seen], min_events=cfg.min_events)
        self.tau_ = curve["tau_star"]

        d_all = Dataset(X, label=y, weight=w)
        self.booster = train(params, d_all, num_boost_round=cfg.num_boost_round)

        if cfg.train_duration_model:
            hold = (lab["exit"] - lab["trigger"]).astype(np.float64)
            dur_params = dict(cfg.params)
            dur_params.update({"objective": "regression", "metric": "l2"})
            self.duration_booster = train(dur_params, Dataset(X, label=hold, weight=w), num_boost_round=max(60, cfg.num_boost_round // 2))
        return self

    def predict_prob(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("pipeline is not fitted")
        return self._predict_prob(self.booster, np.asarray(X, dtype=np.float64))

    def predict_duration(self, X: np.ndarray) -> np.ndarray:
        if self.duration_booster is None:
            raise RuntimeError("duration model was not trained (set train_duration_model=True)")
        return self.duration_booster.predict(np.asarray(X, dtype=np.float64))

    def decide(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """PASS/SKIP decision for new trigger contexts."""
        prob = self.predict_prob(X)
        return {"prob": prob, "take": prob >= self.tau_}
