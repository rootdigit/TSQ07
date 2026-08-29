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
    min_events: int = 20
    use_regime_weights: bool = True
    num_boost_round: int = 120
    train_duration_model: bool = False  # Modification 4, two-model form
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
    events by uniqueness x volatility regime, runs purged walk-forward CV to
    obtain honest out-of-sample probabilities, selects the PASS threshold by
    expected value per event, and refits a final model on all events.
    ``decide`` then maps new feature rows to (probability, PASS/SKIP).
    """

    def __init__(self, config: Optional[MetaLabelConfig] = None):
        self.config = config or MetaLabelConfig()
        self.booster = None
        self.duration_booster = None
        self.tau_ = None
        self.oos_prob_ = None
        self.oos_ev_all_ = None
        self.oos_ev_filtered_ = None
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
        splitter = PurgedTimeSeriesSplit(n_splits=cfg.n_splits, embargo_bars=cfg.embargo_bars)
        oos_prob = np.full(len(y), np.nan)
        for train_ids, test_ids in splitter.split(lab["trigger"], lab["exit"]):
            if len(train_ids) < 50 or len(test_ids) == 0:
                continue
            d = Dataset(X[train_ids], label=y[train_ids], weight=w[train_ids])
            booster = train(params, d, num_boost_round=cfg.num_boost_round)
            oos_prob[test_ids] = self._predict_prob(booster, X[test_ids])
        self.oos_prob_ = oos_prob

        seen = np.isfinite(oos_prob)
        curve = ev_threshold_curve(oos_prob[seen], lab["realized_r"][seen], min_events=cfg.min_events)
        self.tau_ = curve["tau_star"]
        self.oos_ev_all_ = float(lab["realized_r"][seen].mean()) if seen.any() else float("nan")
        take = oos_prob[seen] >= self.tau_
        self.oos_ev_filtered_ = float(lab["realized_r"][seen][take].mean()) if take.any() else float("nan")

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
