# coding: utf-8
"""TSQ-07 event meta-labeling toolkit.

Implements the event-decision extensions on top of the TSQ-07 engine:

- ``objectives``: asymmetric binary loss (false positives cost capital) and a
  decomposable mean-variance surrogate for risk-adjusted fine-tuning.
- ``labeling``: Wilder ATR, spread-aware triple-barrier labeling, synthetic
  bar generator for testing.
- ``weights``: average-uniqueness (overlapping events), causal EWMA regime
  weights, weight combination.
- ``validation``: purged k-fold or walk-forward splits with embargo,
  expected-value threshold selection.
- ``leaf_tools``: post-training leaf audits, variance shrinkage and
  volatility scaling of leaf outputs (uses ``Booster.set_leaf_output``).
- ``pipeline``: end-to-end meta-labeling pipeline (trigger -> label ->
  weight -> purged CV -> threshold -> filter), plus a time-to-barrier
  duration model.

The native C++ counterpart is the ``leaf_variance_penalty`` training
parameter (see ``include/TSQ07/config.h``), which damps each leaf output by
``1 / (1 + nu * Var(label in leaf))`` inside the tree learner itself.
"""

from .attention import attention_feature_names, similarity_attention_features
from .basis import basis_feature_names, basis_features
from .labeling import synthetic_market_bars, triple_barrier_labels, wilder_atr
from .leaf_tools import leaf_audit, leaf_stats, scale_leaves_by_mean, shrink_leaves_by_variance
from .objectives import AsymmetricBinaryLoss, MeanVarianceSurrogate
from .pipeline import MetaLabelPipeline
from .uncertainty import apply_platt, platt_calibrate, precision_guaranteed_threshold, virtual_ensemble_predict
from .validation import PurgedTimeSeriesSplit, ev_threshold_curve, precision_at
from .weights import (average_uniqueness, class_balance_weights, combine_weights,
                      ewma_regime_weights, time_decay_weights)

__all__ = [
    "AsymmetricBinaryLoss",
    "MeanVarianceSurrogate",
    "basis_features",
    "basis_feature_names",
    "similarity_attention_features",
    "attention_feature_names",
    "wilder_atr",
    "triple_barrier_labels",
    "synthetic_market_bars",
    "average_uniqueness",
    "ewma_regime_weights",
    "class_balance_weights",
    "combine_weights",
    "time_decay_weights",
    "virtual_ensemble_predict",
    "platt_calibrate",
    "apply_platt",
    "precision_guaranteed_threshold",
    "PurgedTimeSeriesSplit",
    "ev_threshold_curve",
    "precision_at",
    "leaf_stats",
    "leaf_audit",
    "shrink_leaves_by_variance",
    "scale_leaves_by_mean",
    "MetaLabelPipeline",
]
