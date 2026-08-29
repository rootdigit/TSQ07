# coding: utf-8
"""Post-training leaf inspection and reshaping (Modifications 3-audit and 5).

These tools use ``Booster.set_leaf_output`` (C API ``TSQ07_BoosterSetLeafValue``)
to reshape terminal node outputs after training, and ``predict(pred_leaf=True)``
to map samples to leaves. They mutate the Booster IN PLACE.
"""

from typing import Dict, Tuple

import numpy as np


def _leaf_values_from_dump(booster) -> Dict[Tuple[int, int], float]:
    """Map (tree_index, leaf_index) -> current leaf output value."""
    out: Dict[Tuple[int, int], float] = {}

    def walk(node, tree_idx):
        if "leaf_index" in node:
            out[(tree_idx, node["leaf_index"])] = float(node["leaf_value"])
            return
        if "left_child" in node:
            walk(node["left_child"], tree_idx)
        if "right_child" in node:
            walk(node["right_child"], tree_idx)

    model = booster.dump_model()
    for tree in model["tree_info"]:
        walk(tree["tree_structure"], tree["tree_index"])
    return out


def leaf_stats(booster, X: np.ndarray, values: np.ndarray) -> Dict[Tuple[int, int], Tuple[int, float, float]]:
    """Per-(tree, leaf) count, mean and variance of ``values`` over samples in X."""
    leaves = booster.predict(X, pred_leaf=True)
    if leaves.ndim == 1:
        leaves = leaves.reshape(-1, 1)
    values = np.asarray(values, dtype=np.float64)
    stats: Dict[Tuple[int, int], Tuple[int, float, float]] = {}
    n_trees = leaves.shape[1]
    for t in range(n_trees):
        col = leaves[:, t]
        for leaf in np.unique(col):
            mask = col == leaf
            v = values[mask]
            stats[(t, int(leaf))] = (int(mask.sum()), float(v.mean()), float(v.var()))
    return stats


def leaf_audit(booster, X: np.ndarray, returns: np.ndarray) -> dict:
    """Evidence gate for split-time variance penalties (Modification 3).

    Measures, per leaf, |output| against the variance of realized returns of
    the samples routed there, and reports their correlation. A strongly
    positive correlation means high-confidence leaves are also the erratic
    ones - the failure mode that justifies investing in a native
    variance-penalized split gain (per-bin sum/sum-sq accumulators through
    histogram construction). Until that correlation shows up, use
    ``leaf_variance_penalty`` (native, label variance) or the Python
    shrinkage below.
    """
    vals = _leaf_values_from_dump(booster)
    stats = leaf_stats(booster, X, returns)
    abs_out, ret_var, counts = [], [], []
    for key, (cnt, _mean, var) in stats.items():
        if key in vals:
            abs_out.append(abs(vals[key]))
            ret_var.append(var)
            counts.append(cnt)
    abs_out = np.asarray(abs_out)
    ret_var = np.asarray(ret_var)
    corr = float(np.corrcoef(abs_out, ret_var)[0, 1]) if len(abs_out) > 2 else float("nan")
    return {"abs_output": abs_out, "return_variance": ret_var, "count": np.asarray(counts), "correlation": corr}


def shrink_leaves_by_variance(booster, X: np.ndarray, values: np.ndarray, kappa: float) -> int:
    """Scale each leaf output by ``1 / (1 + kappa * Var(values in leaf))``.

    Python-side counterpart of the native ``leaf_variance_penalty``
    parameter, but computed on ANY per-sample series (e.g. realized returns
    rather than labels). Returns the number of modified leaves.
    """
    if kappa < 0:
        raise ValueError("kappa must be >= 0")
    if kappa == 0:
        return 0
    vals = _leaf_values_from_dump(booster)
    stats = leaf_stats(booster, X, values)
    n_changed = 0
    for (tree, leaf), (_cnt, _mean, var) in stats.items():
        if (tree, leaf) in vals and var > 0:
            booster.set_leaf_output(tree, leaf, vals[(tree, leaf)] / (1.0 + kappa * var))
            n_changed += 1
    return n_changed


def scale_leaves_by_mean(booster, X: np.ndarray, scale_values: np.ndarray, kappa: float) -> int:
    """Volatility-scaled leaf outputs (Modification 5).

    Implements ``w_leaf <- w_leaf / (1 + kappa * E[scale_values in leaf])``:
    with ``scale_values = ATR at each event``, leaves populated by events
    from extreme-volatility regimes have their confidence
    damped. Returns the number of modified leaves.
    """
    if kappa < 0:
        raise ValueError("kappa must be >= 0")
    if kappa == 0:
        return 0
    vals = _leaf_values_from_dump(booster)
    stats = leaf_stats(booster, X, scale_values)
    n_changed = 0
    for (tree, leaf), (_cnt, mean, _var) in stats.items():
        if (tree, leaf) in vals and mean > 0:
            booster.set_leaf_output(tree, leaf, vals[(tree, leaf)] / (1.0 + kappa * mean))
            n_changed += 1
    return n_changed
