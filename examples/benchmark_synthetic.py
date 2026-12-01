# coding: utf-8
"""Reproducible benchmark of the TSQ-07 engine extensions on synthetic event data.

Builds a regime-switching synthetic market (with momentum strong enough in the
calm regime that the noisy regime feature carries real edge, AUC ~0.63), labels
momentum triggers with
spread-aware triple barriers, adds pure-noise features to give the model
something to overfit, and compares extension settings under purged
walk-forward validation. For each setting it reports out-of-sample log-loss
and AUC, and the overfitting gap (OOS log-loss minus in-sample log-loss).

Run from anywhere once the package is installed:

    python examples/benchmark_synthetic.py            # 5 seeds
    python examples/benchmark_synthetic.py --seeds 10

Numbers depend on the synthetic setup; they illustrate the mechanics and are
not the private-corpus results quoted in the README.
"""

import argparse

import numpy as np

import tsq07 as tsq
from tsq07.events import (
    PurgedTimeSeriesSplit,
    average_uniqueness,
    synthetic_market_bars,
    triple_barrier_labels,
    wilder_atr,
)
from tsq07.events.labeling import build_features, momentum_triggers

CONFIGS = {
    "baseline": {},
    "langevin_noise=0.1": {"langevin_noise": 0.1},
    "leaf_variance_penalty=2": {"leaf_variance_penalty": 2.0},
    "langevin 0.1 + leaf penalty 2": {"langevin_noise": 0.1, "leaf_variance_penalty": 2.0},
    "gradient_clip_quantile=0.98": {"gradient_clip_quantile": 0.98},
    "feature_attention_temperature=0.1": {"feature_attention_temperature": 0.1},
}

BASE_PARAMS = {
    "objective": "binary",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.9,
    "verbose": -1,
    "seed": 7,
    "deterministic": True,
    "num_threads": 1,
}


def logloss(y, p, w):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.average(-(y * np.log(p) + (1 - y) * np.log(1 - p)), weights=w))


def auc(y, p):
    """Rank-based AUC (Mann-Whitney), ties averaged."""
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def make_events(seed, n_bars, n_noise):
    # the generator's default momentum (0.35) leaves almost no edge to learn
    bars = synthetic_market_bars(n_bars=n_bars, seed=seed, clean_drift_autocorr=0.8)
    atr = wilder_atr(bars["high"], bars["low"], bars["close"])
    trig = momentum_triggers(bars["close"])
    lab = triple_barrier_labels(bars["high"], bars["low"], bars["close"], trig, atr,
                                tp_mult=1.5, sl_mult=1.0, max_hold=12, spread=0.3)
    X = build_features(bars, atr, trig)[lab["valid_mask"]]
    noise = np.random.default_rng(seed + 1000).normal(size=(len(X), n_noise))
    X = np.hstack([X, noise])
    y = lab["label"].astype(float)
    w = average_uniqueness(lab["trigger"], lab["exit"], n_bars)
    return X, y, w, lab


def run(seeds, n_bars, n_noise, rounds):
    rows = {name: [] for name in CONFIGS}
    for seed in seeds:
        X, y, w, lab = make_events(seed, n_bars, n_noise)
        split = PurgedTimeSeriesSplit(n_splits=5, embargo_bars=48, walk_forward=True)
        for train_ids, test_ids in split.split(lab["trigger"], lab["exit"]):
            for name, extra in CONFIGS.items():
                booster = tsq.train({**BASE_PARAMS, **extra},
                                    tsq.Dataset(X[train_ids], label=y[train_ids], weight=w[train_ids]),
                                    num_boost_round=rounds)
                p_in, p_out = booster.predict(X[train_ids]), booster.predict(X[test_ids])
                ll_in = logloss(y[train_ids], p_in, w[train_ids])
                ll_out = logloss(y[test_ids], p_out, w[test_ids])
                rows[name].append((ll_out, auc(y[test_ids], p_out), ll_out - ll_in))
    return {name: np.array(v) for name, v in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=5, help="number of synthetic markets")
    parser.add_argument("--bars", type=int, default=60000, help="bars per synthetic market")
    parser.add_argument("--noise-features", type=int, default=20, help="pure-noise feature columns")
    parser.add_argument("--rounds", type=int, default=200, help="boosting rounds")
    args = parser.parse_args()

    results = run(range(args.seeds), args.bars, args.noise_features, args.rounds)
    base_gap = results["baseline"][:, 2].mean()
    print(f"{args.seeds} seeds x 4 walk-forward folds, {args.noise_features} noise features, "
          f"{args.rounds} rounds\n")
    print(f"{'setting':<36}{'OOS log-loss':>14}{'OOS AUC':>10}{'gap':>9}{'gap vs base':>13}")
    for name, r in results.items():
        ll, a, gap = r.mean(axis=0)
        change = 100.0 * (gap - base_gap) / base_gap
        print(f"{name:<36}{ll:>14.4f}{a:>10.4f}{gap:>9.4f}{change:>12.1f}%")


if __name__ == "__main__":
    main()
