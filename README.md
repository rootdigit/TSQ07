<p align="center">
  <img src="assets/TSQ07_logo.png" alt="TSQ-07" width="300" />
</p>

<h1 align="center">TSQ-07</h1>

<p align="center">
A high-performance gradient-boosted decision tree engine for noisy, event-driven
time series — a C++17 core with Python bindings, built for real-world decision data.<br/>
By <b>Root Digit LLC</b>.
</p>

---

## Why TSQ-07

- **Fast histogram-based, leaf-wise GBDT engine**: low memory, native categorical
  features, distributed and GPU-capable, scikit-learn compatible estimators
  (`TSQ07Classifier`, `TSQ07Regressor`, `TSQ07Ranker`) and Dask integration.
- **Native anti-overfitting extensions for noisy labels** (all default-off, engine level):

  | Parameter | What it does |
  |---|---|
  | `langevin_noise` | Seed-deterministic Gaussian noise added to gradients each iteration (scaled to gradient RMS) — stops the trees from memorizing noise in the labels |
  | `gradient_clip_quantile` | Robust boosting: per-iteration quantile clipping of gradients, so extreme-outcome samples cannot dominate tree construction |
  | `leaf_variance_penalty` | Each leaf output is scaled by `1 / (1 + nu * Var(label in leaf))` — inconsistent sample clusters get damped confidence |
  | `feature_attention_temperature` | Split gains scaled by `num_features * softmax(gain_share / T)` — splitting concentrates on historically informative features |

  Measured on a private 39,000-event corpus (not included in this repo) with purged
  validation: the extensions cut the out-of-sample overfitting gap by **24%** and improved
  OOS log-loss and AUC, with **bit-identical** baseline behavior when switched off. On noisy
  small samples, `langevin_noise` improves validation loss by ~5%.
  [`examples/benchmark_synthetic.py`](examples/benchmark_synthetic.py) runs a reproducible
  comparison on public synthetic data.

- **A complete event meta-labeling toolkit** (`tsq07.events`): cost-aware
  triple-barrier labeling, overlap-aware sample weighting, purged k-fold and walk-forward
  validation with embargo, expected-value thresholding, interpretable basis features,
  causal similarity-attention features, and post-training leaf auditing/reshaping.

## Build

Prerequisites: CMake >= 3.28 and a C++17 compiler (MSVC 2022, GCC 8+, or Clang);
Python 3.10–3.14 for the Python package. All third-party C++ dependencies are
vendored in `external_libs/` — the repo is self-contained.

```sh
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

This produces the `lib_tsq07` shared library and the `tsq07` CLI.

**Python package** — needs Python's `build` package (`pip install build`). The
script installs `tsq07` without its dependencies, so also run
`pip install numpy scipy narwhals`. Then either build through pip (compiles
automatically):

```sh
sh ./build-python.sh install        # Linux / macOS / Git Bash on Windows
```

or reuse the library you just built:

```sh
sh ./build-python.sh install --precompile
```

On Windows you can also simply copy `lib_tsq07.dll` (plus your compiler's runtime
DLLs if using MinGW) into `python-package/tsq07/lib/` and put `python-package` on
`PYTHONPATH` — the loader searches there first.

**Tests** — after installing the Python package:

```sh
python -m pip install numpy scipy narwhals pytest
python -m pytest tests/python_package_test
```

CI runs the same build and tests on Linux, macOS and Windows for every push and
pull request.

## Quick start — core engine

```python
import numpy as np
import tsq07 as tsq

X, y = np.random.rand(5000, 20), np.random.randint(0, 2, 5000).astype(float)

params = {
    "objective": "binary",
    "num_leaves": 31,
    "learning_rate": 0.05,
    # TSQ-07 extensions (optional):
    "langevin_noise": 0.1,          # gradient-noise regularization
    "leaf_variance_penalty": 2.0,   # damp inconsistent leaves
}
booster = tsq.train(params, tsq.Dataset(X, label=y), num_boost_round=200)
prob = booster.predict(X)
```

## Quick start — event meta-labeling

The intended workflow: a simple mechanical rule generates event triggers; TSQ-07
learns which contexts are worth acting on, with costs inside the labels and
leak-proof validation.

```python
import numpy as np
import tsq07 as tsq
from tsq07.events import (
    wilder_atr, triple_barrier_labels,            # labeling (spread-aware)
    average_uniqueness, ewma_regime_weights,      # sample weighting
    combine_weights, PurgedTimeSeriesSplit,       # leak-proof validation
    ev_threshold_curve,                           # decision threshold by EV
)

atr = wilder_atr(high, low, close, period=14)

# label each trigger: TP +1.5*ATR, SL -1.0*ATR, 12-bar time limit,
# entry/exit priced through the recorded per-bar spread
lab = triple_barrier_labels(high, low, close, trigger_idx, atr,
                            tp_mult=1.5, sl_mult=1.0, max_hold=12,
                            spread=spread_at_trigger)

X = build_your_features(...)[lab["valid_mask"]]   # information up to t-1 only
y, r = lab["label"].astype(float), lab["realized_r"]

w = combine_weights(
    average_uniqueness(lab["trigger"], lab["exit"], n_bars),  # overlapping labels
    ewma_regime_weights(bar_returns, lab["trigger"]),         # causal vol regimes
)

params = {"objective": "binary", "num_leaves": 15, "verbose": -1}
split = PurgedTimeSeriesSplit(n_splits=4, embargo_bars=96, walk_forward=True)
for train_ids, test_ids in split.split(lab["trigger"], lab["exit"]):
    # choose the threshold on a held-back tail of the TRAINING events, never on test
    cut = int(0.8 * len(train_ids))                     # train_ids are in time order
    head, tail = train_ids[:cut], train_ids[cut:]
    head = head[lab["exit"][head] < lab["trigger"][tail].min()]   # purge across the cut
    tuner = tsq.train(params, tsq.Dataset(X[head], label=y[head], weight=w[head]),
                      num_boost_round=150)
    tau = ev_threshold_curve(tuner.predict(X[tail]), r[tail])["tau_star"]

    booster = tsq.train(params, tsq.Dataset(X[train_ids], label=y[train_ids], weight=w[train_ids]),
                        num_boost_round=150)
    take = booster.predict(X[test_ids]) >= tau          # tau was frozen before seeing test
    print(tau, r[test_ids][take].mean())                # honest test EV per taken event
```

## The `tsq07.events` toolkit

| Module | Purpose |
|---|---|
| `objectives` | `AsymmetricBinaryLoss` (false positives cost `alpha` times more — smooth, positive Hessian); `MeanVarianceSurrogate` (risk-adjusted fine-tuning via `init_score`) |
| `labeling` | Wilder ATR; spread-aware triple-barrier labels (stop checked before target, timeouts labeled by sign at expiry, per-event spread arrays) |
| `weights` | Average-uniqueness for overlapping events; causal EWMA volatility-regime weights; exponential time-decay weights; class balancing |
| `uncertainty` | Virtual-ensemble uncertainty from one booster; safeguarded Platt calibration; precision-**guaranteed** decision thresholds (exact binomial lower bounds, corrected for the threshold search) |
| `validation` | `PurgedTimeSeriesSplit` (k-fold or walk-forward) with embargo; precision / EV metrics; EV-vs-threshold curves |
| `basis` | Orthogonal-polynomial trend + Fourier seasonality coefficients of the trailing window (pair with `linear_tree=True`) |
| `attention` | Kernel attention over past **resolved** events — "what happened the last times the market looked like this", causal by construction |
| `leaf_tools` | Per-leaf audits; variance shrinkage and volatility scaling of leaf outputs via `Booster.set_leaf_output` |
| `pipeline` | `MetaLabelPipeline`: triggers → labels → weights → purged CV → EV threshold → PASS/SKIP decisions (+ optional event-duration model) |

Two practices are baked into the toolkit and strongly recommended: choose decision
thresholds on a held-back slice of *training* data (never on test), and gate any
feature built from past outcomes with a noise-outcome canary — if the feature still
"works" when past outcomes are replaced with random noise, it is memorization, not signal.

## Repository layout

| Path | Contents |
|---|---|
| `src/`, `include/TSQ07/` | C++ engine and public headers (C API: `TSQ07_*` functions) |
| `python-package/tsq07/` | Python bindings; `tsq07.events` toolkit |
| `R-package/` | R bindings (`tsq.train()`, `tsq.Dataset()`, ...) |
| `external_libs/` | Vendored third-party dependencies |

## License

MIT. Copyright (c) 2026 Root Digit LLC — see [LICENSE](LICENSE), which also retains
the required upstream copyright notices.
