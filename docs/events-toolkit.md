# The `tsq07.events` toolkit

A complete stack for **triggered-event meta-labeling**: a simple mechanical rule
proposes events on a time series; TSQ-07 learns which contexts are worth acting
on. Every stage is built to survive the two things that ruin naive attempts -
transaction-style costs and temporal leakage.

## 1. Label events with the triple-barrier method

```python
from tsq07.events import wilder_atr, triple_barrier_labels

atr = wilder_atr(high, low, close, period=14)
lab = triple_barrier_labels(
    high, low, close, trigger_idx, atr,
    side=sides,               # +1 / -1 per trigger, or a scalar
    tp_mult=1.5,              # upper barrier: +1.5 * ATR
    sl_mult=1.0,              # lower barrier: -1.0 * ATR (the risk unit "R")
    max_hold=12,              # vertical barrier in bars
    spread=cost_at_trigger,   # scalar OR per-event cost array, in price units
    price_basis="mid",        # "mid" bars, or "bid" bars (most FX/CFD feeds)
)
```

Semantics that matter:

- Entry and exit prices are pushed through the cost (`spread`), so labels are
  **net of costs** - a marginal winner with a wide cost becomes a loss.
- `price_basis` says what your bars are. With `"mid"` (default) the ask is
  `price + spread/2` and the bid `price - spread/2`; with `"bid"` the bid is
  the bar price and the ask `price + spread`. Longs buy at the ask and sell at
  the bid, shorts the reverse - in every entry mode and on every exit.
- Within a bar, the **lower barrier is checked before the upper** (conservative).
- Stops fill at the stop price, or at the bar's open when the bar gaps through
  it (pass `open_` to model gaps), worsened by `slippage` - so a stop-out can
  cost more than 1R. Targets are limit orders and fill at the target price.
- Vertical-barrier expiries are labeled by the **sign of the net return**, so an
  event that expires positive is not recorded as a failure.
- Returns come back as `realized_r` in R-multiples (risk-unit normalized).

Returned dict: `trigger`, `label` (1/0), `outcome` (+1 upper / -1 lower /
0 expiry / 2 unfilled), `exit`, `realized_r`, `valid_mask`, `filled`.

**Execution models.** `entry="close"` (default) fills at the trigger bar's
close. `entry="next_open"` fills at the NEXT bar's open plus adverse
`slippage` (pass `open_`) — the honest choice for a system that decides on a
completed bar and executes immediately after. `entry="limit"` models passive
fills: an order at `close -/+ limit_offset_atr * ATR`, valid `fill_window`
bars, with a conservative trade-through rule: a long fills only when the ask
trades below the limit, a short only when the bid trades above it (a touch is
not a fill). On the fill bar only the stop is checked - the bar's high and low
may have come before the fill, so a target there cannot be confirmed. Unfilled
orders return `outcome = 2` with `filled = False` — missed events, never losses.
A measured caution to carry with you: passive fills are adversely selected —
in our testing, deep limit orders realized only ~12% of their theoretical
cost savings, because they fill most reliably exactly when the move keeps
running against the position. Always compare execution modes on your own
events before assuming maker economics.

## 2. Weight events honestly

```python
from tsq07.events import average_uniqueness, ewma_regime_weights, combine_weights

w = combine_weights(
    average_uniqueness(lab["trigger"], lab["exit"], n_bars),
    ewma_regime_weights(bar_returns, lab["trigger"]),
)
```

- `average_uniqueness`: overlapping event windows share information; two fully
  overlapping events each get weight 0.5 so the model cannot double-count them.
- `ewma_regime_weights`: a strictly causal volatility state (expanding-median
  reference) down-weights events from erratic, jumpy periods.
- Weights scale gradients AND Hessians - retune `min_sum_hessian_in_leaf` after
  large weighting changes.

## 3. Validate without leakage

```python
from tsq07.events import PurgedTimeSeriesSplit, ev_threshold_curve

split = PurgedTimeSeriesSplit(n_splits=4, embargo_bars=96, walk_forward=False)
for train_ids, test_ids in split.split(lab["trigger"], lab["exit"]):
    ...
```

Because each label spans a window of time, ordinary time splits still leak.
`PurgedTimeSeriesSplit` removes any training event whose window overlaps the
test window (purge) and any that begins in the embargo zone right after it.

By default it is purged **k-fold**: each test block is trained on events from
both sides of it, including later ones. Set `walk_forward=True` to train each
block only on events that ended before it starts - the way the model is
actually deployed. Walk-forward skips the first block (it has no past).

Pick the decision threshold with `ev_threshold_curve(prob, realized_r)` -
maximizing **expected value per taken event**, not accuracy - and always select
`tau` on a held-back slice of *training* data, never on test.

## 4. Objectives

- `AsymmetricBinaryLoss(alpha)`: false positives (acting on a bad event) cost
  `alpha` times more than missed positives. Smooth everywhere, Hessian always
  positive. Note: as a custom objective, `predict()` returns raw scores - apply
  `tsq07.events.objectives.sigmoid`. Asymmetric training de-calibrates
  probabilities; prefer a symmetric model + EV threshold first.
- `MeanVarianceSurrogate(returns, lam)`: risk-adjusted fine-tuning. Train a
  base model, set its raw scores as `init_score`, then fine-tune with this
  objective; final score = base + fine-tune outputs.

## 5. Feature builders

- `basis_features(close, atr, trigger_idx, window, poly_degree, n_harmonics)`:
  orthogonal-polynomial trend + Fourier seasonality coefficients of the trailing
  window, scale-normalized. Interpretable shape descriptors; combine with
  `linear_tree=True`.
- `similarity_attention_features(X, label, realized_r, trigger_idx, exit_idx, ...)`:
  kernel attention over past **resolved** events - "what happened the last times
  the context looked like this". Causal by construction (an event enters memory
  only after its own outcome is known). **Gate it with the noise canary** (see
  [methodology.md](methodology.md)) before trusting it.

## 6. Leaf tools

- `leaf_stats` / `leaf_audit`: per-leaf outcome statistics; the audit reports the
  correlation between leaf confidence and outcome variance.
- `shrink_leaves_by_variance(booster, X, values, kappa)`: post-training version
  of the native `leaf_variance_penalty`, computable on any per-sample series.
- `scale_leaves_by_mean(booster, X, scale_values, kappa)`: damp leaves whose
  events came from extreme regimes (e.g. `scale_values = ATR`).

Both mutate the Booster in place via `Booster.set_leaf_output`.

## 7. All of it at once

```python
from tsq07.events import MetaLabelPipeline
from tsq07.events.pipeline import MetaLabelConfig

cfg = MetaLabelConfig(tp_mult=1.5, sl_mult=1.0, max_hold=12,
                      alpha=1.0, leaf_variance_penalty=2.0,
                      n_splits=4, embargo_bars=96, walk_forward=True)
pipe = MetaLabelPipeline(cfg).fit(bars, atr, trigger_idx, X,
                                  spread=cost_at_trigger, side=sides)

pipe.oos_ev_all_        # EV per event, taking every trigger (baseline)
pipe.oos_ev_filtered_   # EV per event above the threshold (honest, see below)
decision = pipe.decide(X_new)   # {"prob": ..., "take": ...}
```

`oos_ev_filtered_` judges each fold at a threshold chosen on the *other*
folds' predictions (earlier folds only with `walk_forward=True`), so no fold
picks its own threshold. `pipe.tau_` - the threshold `decide` uses - is
chosen on all out-of-sample predictions.

## 8. Uncertainty, calibration, and guaranteed thresholds

```python
from tsq07.events import (virtual_ensemble_predict, platt_calibrate, apply_platt,
                          precision_guaranteed_threshold, time_decay_weights)

# epistemic uncertainty from ONE booster - no retraining:
ve = virtual_ensemble_predict(booster, X_new, n_slices=8)
confident = ve["std"] < np.quantile(ve["std"], 0.8)   # act only where the model is stable

# recalibrate scores on a purged validation slice:
a, b = platt_calibrate(raw_val_scores, y_val)
prob = apply_platt(raw_live_scores, a, b)

# a threshold whose precision is GUARANTEED, not estimated:
res = precision_guaranteed_threshold(prob_cal, y_cal,
                                     target_precision=0.6, confidence=0.9)
# res is None when the promise is unreachable - the honest answer.

# emphasize recent history when regimes drift:
w = combine_weights(w, time_decay_weights(event_times, halflife=180 * 86400))
```

- `virtual_ensemble_predict` measures the disagreement between staged
  sub-ensembles of a single model; regions where late boosting keeps revising
  its answer are regions to distrust.
- `platt_calibrate` uses a safeguarded (standardized, line-searched) Newton
  fit; calibrate on held-out data only.
- `precision_guaranteed_threshold` tries up to `n_candidates` (default 20)
  thresholds fixed in advance from the scores, and returns the lowest whose
  exact binomial (Clopper-Pearson) lower bound on precision clears your target.
  The bounds are Bonferroni-corrected for the number of candidates, so the
  chance of returning a threshold whose true precision is below target stays
  within `1 - confidence`. It assumes future events resemble the calibration
  set; recalibrate when regimes change.
