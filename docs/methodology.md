# Methodology: keeping results honest

Event-outcome data punishes sloppy evaluation harder than almost any other
domain: labels overlap in time, costs decide marginal outcomes, and every
tuning attempt is a chance to fit noise. These are the rules the toolkit is
built around. Each one exists because violating it produced a convincing -
and false - result in testing.

## 1. Costs live inside the labels

Never label events on mid-prices and subtract costs later. Pass the real
per-event cost into `triple_barrier_labels(spread=...)` so the barriers
themselves are cost-adjusted. If your data source's cost regime changed over
time (recording conventions, fee structures), split the history and never mix
regimes in one training set - a model shown a cost proxy will happily learn to
sort *eras* instead of events.

## 2. Overlap defines leakage, not order

A label created at time `t` is not known until its barrier resolves at
`t + k`. Any validation split that ignores this leaks:

- use `PurgedTimeSeriesSplit` (purge + embargo), and
- weight training events by `average_uniqueness` so overlapping labels do not
  masquerade as independent evidence.

## 3. Thresholds are chosen on training data only

Selecting the PASS threshold on pooled out-of-sample predictions quietly
converts your test set into a tuning set. The pattern used throughout:

1. split the training period, keeping the last 15-20% as a tail;
2. purge events whose windows cross the boundary;
3. fit on the head, pick `tau` from `ev_threshold_curve` on the tail;
4. refit on the full training period with `tau` frozen.

## 4. The placebo test for selection skill

A filter that keeps `k` of `n` events will show a different EV than the full
set by luck alone. Compare the model's selection LIFT against the distribution
of ~2,000 random same-size subsets; report the percentile. If the model's lift
is not in the tail, the filter has not demonstrated skill - whatever the point
estimate says.

## 5. The noise canary for memory features

Any feature that summarizes **past outcomes** (attention over history, rolling
success rates) must pass this gate: rebuild the feature with past outcomes
replaced by random noise, retrain, and re-evaluate. If the model performs
similarly with noise-built features, the "signal" was serial-correlation
memorization, not information. Smooth, slowly-varying features are the usual
offenders - they let trees memorize fold-local time structure.

## 6. Pre-register, then look once

Decide configurations, selection rules, and success criteria before running;
run everything; report everything, including the configurations that lost. A
final untouched holdout period is opened once, for the chosen configuration
only - a holdout consulted twice is a validation set.

## 7. Regularize only after signal exists

The engine's anti-overfitting parameters (`langevin_noise`,
`leaf_variance_penalty`, `feature_attention_temperature`) protect real signal
from noise; they cannot create signal. Establish that a plain symmetric model
shows canary-surviving, placebo-beating discrimination first, then tune the
regularizers. The same goes for asymmetric objectives: applied to a no-signal
problem, they amplify noise selection rather than precision.

## 8. Sample size beats model sophistication

As a rule of thumb, tens of features need thousands of events. If the event
count is small, shrink the model (fewer leaves, higher `min_data_in_leaf`,
fewer features) before reaching for more machinery - and treat any richly
parameterized result on a small corpus as unproven by default.
