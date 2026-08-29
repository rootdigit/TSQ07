# TSQ-07 engine parameters

These four parameters are native C++ extensions. Each defaults to `0.0`
(disabled), and with all of them disabled the engine is bit-identical to its
classical baseline. They apply to the CPU tree learners (serial, feature/data/
voting parallel, GPU); the experimental CUDA learner ignores them.

---

## `langevin_noise`

**What it does.** Each boosting iteration, zero-mean Gaussian noise is added to
every gradient before the tree is grown:

```
g_i  <-  g_i + N(0, sigma)        with  sigma = langevin_noise * RMS(g)
```

The noise scale tracks the current iteration's gradient RMS, so its relative
strength stays constant as residuals shrink. Sampling is seeded from
`(seed, iteration)`, so runs are exactly reproducible.

**Why.** With noisy labels (real-world outcome data especially), later boosting
iterations increasingly fit label noise. Gradient noise makes the ensemble
sample around the loss surface instead of descending into memorization -
a stochastic-regularization effect that shows up directly as a smaller
train/validation gap.

**Measured.** On a 39k-event benchmark corpus with purged validation: best OOS
log-loss of all configs and a 24% smaller overfitting gap (combined with
`leaf_variance_penalty`). On small noisy samples (n=300, 40 noise features):
~5% better validation loss at `0.5`.

**Tuning.** Try `0.05 - 0.5`. Larger values slow convergence (add rounds).
Applies to built-in objectives only - a custom Python objective computes its
own gradients, so add noise there if needed.

---

## `gradient_clip_quantile`

**What it does.** Each iteration, gradients are clipped to the chosen quantile
of their absolute values:

```
T = quantile(|g|, q)        g_i <- clip(g_i, -T, +T)
```

**Why.** A single extreme-outcome sample produces an outsized gradient that can
bend whole trees around it. Quantile clipping is robust boosting: the outlier
still participates, but with a bounded voice. Unlike winsorizing the labels,
it adapts every iteration to the current residual scale.

**Verified.** On a regression task with 1% extreme label outliers, `q = 0.95`
strictly reduces validation error versus unclipped training.

**Tuning.** Typical `0.95 - 0.995`. `0.0` disables; values `>= 1.0` are treated
as disabled. Applies to built-in objectives on CPU boosting; runs before
`langevin_noise` when both are set.

---

## `leaf_variance_penalty`

**What it does.** After a tree is fully grown, every leaf output is rescaled:

```
w_leaf  <-  w_leaf / (1 + nu * Var(label in leaf))
```

The damping applies to the residual fitting step, never to the global prior
(`boost_from_average`), so probabilities are not dragged toward 0.5 globally.
A pure leaf (label variance 0) is untouched.

**Why.** A leaf whose samples are an inconsistent mix of positive and negative
outcomes is an unreliable cluster - it should speak with a quieter voice. For
binary labels the variance is `p(1-p)` (impurity); when training on continuous
outcomes (e.g. realized R-multiples), it directly penalizes outcome variance
inside the leaf.

**Tuning.** Binary labels: variance is at most 0.25, so `nu` in `2 - 20` gives
mild-to-strong damping (`nu=8` on a 50/50 leaf scales it by 1/3). Continuous
targets: scale `nu` to `1 / Var(target)`.

---

## `feature_attention_temperature`

**What it does.** The learner keeps a running total of split gain earned by
each feature across the boosting run. Before each new tree, it converts the
gain shares into softmax attention weights:

```
w_f = num_features * softmax(share_f / T)
```

and multiplies every candidate split's gain by its feature's weight during
split selection. Low `T` -> sharp attention (proven features dominate);
high `T` -> uniform (no effect).

**Why.** With many weak or noisy features, split selection is a repeated
multiple-comparison against noise. Attention concentrates the search on
features that have demonstrated gain, suppressing lucky noise splits.

**Cautions.** This is a rich-get-richer dynamic: if an early split locks onto
a spurious feature, attention amplifies it. Use it when a symmetric baseline
has already shown genuine discrimination, not as a first resort. Reported
split gains (feature importance) include the attention scaling, so the
attended feature's importance reads inflated.

**Tuning.** Try `0.05 - 0.5`. Verified behavior: at `T=0.05` on data with two
informative and eighteen noise features, gain importance concentrates on
exactly the informative pair.

---

## Interactions and determinism

- The extensions compose; in corpus testing, `langevin_noise=0.1` +
  `leaf_variance_penalty=2` was the best-generalizing combination.
- For exactly reproducible experiments set `deterministic=true`, a fixed
  `seed`, and a fixed `num_threads`.
- All three parameters round-trip through model files and appear in
  `Booster.model_to_string()`.
