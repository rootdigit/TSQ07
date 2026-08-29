# Quick start

## Train, predict, save, load

```python
import numpy as np
import tsq07 as tsq

rng = np.random.default_rng(7)
X = rng.normal(size=(10_000, 20))
y = ((X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=1.0, size=10_000)) > 0).astype(float)

params = {
    "objective": "binary",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.9,
    "verbose": -1,
    "seed": 7,
    "deterministic": True,   # bit-reproducible runs (pair with fixed num_threads)
}
train_set = tsq.Dataset(X, label=y)      # weight=, feature_name=, categorical_feature= also supported
booster = tsq.train(params, train_set, num_boost_round=200)

prob = booster.predict(X)                # probabilities for objective="binary"
raw = booster.predict(X, raw_score=True)
leaves = booster.predict(X, pred_leaf=True)

booster.save_model("model.txt")
loaded = tsq.Booster(model_file="model.txt")
```

## Validation sets and early stopping

```python
d_train = tsq.Dataset(X[:8000], label=y[:8000])
d_valid = tsq.Dataset(X[8000:], label=y[8000:], reference=d_train)
booster = tsq.train(
    dict(params, metric="binary_logloss"),
    d_train,
    num_boost_round=1000,
    valid_sets=[d_valid],
    callbacks=[tsq.early_stopping(50), tsq.log_evaluation(100)],
)
```

## TSQ-07 engine extensions

All default-off; see [parameters.md](parameters.md) for the math and tuning ranges.

```python
params = {
    "objective": "binary",
    "num_leaves": 31,
    "langevin_noise": 0.1,                # gradient-noise regularization
    "gradient_clip_quantile": 0.98,       # robust boosting vs outlier outcomes
    "leaf_variance_penalty": 2.0,         # damp leaves built from inconsistent labels
    "feature_attention_temperature": 0.1, # concentrate splits on proven features
}
```

## scikit-learn style API

```python
from tsq07 import TSQ07Classifier   # requires scikit-learn installed

clf = TSQ07Classifier(num_leaves=31, learning_rate=0.05, n_estimators=200,
                      leaf_variance_penalty=2.0)
clf.fit(X, y)
proba = clf.predict_proba(X)[:, 1]
```

`TSQ07Regressor`, `TSQ07Ranker`, and Dask variants (`DaskTSQ07Classifier`, ...)
follow the same pattern.

## Custom objectives

Pass a callable as `params["objective"]`. The callable receives **raw scores**
and the training `Dataset`, and returns `(gradient, hessian)` per sample. Two
things to remember on this path:

1. `predict()` returns raw scores - apply the sigmoid yourself.
2. Engine-side gradient hooks (`langevin_noise`) do not apply, since gradients
   come from your code - add noise inside your objective if you want it.

```python
from tsq07.events import AsymmetricBinaryLoss
from tsq07.events.objectives import sigmoid

params = {"objective": AsymmetricBinaryLoss(alpha=3.0), "num_leaves": 15, "verbose": -1}
booster = tsq.train(params, train_set, num_boost_round=150)
prob = sigmoid(booster.predict(X))
```

## Command-line trainer

```sh
./tsq07 config=train.conf data=train.tsv objective=binary num_leaves=31 output_model=model.txt
```
