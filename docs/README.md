# TSQ-07 Documentation

| Guide | What it covers |
|---|---|
| [Installation](installation.md) | Building the engine and installing the Python package |
| [Quick start](quickstart.md) | Training, predicting, saving/loading, sklearn-style API |
| [Engine parameters](parameters.md) | The TSQ-07 extension parameters in depth: `langevin_noise`, `gradient_clip_quantile`, `leaf_variance_penalty`, `feature_attention_temperature` |
| [Event toolkit](events-toolkit.md) | `tsq07.events` end to end: labeling, weighting, validation, objectives, features, leaf tools, pipeline |
| [Methodology](methodology.md) | The validation rules that keep results honest: leakage control, threshold discipline, placebo and canary tests |

The engine accepts every standard GBDT parameter (`num_leaves`, `learning_rate`,
`min_data_in_leaf`, `feature_fraction`, `lambda_l1/l2`, `linear_tree`,
`monotone_constraints`, ...) plus the TSQ-07 extensions documented here. All
extensions default to off, and with them off the engine's behavior is exactly its
classical baseline.
