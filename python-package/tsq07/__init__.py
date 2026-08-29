# coding: utf-8
"""TSQ-07 gradient-boosted decision tree engine."""

from pathlib import Path

# .basic is intentionally loaded as early as possible, to dlopen() lib_tsq07.{dll,dylib,so}
# and its dependencies as early as possible
from .basic import Booster, Dataset, EvalResult, Sequence, register_logger
from .callback import EarlyStopException, early_stopping, log_evaluation, record_evaluation, reset_parameter
from .engine import CVBooster, cv, train

try:
    from .sklearn import TSQ07Classifier, TSQ07Model, TSQ07Ranker, TSQ07Regressor
except ImportError:
    pass
try:
    from .plotting import create_tree_digraph, plot_importance, plot_metric, plot_split_value_histogram, plot_tree
except ImportError:
    pass
try:
    from .dask import DaskTSQ07Classifier, DaskTSQ07Ranker, DaskTSQ07Regressor
except ImportError:
    pass


_version_path = Path(__file__).resolve().parent / "VERSION.txt"
if _version_path.is_file():
    __version__ = _version_path.read_text(encoding="utf-8").strip()

__all__ = [
    "Dataset",
    "Booster",
    "CVBooster",
    "Sequence",
    "register_logger",
    "train",
    "cv",
    "TSQ07Model",
    "TSQ07Regressor",
    "TSQ07Classifier",
    "TSQ07Ranker",
    "DaskTSQ07Regressor",
    "DaskTSQ07Classifier",
    "DaskTSQ07Ranker",
    "log_evaluation",
    "record_evaluation",
    "reset_parameter",
    "early_stopping",
    "EarlyStopException",
    "EvalResult",
    "plot_importance",
    "plot_split_value_histogram",
    "plot_metric",
    "plot_tree",
    "create_tree_digraph",
]
