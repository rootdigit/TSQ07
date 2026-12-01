# coding: utf-8
"""Tests for the native TSQ-07 engine extensions."""

import numpy as np
import pytest

import tsq07 as tsq
from tsq07.events import AsymmetricBinaryLoss

BASE = {"num_leaves": 15, "verbose": -1, "seed": 1, "deterministic": True, "num_threads": 1}


@pytest.fixture(scope="module")
def binary_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 8))
    y = (X[:, 0] + 0.8 * rng.normal(size=2000) > 0).astype(float)
    return X, y


def _fit(X, y, params, rounds=30):
    return tsq.train(params, tsq.Dataset(X, label=y), num_boost_round=rounds)


def test_extensions_off_is_bit_identical(binary_data):
    X, y = binary_data
    plain = _fit(X, y, {**BASE, "objective": "binary"}).predict(X)
    off = _fit(X, y, {**BASE, "objective": "binary", "langevin_noise": 0.0, "gradient_clip_quantile": 0.0,
                      "leaf_variance_penalty": 0.0, "feature_attention_temperature": 0.0}).predict(X)
    np.testing.assert_array_equal(plain, off)


@pytest.mark.parametrize("param", [{"langevin_noise": 0.5}, {"gradient_clip_quantile": 0.5}])
def test_gradient_hooks_change_builtin_objective(binary_data, param):
    X, y = binary_data
    plain = _fit(X, y, {**BASE, "objective": "binary"}).predict(X)
    hooked = _fit(X, y, {**BASE, "objective": "binary", **param}).predict(X)
    assert not np.allclose(plain, hooked)


@pytest.mark.parametrize("param", [{"langevin_noise": 0.5}, {"gradient_clip_quantile": 0.5}])
def test_gradient_hooks_apply_to_custom_objective(binary_data, param):
    X, y = binary_data
    obj = AsymmetricBinaryLoss(2.0)
    plain = _fit(X, y, {**BASE, "objective": obj}).predict(X)
    hooked = _fit(X, y, {**BASE, "objective": obj, **param}).predict(X)
    assert not np.allclose(plain, hooked)


def test_custom_objective_noise_is_reproducible(binary_data):
    X, y = binary_data
    params = {**BASE, "objective": AsymmetricBinaryLoss(2.0), "langevin_noise": 0.5, "gradient_clip_quantile": 0.9}
    np.testing.assert_array_equal(_fit(X, y, params).predict(X), _fit(X, y, params).predict(X))


def test_custom_objective_clip_matches_builtin_when_objectives_agree(binary_data):
    # AsymmetricBinaryLoss(1.0) is plain log-loss, so with boost_from_average off
    # it must train the same model as the built-in objective, hooks included
    X, y = binary_data
    hooks = {"gradient_clip_quantile": 0.8, "langevin_noise": 0.3, "boost_from_average": False}
    builtin = _fit(X, y, {**BASE, "objective": "binary", **hooks}).predict(X, raw_score=True)
    custom = _fit(X, y, {**BASE, "objective": AsymmetricBinaryLoss(1.0), **hooks}).predict(X)
    np.testing.assert_allclose(builtin, custom, rtol=1e-5, atol=1e-6)


def test_leaf_variance_penalty_multiclass_does_not_depend_on_class_numbering():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1500, 6))
    y = rng.integers(0, 3, size=1500).astype(float)
    y[X[:, 1] > 0.5] = 0
    relabel = np.array([2.0, 0.0, 1.0])  # 0->2, 1->0, 2->1
    params = {**BASE, "objective": "multiclass", "num_class": 3, "leaf_variance_penalty": 5.0}
    p_orig = _fit(X, y, params).predict(X)
    p_relabeled = _fit(X, relabel[y.astype(int)], params).predict(X)
    # column j of the relabeled model is old class relabel^-1(j)
    np.testing.assert_allclose(p_orig, p_relabeled[:, [2, 0, 1]], atol=1e-10)


def test_leaf_variance_penalty_damps_binary_scores(binary_data):
    X, y = binary_data
    params = {**BASE, "objective": "binary", "boost_from_average": False}
    plain = _fit(X, y, params).predict(X, raw_score=True)
    damped = _fit(X, y, {**params, "leaf_variance_penalty": 8.0}).predict(X, raw_score=True)
    assert np.abs(damped).mean() < np.abs(plain).mean()


def test_extension_params_roundtrip_through_model_string(binary_data):
    X, y = binary_data
    params = {**BASE, "objective": "binary", "langevin_noise": 0.1, "gradient_clip_quantile": 0.95,
              "leaf_variance_penalty": 2.0, "feature_attention_temperature": 0.2}
    booster = _fit(X, y, params, rounds=5)
    text = booster.model_to_string()
    for name, value in (("langevin_noise", "0.1"), ("gradient_clip_quantile", "0.95"),
                        ("leaf_variance_penalty", "2"), ("feature_attention_temperature", "0.2")):
        assert f"[{name}: {value}]" in text
    reloaded = tsq.Booster(model_str=text)
    np.testing.assert_allclose(reloaded.predict(X), booster.predict(X))
