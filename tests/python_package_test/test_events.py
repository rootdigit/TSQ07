# coding: utf-8
"""Tests for the tsq07.events toolkit."""

import numpy as np
import pytest

from tsq07.events import (
    MetaLabelPipeline,
    PurgedTimeSeriesSplit,
    average_uniqueness,
    ev_threshold_curve,
    precision_guaranteed_threshold,
    synthetic_market_bars,
    triple_barrier_labels,
    wilder_atr,
)
from tsq07.events.labeling import (
    OUTCOME_SL,
    OUTCOME_TIMEOUT,
    OUTCOME_TP,
    OUTCOME_UNFILLED,
    build_features,
    momentum_triggers,
)
from tsq07.events.pipeline import MetaLabelConfig


def _flat_bars(n=30, price=100.0, wick=0.2):
    close = np.full(n, price)
    return close + wick, close - wick, close.copy()


# --------------------------------------------------------------------------- labeling


def test_take_profit_and_stop_loss_r_multiples():
    high, low, close = _flat_bars()
    atr = np.ones(len(close))
    high[7] = 102.0  # long target 100 + 1.5 = 101.5
    lab = triple_barrier_labels(high, low, close, np.array([5]), atr, tp_mult=1.5, sl_mult=1.0, max_hold=5)
    assert lab["outcome"][0] == OUTCOME_TP
    assert lab["exit"][0] == 7
    assert lab["realized_r"][0] == pytest.approx(1.5)

    high, low, close = _flat_bars()
    low[6] = 98.5  # long stop 100 - 1 = 99
    lab = triple_barrier_labels(high, low, close, np.array([5]), atr, max_hold=5)
    assert lab["outcome"][0] == OUTCOME_SL
    assert lab["label"][0] == 0
    assert lab["realized_r"][0] == pytest.approx(-1.0)


def test_stop_loss_pays_slippage():
    high, low, close = _flat_bars()
    atr = np.ones(len(close))
    low[6] = 98.0
    lab = triple_barrier_labels(high, low, close, np.array([5]), atr, max_hold=5, slippage=0.1)
    # entry 100.1 (slippage), stop 99.1, stop fill 99.1 - 0.1 = 99.0 -> -1.1R
    assert lab["realized_r"][0] == pytest.approx(-1.1)


def test_stop_loss_gap_fills_at_open():
    high, low, close = _flat_bars()
    open_ = close.copy()
    atr = np.ones(len(close))
    open_[6], low[6], high[6] = 97.0, 96.8, 97.2  # bar opens below the 99 stop
    lab = triple_barrier_labels(high, low, close, np.array([5]), atr, max_hold=5, open_=open_)
    assert lab["outcome"][0] == OUTCOME_SL
    assert lab["realized_r"][0] == pytest.approx(-3.0)
    # without open prices the gap cannot be seen and the stop fills at its price
    lab = triple_barrier_labels(high, low, close, np.array([5]), atr, max_hold=5)
    assert lab["realized_r"][0] == pytest.approx(-1.0)


def test_timeout_labeled_by_sign_of_net_return():
    high, low, close = _flat_bars()
    atr = np.ones(len(close))
    close[10] = 100.5
    lab = triple_barrier_labels(high, low, close, np.array([5]), atr, max_hold=5, spread=0.2)
    # entry at ask 100.1, exit at bid 100.4 -> +0.3R
    assert lab["outcome"][0] == OUTCOME_TIMEOUT
    assert lab["label"][0] == 1
    assert lab["realized_r"][0] == pytest.approx(0.3)


@pytest.mark.parametrize(("price_basis", "entry_long", "entry_short"), [("mid", 100.1, 99.9), ("bid", 100.2, 100.0)])
def test_price_basis_sets_market_entry(price_basis, entry_long, entry_short):
    high, low, close = _flat_bars()
    atr = np.ones(len(close))
    close[10] = 100.0
    for side, entry_px in ((1, entry_long), (-1, entry_short)):
        lab = triple_barrier_labels(high, low, close, np.array([5]), atr, side=side, max_hold=5,
                                    spread=0.2, price_basis=price_basis)
        # timeout at close 100: long sells at the bid, short buys at the ask
        bid, ask = (99.9, 100.1) if price_basis == "mid" else (100.0, 100.2)
        expected = (bid - entry_px) if side == 1 else (entry_px - ask)
        assert lab["realized_r"][0] == pytest.approx(expected)


def test_limit_fill_rule_is_symmetric_for_long_and_short():
    # mid bars, spread 0.4: a long limit at 99.5 fills once the ASK (low + 0.2)
    # is below it; a short limit at 100.5 once the BID (high - 0.2) is above it
    high, low, close = _flat_bars()
    atr = np.ones(len(close))
    kw = {"entry": "limit", "limit_offset_atr": 0.5, "fill_window": 1, "max_hold": 5, "spread": 0.4}
    low[6] = 99.25  # ask low 99.45 < 99.5 -> fills
    assert triple_barrier_labels(high, low, close, np.array([5]), atr, side=1, **kw)["filled"][0]
    low[6] = 99.35  # ask low 99.55 -> no fill
    assert not triple_barrier_labels(high, low, close, np.array([5]), atr, side=1, **kw)["filled"][0]
    high, low, close = _flat_bars()
    high[6] = 100.75  # bid high 100.55 > 100.5 -> fills
    assert triple_barrier_labels(high, low, close, np.array([5]), atr, side=-1, **kw)["filled"][0]
    high[6] = 100.65  # bid high 100.45 -> no fill
    assert not triple_barrier_labels(high, low, close, np.array([5]), atr, side=-1, **kw)["filled"][0]


def test_limit_fill_bar_cannot_take_profit():
    high, low, close = _flat_bars()
    atr = np.ones(len(close))
    high[6], low[6], close[6] = 102.0, 99.0, 99.2  # fills at 99.5 and touches the 101 target
    lab = triple_barrier_labels(high, low, close, np.array([5]), atr, tp_mult=1.5, sl_mult=1.0, max_hold=5,
                                entry="limit", limit_offset_atr=0.5, fill_window=3)
    assert lab["filled"][0]
    assert not (lab["outcome"][0] == OUTCOME_TP and lab["exit"][0] == 6)


def test_unfilled_limit_orders_are_flagged():
    high, low, close = _flat_bars()
    atr = np.ones(len(close))
    lab = triple_barrier_labels(high, low, close, np.array([5]), atr, entry="limit", limit_offset_atr=2.0,
                                fill_window=2, max_hold=5)
    assert not lab["filled"][0]
    assert lab["outcome"][0] == OUTCOME_UNFILLED


def test_invalid_arguments_raise():
    high, low, close = _flat_bars()
    atr = np.ones(len(close))
    with pytest.raises(ValueError, match="price_basis"):
        triple_barrier_labels(high, low, close, np.array([5]), atr, price_basis="ask")
    with pytest.raises(ValueError, match="max_hold"):
        triple_barrier_labels(high, low, close, np.array([5]), atr, max_hold=0)
    with pytest.raises(ValueError, match="open_"):
        triple_barrier_labels(high, low, close, np.array([5]), atr, entry="next_open")


def test_wilder_atr_warmup_is_nan():
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(size=50))
    atr = wilder_atr(close + 0.5, close - 0.5, close, period=14)
    assert np.isnan(atr[:14]).all()
    assert np.isfinite(atr[14:]).all()


# --------------------------------------------------------------------------- weights


def test_average_uniqueness():
    w = average_uniqueness(np.array([0, 0, 10]), np.array([4, 4, 12]), n_bars=20)
    np.testing.assert_allclose(w, [0.5, 0.5, 1.0])


# --------------------------------------------------------------------------- validation


@pytest.fixture(scope="module")
def event_windows():
    rng = np.random.default_rng(3)
    trig = np.sort(rng.choice(5000, size=400, replace=False))
    ext = trig + rng.integers(1, 30, size=400)
    return trig, ext


def test_kfold_split_purges_and_embargoes(event_windows):
    trig, ext = event_windows
    splits = list(PurgedTimeSeriesSplit(n_splits=4, embargo_bars=50).split(trig, ext))
    assert len(splits) == 4
    for train_ids, test_ids in splits:
        t_start, t_end = trig[test_ids].min(), ext[test_ids].max()
        assert not set(train_ids) & set(test_ids)
        assert not np.any((trig[train_ids] <= t_end) & (ext[train_ids] >= t_start))
        assert not np.any((trig[train_ids] > t_end) & (trig[train_ids] <= t_end + 50))
    assert any(trig[tr].max() > trig[te].max() for tr, te in splits)  # k-fold uses later events


def test_walk_forward_split_trains_on_the_past_only(event_windows):
    trig, ext = event_windows
    splits = list(PurgedTimeSeriesSplit(n_splits=4, walk_forward=True).split(trig, ext))
    assert len(splits) == 3  # the first block has no past
    for train_ids, test_ids in splits:
        assert len(train_ids) > 0
        assert ext[train_ids].max() < trig[test_ids].min()


def test_ev_threshold_curve_prefers_profitable_threshold():
    prob = np.linspace(0, 1, 400)
    r = np.where(prob > 0.6, 1.0, -1.0)
    curve = ev_threshold_curve(prob, r, min_events=20)
    assert curve["tau_star"] >= 0.6
    assert curve["ev"][curve["taus"] == curve["tau_star"]][0] == pytest.approx(1.0)


# --------------------------------------------------------------------------- guaranteed thresholds


def test_precision_guarantee_holds_when_target_is_unreachable():
    # true precision 0.58 everywhere: a 0.60 promise at 90% confidence may be
    # (wrongly) given in at most ~10% of calibration sets
    promised = 0
    trials = 300
    for k in range(trials):
        rng = np.random.default_rng(100 + k)
        prob = rng.random(800)
        y = (rng.random(800) < 0.58).astype(float)
        promised += precision_guaranteed_threshold(prob, y, target_precision=0.6, confidence=0.9) is not None
    assert promised / trials <= 0.10


def test_precision_guarantee_found_for_strong_model():
    rng = np.random.default_rng(7)
    prob = rng.random(1000)
    y = (rng.random(1000) < 0.3 + 0.6 * prob).astype(float)
    res = precision_guaranteed_threshold(prob, y, target_precision=0.6, confidence=0.9)
    assert res is not None
    take = prob >= res["tau"]
    assert take.sum() == res["taken"]
    assert y[take].sum() == res["successes"]


def test_precision_guarantee_respects_ties():
    prob = np.repeat([0.9, 0.5, 0.1], 100)
    y = np.r_[np.ones(100), np.ones(60), np.zeros(140)]
    res = precision_guaranteed_threshold(prob, y, target_precision=0.7, confidence=0.9, min_taken=20)
    assert res is not None
    assert res["taken"] == int((prob >= res["tau"]).sum())


# --------------------------------------------------------------------------- pipeline


@pytest.mark.parametrize("walk_forward", [False, True])
def test_pipeline_smoke(walk_forward):
    bars = synthetic_market_bars(n_bars=12000, seed=11)
    atr = wilder_atr(bars["high"], bars["low"], bars["close"])
    trig = momentum_triggers(bars["close"])
    X = build_features(bars, atr, trig)
    cfg = MetaLabelConfig(n_splits=4, num_boost_round=40, walk_forward=walk_forward)
    pipe = MetaLabelPipeline(cfg).fit(bars, atr, trig, X)
    assert np.isfinite(pipe.oos_ev_all_)
    assert pipe.oos_tau_by_fold_
    assert 0.0 < pipe.tau_ < 1.0
    decision = pipe.decide(X[:10])
    assert decision["prob"].shape == (10,)
    assert decision["take"].dtype == bool
