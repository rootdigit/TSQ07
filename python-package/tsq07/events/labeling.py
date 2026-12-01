# coding: utf-8
"""Triple-barrier labeling with spread-aware barriers, plus test data generation."""

from typing import Dict, Optional, Union

import numpy as np

OUTCOME_TP = 1
OUTCOME_TIMEOUT = 0
OUTCOME_SL = -1
OUTCOME_UNFILLED = 2


def wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Wilder-smoothed Average True Range. First ``period`` values are NaN."""
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    n = len(close)
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    prev_close = close[:-1]
    tr[1:] = np.maximum.reduce([high[1:] - low[1:], np.abs(high[1:] - prev_close), np.abs(low[1:] - prev_close)])
    atr = np.full(n, np.nan)
    if n <= period:
        return atr
    atr[period] = tr[1 : period + 1].mean()
    for t in range(period + 1, n):
        atr[t] = (atr[t - 1] * (period - 1) + tr[t]) / period
    return atr


def triple_barrier_labels(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    trigger_idx: np.ndarray,
    atr: np.ndarray,
    side: Union[int, np.ndarray] = 1,
    tp_mult: float = 1.5,
    sl_mult: float = 1.0,
    max_hold: int = 12,
    spread: Union[float, np.ndarray] = 0.0,
    entry: str = "close",
    slippage: float = 0.0,
    open_: Optional[np.ndarray] = None,
    limit_offset_atr: float = 0.0,
    fill_window: int = 3,
    price_basis: str = "mid",
) -> Dict[str, np.ndarray]:
    """Label event triggers with the triple-barrier method.

    Within a candle the STOP is checked before the TARGET (conservative
    rule). Timeouts are labeled by the SIGN of the net return at expiry, so
    an event that expires with a positive net return is not recorded as a
    loss.

    Prices and the spread: ``price_basis`` says what the bar prices are.
    With ``"mid"`` (default) they are mid prices: the ask is
    ``price + spread/2`` and the bid is ``price - spread/2``. With ``"bid"``
    they are bid prices, as in most FX/CFD feeds: the bid is the price itself
    and the ask is ``price + spread``. Longs always buy at the ask and sell at
    the bid; shorts sell at the bid and buy back at the ask - for every entry
    mode and every exit. ``spread`` may be a scalar or a per-trigger array
    (e.g. the recorded bar spread at each trigger, in price units) aligned
    with ``trigger_idx``.

    Exits: the target is a limit order and fills at the target price. The
    stop is a stop order: it fills at the stop price, or at the bar's open
    when the bar gaps through it (gaps are modeled only when ``open_`` is
    given), worsened by ``slippage``. A stop-out can therefore cost more than
    1R. A timeout exits at the last bar's close as a market order, also
    worsened by ``slippage``.

    Entry: with ``entry="close"`` (default) the fill is the trigger bar's
    close. With ``entry="next_open"`` the fill is the NEXT bar's open (pass
    ``open_``) - the honest model for a system that decides on a completed
    bar and executes immediately after; barriers are anchored to that fill,
    and the entry bar itself can hit them. ``slippage`` is an adverse price
    adjustment added to market fills on top of the spread.

    ``entry="limit"`` models passive (maker) execution: a limit order at
    ``close -/+ limit_offset_atr * ATR`` (long/short), valid ``fill_window``
    bars. Conservative fill rule: a long fills only when the ASK trades
    below the limit, a short only when the BID trades above it (a touch is
    not a fill). The fill price is the limit itself, so neither spread nor
    slippage is paid on entry. Barriers anchor to the fill price and the
    vertical barrier counts from the fill bar. On the fill bar only the stop
    is checked (pessimistic): the bar's high and low may have come before the
    fill, so a target there cannot be confirmed. Unfilled orders are returned
    with ``outcome = 2`` and ``filled = False`` - exclude them via the
    ``filled`` mask; they are missed events, not losses.

    Returns a dict of aligned arrays over the VALID triggers:
    ``trigger`` (bar index), ``label`` (1/0), ``outcome`` (1 TP, -1 SL,
    0 timeout, 2 unfilled), ``exit`` (bar index), ``realized_r`` (signed
    R-multiple, risk unit = ``sl_mult * atr``), ``filled`` (bool),
    ``valid_mask`` (mask into the original ``trigger_idx``).
    """
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    atr = np.asarray(atr, dtype=np.float64)
    trigger_idx = np.asarray(trigger_idx, dtype=np.int64)
    n = len(close)
    sides = np.full(len(trigger_idx), side, dtype=np.int64) if np.isscalar(side) else np.asarray(side, dtype=np.int64)
    spreads = (
        np.full(len(trigger_idx), float(spread), dtype=np.float64)
        if np.isscalar(spread)
        else np.asarray(spread, dtype=np.float64)
    )
    if len(spreads) != len(trigger_idx):
        raise ValueError(f"spread array length {len(spreads)} != number of triggers {len(trigger_idx)}")
    if entry not in ("close", "next_open", "limit"):
        raise ValueError("entry must be 'close', 'next_open' or 'limit'")
    if price_basis not in ("mid", "bid"):
        raise ValueError("price_basis must be 'mid' or 'bid'")
    if max_hold < 1:
        raise ValueError("max_hold must be >= 1")
    if entry == "next_open" and open_ is None:
        raise ValueError("entry='next_open' requires the open_ price array")
    if open_ is not None:
        open_ = np.asarray(open_, dtype=np.float64)
        if len(open_) != n:
            raise ValueError(f"open_ length {len(open_)} != number of bars {n}")
    if entry == "limit" and fill_window < 1:
        raise ValueError("fill_window must be >= 1")

    horizon = max_hold + (fill_window if entry == "limit" else 0)
    safe_idx = np.clip(trigger_idx, 0, n - 1)
    valid = (trigger_idx >= 0) & (trigger_idx + horizon < n) & np.isfinite(atr[safe_idx]) & (atr[safe_idx] > 0)
    t_idx = trigger_idx[valid]
    t_sides = sides[valid]
    t_spreads = spreads[valid]

    m = len(t_idx)
    label = np.zeros(m, dtype=np.int64)
    outcome = np.zeros(m, dtype=np.int64)
    exit_idx = np.zeros(m, dtype=np.int64)
    realized_r = np.zeros(m, dtype=np.float64)
    filled = np.ones(m, dtype=bool)

    for i in range(m):
        t = t_idx[i]
        long_ = t_sides[i] >= 0
        a = atr[t]
        risk = sl_mult * a
        # offsets from a bar price to the bid and the ask
        if price_basis == "mid":
            bid_off, ask_off = -t_spreads[i] / 2.0, t_spreads[i] / 2.0
        else:
            bid_off, ask_off = 0.0, t_spreads[i]

        if entry == "limit":
            limit_price = close[t] - limit_offset_atr * a if long_ else close[t] + limit_offset_atr * a
            fill_bar = -1
            for f in range(t + 1, t + fill_window + 1):
                if long_ and low[f] + ask_off < limit_price:         # ask traded through
                    fill_bar = f
                    break
                if not long_ and high[f] + bid_off > limit_price:    # bid traded through
                    fill_bar = f
                    break
            if fill_bar < 0:
                filled[i] = False
                outcome[i] = OUTCOME_UNFILLED
                exit_idx[i] = t
                continue
            entry_price = limit_price
            scan_start, scan_end = fill_bar, fill_bar + max_hold
            # the position is not open at the fill bar's open
            first_gap_bar = fill_bar + 1
        else:
            fill_base = open_[t + 1] if entry == "next_open" else close[t]
            if long_:  # buy at the ask, plus adverse slippage
                entry_price = fill_base + ask_off + slippage
            else:      # sell at the bid, minus adverse slippage
                entry_price = fill_base + bid_off - slippage
            scan_start, scan_end = t + 1, t + max_hold
            first_gap_bar = t + 2 if entry == "next_open" else t + 1

        if long_:
            tp_price = entry_price + tp_mult * a
            sl_price = entry_price - risk
        else:
            tp_price = entry_price - tp_mult * a
            sl_price = entry_price + risk

        hit = False
        for k in range(scan_start, scan_end + 1):
            # a long exits by selling at the bid, a short by buying at the ask
            off = bid_off if long_ else ask_off
            if long_:
                sl_hit = low[k] + off <= sl_price
                tp_hit = high[k] + off >= tp_price
            else:
                sl_hit = high[k] + off >= sl_price
                tp_hit = low[k] + off <= tp_price
            if entry == "limit" and k == scan_start:
                tp_hit = False  # high/low may precede the fill: target unconfirmable
            if sl_hit:  # conservative: stop checked first
                stop_fill = sl_price
                if open_ is not None and k >= first_gap_bar:
                    open_px = open_[k] + off
                    stop_fill = min(stop_fill, open_px) if long_ else max(stop_fill, open_px)
                exit_price = stop_fill - slippage if long_ else stop_fill + slippage
                label[i] = 0
                outcome[i] = OUTCOME_SL
                exit_idx[i] = k
                realized_r[i] = (exit_price - entry_price) / risk if long_ else (entry_price - exit_price) / risk
                hit = True
                break
            if tp_hit:
                label[i] = 1
                outcome[i] = OUTCOME_TP
                exit_idx[i] = k
                realized_r[i] = tp_mult / sl_mult
                hit = True
                break
        if not hit:
            k = scan_end
            exit_price = (close[k] + bid_off - slippage) if long_ else (close[k] + ask_off + slippage)
            r = (exit_price - entry_price) / risk if long_ else (entry_price - exit_price) / risk
            label[i] = 1 if r > 0 else 0
            outcome[i] = OUTCOME_TIMEOUT
            exit_idx[i] = k
            realized_r[i] = r

    return {
        "trigger": t_idx,
        "label": label,
        "outcome": outcome,
        "exit": exit_idx,
        "realized_r": realized_r,
        "valid_mask": valid,
        "filled": filled,
    }


def synthetic_market_bars(
    n_bars: int = 20000,
    seed: int = 7,
    p_stay: float = 0.995,
    clean_drift_autocorr: float = 0.35,
    clean_vol: float = 0.6,
    jumpy_vol: float = 2.2,
    proxy_noise: float = 0.35,
) -> Dict[str, np.ndarray]:
    """Regime-switching synthetic bars for testing the meta-labeling stack.

    Two persistent regimes: regime 0 ("clean") has momentum (positively
    autocorrelated returns, low noise) where a momentum trigger has genuine
    edge; regime 1 ("jumpy") is high-noise with no memory. The observable
    ``regime_proxy`` is the true regime corrupted with Gaussian noise, so a
    model must learn the filter from imperfect features - as in live data.
    """
    rng = np.random.default_rng(seed)
    regime = np.zeros(n_bars, dtype=np.int64)
    flips = rng.random(n_bars) > p_stay
    state = 0
    for t in range(n_bars):
        if flips[t]:
            state = 1 - state
        regime[t] = state
    ret = np.zeros(n_bars)
    noise = rng.normal(size=n_bars)
    for t in range(1, n_bars):
        if regime[t] == 0:
            ret[t] = clean_drift_autocorr * ret[t - 1] + clean_vol * noise[t]
        else:
            ret[t] = jumpy_vol * noise[t]
    close = 2000.0 + np.cumsum(ret)
    intrabar = np.abs(rng.normal(scale=0.6, size=n_bars)) + 0.2
    prev = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(close, prev) + intrabar
    low = np.minimum(close, prev) - intrabar
    hour = (np.arange(n_bars) // 4) % 24  # M15 bars
    regime_proxy = regime + rng.normal(scale=proxy_noise, size=n_bars)
    return {
        "close": close,
        "high": high,
        "low": low,
        "hour": hour.astype(np.float64),
        "regime": regime,
        "regime_proxy": regime_proxy,
        "returns": ret,
    }


def momentum_triggers(close: np.ndarray, fast: int = 8, slow: int = 24, warmup: int = 30) -> np.ndarray:
    """Long-side EMA crossover triggers (the simple mechanical primary rule)."""
    close = np.asarray(close, dtype=np.float64)

    def _ema(x: np.ndarray, span: int) -> np.ndarray:
        alpha = 2.0 / (span + 1.0)
        out = np.empty_like(x)
        out[0] = x[0]
        for t in range(1, len(x)):
            out[t] = alpha * x[t] + (1 - alpha) * out[t - 1]
        return out

    f = _ema(close, fast)
    s = _ema(close, slow)
    above = f > s
    cross_up = above & ~np.concatenate([[False], above[:-1]])
    idx = np.flatnonzero(cross_up)
    return idx[idx >= warmup]


def build_features(
    bars: Dict[str, np.ndarray],
    atr: np.ndarray,
    trigger_idx: np.ndarray,
    atr_slow_period: int = 50,
    mom_lookback: int = 6,
) -> np.ndarray:
    """Feature matrix for triggers, using ONLY information up to t-1.

    Columns: recent momentum, ATR ratio (fast/slow), distance from EMA(48)
    in ATR units, hour sin/cos, regime proxy at t-1.
    """
    close = bars["close"]
    n = len(close)
    slow_atr = np.full(n, np.nan)
    tr_like = np.abs(np.diff(close, prepend=close[0]))
    for t in range(atr_slow_period, n):
        slow_atr[t] = tr_like[t - atr_slow_period + 1 : t + 1].mean()
    ema48 = np.empty(n)
    ema48[0] = close[0]
    alpha = 2.0 / 49.0
    for t in range(1, n):
        ema48[t] = alpha * close[t] + (1 - alpha) * ema48[t - 1]

    tm1 = trigger_idx - 1  # information set: previous closed bar
    mom = (close[tm1] - close[tm1 - mom_lookback]) / np.where(atr[tm1] > 0, atr[tm1], 1.0)
    atr_ratio = atr[tm1] / np.where(slow_atr[tm1] > 0, slow_atr[tm1], np.nan)
    dist_ema = (close[tm1] - ema48[tm1]) / np.where(atr[tm1] > 0, atr[tm1], 1.0)
    hr = bars["hour"][trigger_idx]
    hour_sin = np.sin(2 * np.pi * hr / 24.0)
    hour_cos = np.cos(2 * np.pi * hr / 24.0)
    proxy = bars["regime_proxy"][tm1]
    X = np.column_stack([mom, atr_ratio, dist_ema, hour_sin, hour_cos, proxy])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
