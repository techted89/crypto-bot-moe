from __future__ import annotations

import math

import pandas as pd
import pytest

from strategies import (
    StrategyContext,
    build_context,
    generate_intent,
    pairs_spread_intent,
    twap_slices,
)


def frame(prices, start="2026-01-01T00:00:00Z"):
    return pd.DataFrame({
        "timestamp": pd.date_range(start, periods=len(prices), freq="1min"),
        "symbol": ["BTC/USDT"] * len(prices),
        "timeframe": ["1m"] * len(prices),
        "open": prices,
        "high": [value + 0.5 for value in prices],
        "low": [value - 0.5 for value in prices],
        "close": prices,
        "volume": [100.0] * len(prices),
    })


def test_trend_regime_requires_higher_timeframe_alignment():
    prices = [100 + index * 0.1 for index in range(80)]
    context = build_context(
        frame(prices),
        htf_close=[100, 101, 102],
        htf_ema_fast=[101, 102, 103],
        htf_ema_slow=[100, 101, 102],
        htf_adx=30,
    )
    assert generate_intent(context)["action"] == "BUY"
    assert generate_intent(context)["confidence"] > 0.7


def test_mean_reversion_fires_only_in_low_adx_regime():
    closes = [100 + (1 if index % 2 else -1) for index in range(79)] + [90]
    context = StrategyContext(
        symbol="BTC/USDT", timeframe="1m", candle_ts=None,
        close=closes, high=[value + 1 for value in closes], low=[value - 1 for value in closes],
        volume=[100.0] * len(closes), ema_fast=95, ema_slow=100, adx=10,
        htf_adx=0, htf_slope=0, bb_upper=101, bb_lower=91, vwap=100, atr=2,
    )
    intent = generate_intent(context)
    assert intent["action"] == "BUY"
    assert intent["reason"] == "mean_reversion_lower_band"


def test_funding_crowding_fade_and_insufficient_history_are_deterministic():
    prices = [100 + math.sin(index / 4) for index in range(80)]
    context = build_context(
        frame(prices),
        funding_z=2.5,
        oi_change=0.1,
    )
    assert generate_intent(context)["action"] == "SELL"
    thin_context = StrategyContext(
        symbol="ETH/USDT", timeframe="1m", candle_ts=None,
        close=[1, 2], high=[2, 3], low=[0, 1], volume=[1, 1],
        ema_fast=1, ema_slow=1, adx=0, htf_adx=0, htf_slope=0,
        bb_upper=2, bb_lower=0, vwap=1, atr=0.1,
    )
    assert generate_intent(thin_context)["action"] == "HOLD"


def test_ema_cross_fires_without_hysteresis_in_quiet_markets():
    context = StrategyContext(
        symbol="BTC/USDT", timeframe="1m", candle_ts=None,
        close=[100.0] * 30, high=[100.1] * 30, low=[99.9] * 30,
        volume=[100.0] * 30, ema_fast=100.0005, ema_slow=100.0,
        adx=0, htf_adx=0, htf_slope=0, bb_upper=110.0, bb_lower=90.0,
        vwap=100.0, atr=0.01, spread_bps=1.0,
    )
    intent = generate_intent(context)
    assert intent["action"] == "BUY"
    assert intent["reason"] == "ema_cross"


def test_pairs_spread_zscore_and_twap_quantity_sum():
    b = [0.001] * 60
    a = [0.002] * 59 + [0.10]
    intent = pairs_spread_intent(a, b, lookback=60)
    assert intent["action"] == "SELL"
    assert intent["z"] > 2

    plan = twap_slices(10.5, slices=5, duration_s=300, seed=123)
    assert len(plan) == 5
    assert sum(item["quantity"] for item in plan) == pytest.approx(10.5)
    assert [item["scheduled_offset_s"] for item in plan] == sorted(item["scheduled_offset_s"] for item in plan)
    assert twap_slices(10.5, slices=5, duration_s=300, seed=123) == plan
