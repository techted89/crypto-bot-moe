from __future__ import annotations

import math

import pandas as pd
import pytest

from features import (
    adx,
    align_timeframes,
    basis_bps,
    book_imbalance,
    cumulative_volume_delta,
    funding_zscore,
    open_interest_divergence,
)


def candles(values, start="2026-01-01T00:00:00Z", freq="1min"):
    return pd.DataFrame({
        "timestamp": pd.date_range(start, periods=len(values), freq=freq),
        "open": values,
        "high": [v + 1 for v in values],
        "low": [v - 1 for v in values],
        "close": values,
        "volume": [100.0] * len(values),
    })


def test_timeframe_alignment_does_not_use_unclosed_higher_candle():
    low = candles([1, 2, 3, 4, 5, 6])
    high = candles([100, 200], freq="5min")
    aligned = align_timeframes({"1m": low, "5m": high}, ["close"])
    values = aligned["close_5m"].tolist()
    assert all(math.isnan(value) for value in values[:5])
    assert values[5:] == [100.0]


def test_derivatives_and_microstructure_features_are_deterministic():
    assert funding_zscore([0.0001, 0.0002, 0.0003]) == pytest.approx(1.224744871)
    assert basis_bps(101, 100) == pytest.approx(100.0)
    assert open_interest_divergence([100, 102], [1000, 1000]) == "weak_long_breakout"
    assert open_interest_divergence([100, 102], [1000, 1100]) == "confirmed_long_breakout"
    assert book_imbalance([(100, 3), (99, 1)], [(101, 1), (103, 1)], levels=2) == pytest.approx(2 / 3)
    assert cumulative_volume_delta([{"side": "buy", "qty": 3}, {"side": "sell", "qty": 1}]) == 2


def test_adx_stays_in_range_and_is_zero_without_directional_history():
    assert adx([10, 10], [10, 10], [10, 10]) == 0.0
    value = adx([10, 11, 12, 13, 14, 15], [9, 10, 11, 12, 13, 14], [9.5, 10.5, 11.5, 12.5, 13.5, 14.5], period=3)
    assert 0 <= value <= 100
    assert value > 40
