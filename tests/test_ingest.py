from __future__ import annotations

from decimal import Decimal

import pytest

from ingest import MarketTick, normalize_tick, sequence_gap


def test_market_tick_normalizes_decimal_fields_and_validates_book():
    tick = normalize_tick(
        venue="binance",
        symbol="BTC/USDT",
        ts_exchange_ms=1_000,
        ts_recv_ms=1_010,
        bid="100.25",
        ask="100.50",
        last="100.40",
        volume_24h="25000.5",
    )
    assert isinstance(tick.bid, Decimal)
    assert isinstance(tick.ask, Decimal)
    assert isinstance(tick.last, Decimal)
    assert isinstance(tick.volume_24h, Decimal)
    assert tick.bid < tick.ask
    assert tick.ts_recv_ms >= tick.ts_exchange_ms


def test_market_tick_rejects_crossed_or_nonpositive_books():
    with pytest.raises(ValueError, match="crossed"):
        normalize_tick("binance", "BTC/USDT", 1, 2, "101", "100", "100.5", "1")
    with pytest.raises(ValueError, match="positive"):
        normalize_tick("binance", "BTC/USDT", 1, 2, "0", "1", "0.5", "1")


def test_sequence_gap_and_duplicate_detection_are_deterministic():
    assert sequence_gap(10, 11) is False
    assert sequence_gap(10, 12) is True
    assert sequence_gap(10, 10) is True
