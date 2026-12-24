from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from instruments import InstrumentSpec
from oms import OrderManagementSystem
from risk import PortfolioRiskGate, RiskConfig
from runtime_pipeline import Candle, execute_candles
from storage import RuntimeStore


def candle(index: int, price: float) -> Candle:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return Candle(
        symbol="BTC/USDT", timeframe="1m", candle_ts=start + timedelta(minutes=index),
        open=price - 0.1, high=price + 0.2, low=price - 0.2, close=price,
        volume=100.0, bids=((price - 0.01, 100.0),), asks=((price + 0.01, 100.0),),
        atr=10.0, htf_adx=25,
    )


def test_pipeline_enforces_risk_oms_and_audit_on_idempotent_replay(tmp_path):
    candles = [candle(index, 100 + index * 0.1) for index in range(80)]
    spec = InstrumentSpec("BTC/USDT", tick_size=0.01, lot_size=0.001, min_notional=5)
    gate = PortfolioRiskGate(RiskConfig(), initial_equity_usd=10_000)
    oms = OrderManagementSystem()
    store = RuntimeStore(tmp_path / "pipeline.sqlite")
    try:
        first = execute_candles(candles, risk_gate=gate, oms=oms, store=store, spec=spec)
        assert first.status == "filled"
        assert first.filled_quantity > 0
        assert first.trace_id is not None
        assert len(oms.ledger) >= 3
        assert store.audit_trace(first.trace_id or "")[0]["stage"] == "stat_packet"
        assert gate.gross_exposure() > 0

        before_ledger = len(oms.ledger)
        replay = execute_candles(candles, risk_gate=gate, oms=oms, store=store, spec=spec)
        assert replay.status == "duplicate"
        assert replay.order_id == first.order_id
        assert len(oms.ledger) == before_ledger
        assert sum(order.filled_quantity for order in oms.ledger if order.status.name == "FILLED") == pytest.approx(first.filled_quantity)
    finally:
        store.close()


def test_pipeline_blocks_insufficient_data_before_creating_an_order(tmp_path):
    spec = InstrumentSpec("BTC/USDT", tick_size=0.01, lot_size=0.001, min_notional=5)
    gate = PortfolioRiskGate(RiskConfig(), initial_equity_usd=10_000)
    oms = OrderManagementSystem()
    store = RuntimeStore(tmp_path / "pipeline-short.sqlite")
    try:
        report = execute_candles([candle(0, 100)], risk_gate=gate, oms=oms, store=store, spec=spec)
        assert report.status == "hold"
        assert oms.ledger == ()
    finally:
        store.close()
