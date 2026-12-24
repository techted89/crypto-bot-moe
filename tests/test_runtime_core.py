"""Deterministic contract, OMS, and portfolio-risk behavior tests."""
from __future__ import annotations

from datetime import UTC, datetime

import pytest
import pytest_asyncio  # noqa: F401  # Declared for the async integration suite owner.

from contracts import StatPacketV2
from contracts import TradeIntent
from contracts import make_client_order_id
from oms import OrderManagementSystem, OrderStatus


NOW = datetime(2026, 1, 1, tzinfo=UTC)


def packet_data() -> dict:
    return {
        "schema_version": "2.0",
        "symbol": "BTC/USDT",
        "candle_ts": NOW,
        "timeframe": "1m",
        "sequence": 1,
        "bid": 99.0,
        "ask": 101.0,
        "atr": 2.0,
        "ema_fast": 100.5,
        "ema_slow": 99.5,
        "funding": 0.0001,
        "regime": "trend_up",
        "features": {"rsi": 55.0},
    }


def test_stat_packet_v2_accepts_valid_ordered_market_data() -> None:
    packet = StatPacketV2(**packet_data())

    assert packet.symbol == "BTC/USDT"
    assert packet.candle_ts == NOW
    assert packet.mid == 100.0
    assert packet.spread_bps == 200.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ask", 98.0),
        ("bid", float("nan")),
        ("ask", float("inf")),
        ("atr", -0.1),
        ("ema_fast", 0.0),
        ("sequence", -1),
        ("features", {"rsi": float("nan")}),
        ("candle_ts", NOW.replace(tzinfo=None)),
        ("unexpected", True),
    ],
)
def test_stat_packet_v2_rejects_unsafe_or_extra_data(field: str, value: object) -> None:
    data = packet_data()
    data[field] = value

    with pytest.raises(ValueError):
        StatPacketV2(**data)


def intent_data() -> dict:
    return {
        "schema_version": "1.0",
        "symbol": "BTC/USDT",
        "strategy_id": "ema-v1",
        "candle_ts": NOW,
        "action": "BUY",
        "confidence": 0.75,
        "max_risk_bps": 50.0,
        "rationale_hash": "a" * 64,
        "ttl_ms": 1_000,
        "idempotency_key": "ema-v1:0001",
        "quantity": 0.1,
    }


def test_trade_intent_accepts_all_supported_actions() -> None:
    for action in ("BUY", "SELL", "HOLD", "TRIM", "REDUCE", "CLOSE"):
        data = intent_data()
        data["action"] = action
        intent = TradeIntent(**data)
        assert intent.action == action


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("action", "CANCEL"),
        ("confidence", -0.01),
        ("confidence", 1.01),
        ("confidence", float("nan")),
        ("max_risk_bps", 0.0),
        ("rationale_hash", "A" * 64),
        ("rationale_hash", "a" * 63),
        ("ttl_ms", 0),
        ("quantity", 0.0),
        ("candle_ts", NOW.replace(tzinfo=None)),
        ("extra", "not allowed"),
    ],
)
def test_trade_intent_rejects_invalid_schema_data(field: str, value: object) -> None:
    data = intent_data()
    data[field] = value

    with pytest.raises(ValueError):
        TradeIntent(**data)


def test_client_order_id_is_stable_and_quantity_sensitive() -> None:
    kwargs = {
        "symbol": "BTC/USDT",
        "strategy_id": "ema-v1",
        "candle_ts": NOW,
        "side": "BUY",
    }

    assert make_client_order_id(**kwargs) == "c81889f8cd17991a800683ca2ea98aa97f34d62a53cfc72ace1f5d57e8f5f275"
    assert make_client_order_id(**kwargs) == make_client_order_id(**kwargs)
    assert make_client_order_id(**kwargs, quantity=0.1) != make_client_order_id(**kwargs)
    assert make_client_order_id(**kwargs) != make_client_order_id(**{**kwargs, "side": "SELL"})


def test_oms_creates_an_order_and_appends_an_immutable_ledger_copy() -> None:
    oms = OrderManagementSystem()

    order = oms.create_order(
        client_order_id="cid-1", symbol="BTC/USDT", side="BUY", quantity=2.0, now_ms=0
    )

    assert order.status is OrderStatus.CREATED
    assert order.filled_quantity == 0.0
    assert oms.ledger == (order,)
    with pytest.raises(ValueError):
        order.quantity = 3.0


def make_order(oms: OrderManagementSystem, order_id: str = "cid-1"):
    return oms.create_order(
        client_order_id=order_id, symbol="BTC/USDT", side="BUY", quantity=2.0, now_ms=0
    )


def test_oms_enforces_legal_lifecycle_transitions() -> None:
    oms = OrderManagementSystem()
    make_order(oms)

    with pytest.raises(ValueError, match="illegal transition"):
        oms.transition("cid-1", OrderStatus.SUBMITTED, now_ms=1)
    assert oms.transition("cid-1", OrderStatus.RISK_CHECKED, now_ms=1).status is OrderStatus.RISK_CHECKED
    assert oms.transition("cid-1", OrderStatus.SUBMITTED, now_ms=2).status is OrderStatus.SUBMITTED
    assert oms.transition("cid-1", OrderStatus.CANCELED, now_ms=3).status is OrderStatus.CANCELED

    with pytest.raises(ValueError):
        oms.transition("cid-1", OrderStatus.SUBMITTED, now_ms=4)


def test_oms_rejects_duplicate_order_creation() -> None:
    oms = OrderManagementSystem()
    make_order(oms)

    with pytest.raises(ValueError, match="duplicate"):
        make_order(oms)


def submit(oms: OrderManagementSystem, order_id: str = "cid-1") -> None:
    make_order(oms, order_id)
    oms.transition(order_id, OrderStatus.RISK_CHECKED, now_ms=1)
    oms.transition(order_id, OrderStatus.SUBMITTED, now_ms=2)


def test_oms_partial_fill_completes_and_deduplicates_fill_retries() -> None:
    oms = OrderManagementSystem()
    submit(oms)

    partial = oms.record_fill("cid-1", fill_id="exchange-fill-1", quantity=0.75, now_ms=3)
    assert partial.status is OrderStatus.PARTIALLY_FILLED
    assert partial.filled_quantity == 0.75
    ledger_len = len(oms.ledger)
    assert oms.record_fill("cid-1", fill_id="exchange-fill-1", quantity=0.75, now_ms=4) == partial
    assert len(oms.ledger) == ledger_len

    complete = oms.record_fill("cid-1", fill_id="exchange-fill-2", quantity=1.25, now_ms=5)
    assert complete.status is OrderStatus.FILLED
    assert complete.filled_quantity == complete.quantity

    with pytest.raises(ValueError, match="terminal"):
        oms.record_fill("cid-1", fill_id="exchange-fill-3", quantity=0.1, now_ms=6)
    assert oms.get_order("cid-1") == complete


def test_oms_rejects_duplicate_fill_id_with_changed_quantity() -> None:
    oms = OrderManagementSystem()
    submit(oms)
    oms.record_fill("cid-1", fill_id="exchange-fill-1", quantity=0.75, now_ms=3)

    with pytest.raises(ValueError, match="conflicting"):
        oms.record_fill("cid-1", fill_id="exchange-fill-1", quantity=1.0, now_ms=4)


def test_oms_rejects_overfill_without_mutating_order() -> None:
    oms = OrderManagementSystem()
    submit(oms)
    before = oms.get_order("cid-1")

    with pytest.raises(ValueError, match="exceeds"):
        oms.record_fill("cid-1", fill_id="exchange-fill-1", quantity=2.01, now_ms=3)
    assert oms.get_order("cid-1") == before
