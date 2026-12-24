from __future__ import annotations

from decimal import Decimal

import pytest

from execution_sim import BookLevel, L2Book
from orders import make_trade_plan
from execution_plans import PlanExecution, simulate_plan


def book() -> L2Book:
    return L2Book(
        bids=(BookLevel(99.9, 10.0),),
        asks=(BookLevel(100.0, 0.006), BookLevel(101.0, 10.0)),
    )


def test_market_order_walks_depth_and_returns_decimal_fill():
    plan = make_trade_plan(
        strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
        order_type="market", quantity="0.01",
    )
    result = simulate_plan(plan, book(), taker_fee=0.001)
    assert isinstance(result, PlanExecution)
    assert result.status == "filled"
    assert result.filled_quantity == Decimal("0.01")
    assert float(result.average_price) == pytest.approx(100.4)
    assert float(result.fee) == pytest.approx(0.001004)
    assert result.reason == ""


def test_post_only_order_is_rejected_when_it_crosses_the_book():
    plan = make_trade_plan(
        strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
        order_type="post_only", quantity="0.01", price="101",
    )
    result = simulate_plan(plan, book())
    assert result.status == "rejected_post_only"
    assert result.filled_quantity == 0
    assert result.average_price is None


def test_post_only_order_rests_below_the_ask():
    plan = make_trade_plan(
        strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
        order_type="post_only", quantity="0.01", price="99.5",
    )
    result = simulate_plan(plan, book(), maker_fee=-0.0001)
    assert result.status in {"queued", "partial"}
    assert result.filled_quantity <= Decimal("0.01")


def test_ioc_fills_available_quantity_and_reports_the_remainder():
    plan = make_trade_plan(
        strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
        order_type="ioc", quantity="0.01", price="100",
    )
    result = simulate_plan(plan, book())
    assert result.status == "ioc_partial"
    assert result.filled_quantity == Decimal("0.006")
    assert result.average_price == pytest.approx(100.0)


def test_fok_is_rejected_when_the_book_cannot_complete_the_order():
    plan = make_trade_plan(
        strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
        order_type="fok", quantity="0.01", price="100",
    )
    result = simulate_plan(plan, book())
    assert result.status == "fok_rejected"
    assert result.filled_quantity == 0
    assert result.average_price is None


def test_stop_limit_triggers_only_when_the_market_reaches_the_stop():
    stop_book = L2Book(
        bids=(BookLevel(99.9, 10.0),),
        asks=(BookLevel(100.0, 0.006), BookLevel(100.5, 0.006)),
    )
    plan = make_trade_plan(
        strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
        order_type="stop_limit", quantity="0.01", price="100.5", stop_loss="99",
    )
    not_triggered = simulate_plan(plan, stop_book, mark_price=100.5)
    assert not_triggered.status == "not_triggered"
    assert not_triggered.filled_quantity == 0

    triggered = simulate_plan(plan, stop_book, mark_price=98.0)
    assert triggered.status == "filled"
    assert triggered.filled_quantity == Decimal("0.01")
