from __future__ import annotations

from decimal import Decimal

import pytest

from orders import (
    deterministic_client_order_id,
    make_trade_plan,
    quantize_plan,
    validate_or_raise,
    validate_trade_plan,
)


def test_trade_plan_uses_decimal_prices_and_stable_deterministic_ids():
    plan = make_trade_plan(
        strategy_id="trend-v1",
        signal_bucket="2026-01-01T00:00:00Z",
        symbol="BTC/USDT",
        side="buy",
        order_type="limit",
        quantity="0.0125",
        price="100.25",
        stop_loss="99.5",
        take_profit="102.0",
    )
    assert isinstance(plan.quantity, Decimal)
    assert isinstance(plan.price, Decimal)
    assert isinstance(plan.stop_loss, Decimal)
    assert validate_trade_plan(plan) == []
    assert plan.client_order_id == deterministic_client_order_id(
        strategy_id="trend-v1",
        signal_bucket="2026-01-01T00:00:00Z",
        symbol="BTC/USDT",
        side="buy",
        leg="",
    )
    assert make_trade_plan(
        strategy_id="trend-v1",
        signal_bucket="2026-01-01T00:00:00Z",
        symbol="BTC/USDT",
        side="buy",
        order_type="limit",
        quantity="0.0125",
        price="100.25",
    ).client_order_id == plan.client_order_id
    assert make_trade_plan(
        strategy_id="trend-v1",
        signal_bucket="other-bucket",
        symbol="BTC/USDT",
        side="buy",
        order_type="limit",
        quantity="0.0125",
        price="100.25",
    ).client_order_id != plan.client_order_id


def test_market_plan_has_no_price_and_reduce_only_is_preserved():
    plan = make_trade_plan(
        strategy_id="s",
        signal_bucket="b",
        symbol="ETH/USDT",
        side="sell",
        order_type="market",
        quantity="0.5",
        reduce_only=True,
    )
    assert plan.price is None
    assert plan.reduce_only is True
    assert validate_trade_plan(plan) == []


def test_invalid_plans_return_readable_reasons():
    no_price = make_trade_plan(
        strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
        order_type="limit", quantity="0.01",
    )
    assert any("requires a positive price" in reason for reason in validate_trade_plan(no_price))

    market_with_price = make_trade_plan(
        strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
        order_type="market", quantity="0.01", price="100",
    )
    assert "market orders must not carry a limit price" in validate_trade_plan(market_with_price)

    bad_stop = make_trade_plan(
        strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
        order_type="limit", quantity="0.01", price="100", stop_loss="101",
    )
    assert "buy stop_loss must be below entry" in validate_trade_plan(bad_stop)


def test_ioc_and_fok_require_limit_prices():
    for order_type in ("ioc", "fok"):
        plan = make_trade_plan(
            strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
            order_type=order_type, quantity="0.01", price="100",
        )
        assert validate_trade_plan(plan) == []
        no_price = make_trade_plan(
            strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
            order_type=order_type, quantity="0.01",
        )
        assert any("requires a positive price" in reason
                   for reason in validate_trade_plan(no_price))
    assert any("must not carry" in reason
               for reason in validate_trade_plan(make_trade_plan(
                   strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
                   order_type="market", quantity="0.01", price="100",
               )))


def test_quantize_plan_rounds_quantity_down_and_price_to_tick():
    from instruments import InstrumentSpec

    spec = InstrumentSpec("BTC/USDT", tick_size=0.1, lot_size=0.001, min_notional=1)
    plan = make_trade_plan(
        strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
        order_type="limit", quantity="0.01234", price="100.06",
        stop_loss="99.5", take_profit="101.0",
    )
    quantized = quantize_plan(plan, spec)
    assert quantized.quantity == Decimal("0.012")
    assert quantized.price == Decimal("100.1")
    assert quantized.stop_loss == Decimal("99.5")
    assert quantized.take_profit == Decimal("101.0")
    assert quantized.client_order_id == plan.client_order_id
    assert validate_trade_plan(quantized) == []


def test_quantize_plan_rejects_below_minimum_notional():
    from instruments import InstrumentSpec

    spec = InstrumentSpec("BTC/USDT", tick_size=0.01, lot_size=0.001, min_notional=500)
    plan = make_trade_plan(
        strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
        order_type="limit", quantity="0.001", price="100",
    )
    with pytest.raises(ValueError, match="minimum"):
        quantize_plan(plan, spec)


def test_validate_or_raise_and_non_numeric_quantity():
    plan = make_trade_plan(
        strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
        order_type="market", quantity="0.01",
    )
    assert validate_or_raise(plan) is plan
    with pytest.raises(ValueError, match="quantity must be positive"):
        validate_or_raise(make_trade_plan(
            strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
            order_type="market", quantity="0",
        ))
    with pytest.raises(ValueError, match="quantity must be numeric"):
        make_trade_plan(
            strategy_id="s", signal_bucket="b", symbol="BTC/USDT", side="buy",
            order_type="market", quantity="not-a-number",
        )
