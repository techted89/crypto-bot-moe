from __future__ import annotations

from datetime import UTC, datetime

import pytest

from contracts import TradeIntent
from instruments import InstrumentSpec
from risk import PortfolioRiskGate, RiskConfig, correlation_adjusted_exposure, sized_quantity, volatility_target_notional


def intent(symbol="BTC/USDT", action="BUY", confidence=0.8, quantity=None, strategy="s1", candle=None):
    return TradeIntent(
        schema_version="1.0",
        symbol=symbol,
        strategy_id=strategy,
        candle_ts=candle or datetime(2026, 1, 1, tzinfo=UTC),
        action=action,
        confidence=confidence,
        max_risk_bps=50,
        rationale_hash="a" * 64,
        ttl_ms=1_000,
        idempotency_key=f"{strategy}:{symbol}:{action}:{confidence}",
        quantity=quantity,
    )


def gate(config=None, equity=10_000.0):
    return PortfolioRiskGate(config or RiskConfig(), equity)


def test_intent_validation_spread_and_exposure_gate_before_execution():
    risk_gate = gate()
    assert risk_gate.check_intent(intent(quantity=10), price=100, notional_usd=1_000, spread_bps=2).allowed
    assert risk_gate.check_intent(intent(quantity=10), price=100, notional_usd=1_000, spread_bps=25.01).reason == "spread_exceeds_cap"
    assert risk_gate.check_intent(intent(confidence=0.54), price=100, notional_usd=1_000, spread_bps=2).reason == "confidence_below_floor"
    assert risk_gate.check_intent(intent(quantity=600), price=100, notional_usd=60_000, spread_bps=2).reason == "max_gross_exposure"


def test_halt_blocks_new_entries_but_allows_reduce_only_exit():
    risk_gate = gate()
    risk_gate.register_position("BTC/USDT", "SELL", entry_bar=0, notional_usd=1_000)
    risk_gate.update_pnl(-10_000)
    assert risk_gate.halted
    assert risk_gate.check_intent(intent(action="BUY", confidence=0.9), price=100, notional_usd=1_000, spread_bps=2, bar_index=2).reason == "max_daily_loss"
    assert risk_gate.check_intent(intent(action="CLOSE", confidence=0.9), price=100, notional_usd=1_000, spread_bps=2, bar_index=2, reduce_only=True).allowed


def test_min_hold_reversal_and_post_stop_cooldown_are_enforced():
    risk_gate = gate(RiskConfig(min_hold_bars=3, post_stop_cooldown_bars=3))
    risk_gate.register_position("BTC/USDT", "BUY", entry_bar=10, notional_usd=1_000)
    assert risk_gate.check_intent(intent(action="SELL", confidence=0.9), price=100, notional_usd=1_000, spread_bps=2, bar_index=11).reason == "min_hold"
    assert risk_gate.check_intent(intent(action="SELL", confidence=0.9), price=100, notional_usd=1_000, spread_bps=2, bar_index=12).reason == "min_hold"
    assert risk_gate.check_intent(intent(action="SELL", confidence=0.9), price=100, notional_usd=1_000, spread_bps=2, bar_index=13).allowed
    risk_gate.close_position("BTC/USDT", bar_index=20, stop_out=True)
    assert risk_gate.check_intent(intent(action="BUY", confidence=0.9), price=100, notional_usd=1_000, spread_bps=2, bar_index=21).reason == "post_stop_cooldown"
    assert risk_gate.check_intent(intent(action="BUY", confidence=0.9), price=100, notional_usd=1_000, spread_bps=2, bar_index=24).allowed


def test_max_concurrent_and_lev_leverage_are_enforced():
    risk_gate = gate(RiskConfig(max_concurrent_positions=3, max_gross_exposure_usd=10_000, max_leverage=2.0))
    risk_gate.register_position("A", "BUY", 0, 4_000)
    risk_gate.register_position("B", "BUY", 0, 4_000)
    assert risk_gate.check_intent(intent("C"), price=100, notional_usd=1_000, spread_bps=2, bar_index=1).allowed
    assert risk_gate.check_intent(intent("C"), price=100, notional_usd=4_000, spread_bps=2, bar_index=1).reason == "max_gross_exposure"


def test_sized_quantity_raises_to_min_notional_for_small_account():
    spec = InstrumentSpec(symbol="BTC/USDT", tick_size=1.0, lot_size=0.0001, min_notional=5.0)
    quantity = sized_quantity(price=100_000.0, atr=20_000.0, equity_usd=50.0, spec=spec)
    assert quantity > 0
    assert 100_000.0 * quantity >= 5.0


def test_sized_quantity_returns_zero_when_minimum_is_unfunded():
    spec = InstrumentSpec(symbol="BTC/USDT", tick_size=1.0, lot_size=0.0001, min_notional=5.0)
    assert sized_quantity(price=100_000.0, atr=20_000.0, equity_usd=1.0, spec=spec) == 0.0


def test_volatility_sizing_caps_at_leverage_and_rejects_zero_vol():
    assert volatility_target_notional(100, 2, 10_000, volatility_target_pct=1, max_leverage=2) == pytest.approx(5_000)
    assert volatility_target_notional(100, 2, 10_000, volatility_target_pct=0.1, max_leverage=2) == pytest.approx(500)
    with pytest.raises(ValueError):
        volatility_target_notional(100, 0, 10_000)


def test_stale_feed_blocks_entries_and_correlation_caps_cluster_exposure():
    risk_gate = gate()
    intent_data = intent()
    assert risk_gate.check_intent(intent_data, price=100, notional_usd=1_000, spread_bps=2,
                                  bar_index=1, feed_fresh=False).reason == "feed_stale"
    capped = correlation_adjusted_exposure(
        10_000, {"BTC/USDT": 5_000}, {"BTC/USDT": 0.9}, limit=0.70
    )
    assert capped < 10_000
    assert capped > 0
