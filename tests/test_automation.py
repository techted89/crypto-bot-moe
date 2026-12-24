from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from automation import AutomationPolicy, AutomationRunner, MarketObservation, analyze_observation
from execution_sim import BookLevel, L2Book
from instruments import InstrumentSpec
from leverage import MaintenanceTier, liquidation_status
from risk import PortfolioRiskGate, RiskConfig


START = datetime(2026, 1, 1, tzinfo=timezone.utc)
TIERS = (MaintenanceTier(0, 0.05), MaintenanceTier(1_000, 0.005))


def observation(
    *,
    bar_index: int = 0,
    price: float = 100.0,
    previous_price: float = 100.0,
    atr: float = 2.0,
    funding_z: float = 0.0,
    oi_change: float = 0.0,
    spread_bps: float = 2.0,
    rsi: float = 50.0,
    book_imbalance: float = 0.5,
    liquidation=None,
) -> MarketObservation:
    return MarketObservation(
        symbol="BTC/USDT",
        candle_ts=START + timedelta(minutes=bar_index),
        bar_index=bar_index,
        price=price,
        previous_price=previous_price,
        atr=atr,
        ema_fast=101.0,
        ema_slow=99.0,
        rsi=rsi,
        funding_z=funding_z,
        oi_change=oi_change,
        spread_bps=spread_bps,
        book_imbalance=book_imbalance,
        equity_usd=10_000.0,
        liquidation_status=liquidation,
    )


def book() -> L2Book:
    return L2Book(
        bids=(BookLevel(99.9, 1_000.0),),
        asks=(BookLevel(100.1, 1_000.0),),
    )


def runner(policy: AutomationPolicy | None = None, gate=None):
    spec = InstrumentSpec("BTC/USDT", tick_size=0.01, lot_size=0.001, min_notional=5)
    return AutomationRunner(policy or AutomationPolicy(), spec, gate or PortfolioRiskGate(RiskConfig()))


def test_price_breakout_is_deduplicated_until_cooldown():
    engine = runner(AutomationPolicy(cooldown_bars=3))
    first = engine.run(observation(bar_index=0, price=100.0, previous_price=99.0), book())
    assert "price_breakout" in [event.name for event in first.events]

    second = engine.run(observation(bar_index=1, price=100.1, previous_price=100.0), book())
    assert "price_breakout" not in [event.name for event in second.events]

    third = engine.run(observation(bar_index=3, price=101.0, previous_price=100.1), book())
    assert "price_breakout" in [event.name for event in third.events]


def test_funding_extreme_simulates_a_contrarian_order():
    cycle = runner().run(
        observation(bar_index=0, price=100.0, previous_price=100.0, funding_z=2.5),
        book(),
    )
    event = next(event for event in cycle.events if event.name == "funding_extreme")
    assert event.side == "SELL"
    assert event.suggested_action == "SIMULATE_ORDER"
    action = cycle.actions[0]
    assert action.risk_allowed is True
    assert action.status == "filled"
    assert action.quantity > 0


def test_spread_blowout_alerts_without_simulating_a_fill():
    cycle = runner().run(
        observation(bar_index=0, price=100.0, previous_price=100.0, spread_bps=80.0),
        book(),
    )
    event = next(event for event in cycle.events if event.name == "spread_blowout")
    assert event.suggested_action == "ALERT"
    action = cycle.actions[0]
    assert action.action == "ALERT"
    assert action.status == "alert_only"
    assert action.quantity == 0


def test_liquidation_proximity_creates_an_urgent_reduce_alert():
    near = liquidation_status(
        symbol="BTC/USDT",
        signed_quantity=2,
        entry_price=100,
        margin_balance=100,
        mark_price=55,
        maintenance_tiers=TIERS,
        safety_buffer_pct=5,
    )
    assert near.status == "near_liquidation"
    cycle = runner().run(
        observation(bar_index=0, price=55, previous_price=55, liquidation=near),
        book(),
    )
    event = next(event for event in cycle.events if event.name == "liquidation_near")
    assert event.suggested_action == "REDUCE"
    assert event.priority == 1
    assert cycle.actions[0].status == "alert_only"


def test_runner_does_not_simulate_when_risk_gate_blocks_the_order():
    gate = PortfolioRiskGate(RiskConfig(max_gross_exposure_usd=100), initial_equity_usd=10_000)
    cycle = runner(gate=gate).run(
        observation(bar_index=0, price=100.0, previous_price=100.0, funding_z=2.5),
        book(),
    )
    action = next(action for action in cycle.actions if action.event_name == "funding_extreme")
    assert action.risk_allowed is False
    assert action.status == "blocked"


def test_analysis_reports_momentum_volatility_and_liquidation_risk():
    near = liquidation_status(
        symbol="BTC/USDT",
        signed_quantity=2,
        entry_price=100,
        margin_balance=100,
        mark_price=55,
        maintenance_tiers=TIERS,
        safety_buffer_pct=5,
    )
    analysis = analyze_observation(
        observation(bar_index=0, price=55, previous_price=50, atr=2, liquidation=near)
    )
    assert analysis.price_change_pct == pytest.approx(1000.0)
    assert analysis.atr_pct == pytest.approx(2 / 55 * 100)
    assert analysis.liquidation_risk is True
    assert "liquidation proximity" in analysis.summary
