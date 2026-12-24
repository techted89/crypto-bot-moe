from __future__ import annotations

import pytest

from leverage import (
    LiquidationMonitor,
    MaintenanceTier,
    liquidation_price,
    liquidation_status,
    maintenance_rate_for,
)


TIERS = (
    MaintenanceTier(0, 0.05),
    MaintenanceTier(1_000, 0.005),
    MaintenanceTier(5_000, 0.004),
)


def test_long_liquidation_price_uses_the_highest_reachable_tier():
    # Notional at the 1,000 USD mark is 2,000, so the 0.5% bracket applies.
    price = liquidation_price(
        signed_quantity=2,
        entry_price=100,
        margin_balance=100,
        mark_price=1_000,
        maintenance_tiers=TIERS,
    )
    assert price == pytest.approx((2 * 100 - 100) / (2 * 0.995))
    assert maintenance_rate_for(2_000, TIERS) == pytest.approx(0.005)
    assert maintenance_rate_for(900, TIERS) == pytest.approx(0.05)


def test_short_liquidation_price_uses_the_short_side_formula():
    price = liquidation_price(
        signed_quantity=-2,
        entry_price=100,
        margin_balance=100,
        mark_price=100,
        maintenance_tiers=TIERS,
    )
    assert price == pytest.approx((100 / 2 + 100) / 1.05)


def test_liquidation_status_distinguishes_safe_near_and_liquidated():
    safe = liquidation_status(
        symbol="BTC/USDT",
        signed_quantity=2,
        entry_price=100,
        margin_balance=100,
        mark_price=80,
        maintenance_tiers=TIERS,
        safety_buffer_pct=5,
    )
    near = liquidation_status(
        symbol="BTC/USDT",
        signed_quantity=2,
        entry_price=100,
        margin_balance=100,
        mark_price=55,
        maintenance_tiers=TIERS,
        safety_buffer_pct=5,
    )
    liquidated = liquidation_status(
        symbol="BTC/USDT",
        signed_quantity=2,
        entry_price=100,
        margin_balance=100,
        mark_price=50,
        maintenance_tiers=TIERS,
        safety_buffer_pct=5,
    )
    assert safe.status == "safe" and safe.safe
    assert near.status == "near_liquidation" and not near.safe
    assert liquidated.status == "liquidation" and not liquidated.safe
    assert liquidated.equity == pytest.approx(0)
    assert liquidated.maintenance_margin > 0


def test_liquidation_monitor_tracks_multiple_positions_and_rejects_duplicates():
    monitor = LiquidationMonitor(TIERS, safety_buffer_pct=5)
    monitor.register("BTC/USDT", signed_quantity=2, entry_price=100, margin_balance=100)
    monitor.register("ETH/USDT", signed_quantity=-1, entry_price=2_000, margin_balance=200)

    btc = monitor.mark("BTC/USDT", 80)
    eth = monitor.mark("ETH/USDT", 2_000)
    assert btc.status == "safe"
    assert eth.status == "safe"
    assert set(monitor.statuses({"BTC/USDT": 80, "ETH/USDT": 2_000})) == {"BTC/USDT", "ETH/USDT"}

    with pytest.raises(ValueError, match="already registered"):
        monitor.register("BTC/USDT", signed_quantity=1, entry_price=100, margin_balance=100)


def test_liquidation_requires_valid_position_inputs_and_tiers():
    with pytest.raises(ValueError):
        liquidation_price(
            signed_quantity=0,
            entry_price=100,
            margin_balance=100,
            mark_price=100,
        )
    with pytest.raises(ValueError):
        MaintenanceTier(-1, 0.01)
    with pytest.raises(ValueError):
        MaintenanceTier(0, 1.0)
