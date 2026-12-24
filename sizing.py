"""Deterministic sizing and pre-trade economic gates.

All values are in quote units/percent points unless names say otherwise. The
functions intentionally use floats for indicator math; Decimal-based order
construction lives in orders.py.
"""
from __future__ import annotations

import math


def fractional_kelly(
    win_probability: float,
    payoff_ratio: float,
    safety_multiplier: float = 0.25,
) -> float:
    """Return the fractional Kelly fraction, floored at zero.

    ``payoff_ratio`` is average win / average loss. The full Kelly fraction is
    ``p - (1-p)/b``; ``safety_multiplier`` scales it and must be in (0, 0.5].
    """
    if not 0 < win_probability < 1:
        raise ValueError("win_probability must be strictly between 0 and 1")
    if payoff_ratio <= 0:
        raise ValueError("payoff_ratio must be positive")
    if not 0 < safety_multiplier <= 0.5:
        raise ValueError("safety_multiplier must be in (0, 0.5]")
    full_kelly = win_probability - (1.0 - win_probability) / payoff_ratio
    return max(0.0, safety_multiplier * full_kelly)


def kelly_notional(
    equity: float,
    win_probability: float,
    payoff_ratio: float,
    *,
    stop_distance_pct: float,
    safety_multiplier: float = 0.25,
    max_leverage: float = 2.0,
) -> float:
    """Convert a Kelly fraction into notional, capped by leverage.

    Risk is ``equity * fraction``; notional is risk divided by the stop distance.
    """
    if equity <= 0 or stop_distance_pct <= 0 or max_leverage <= 0:
        raise ValueError("equity, stop distance, and max leverage must be positive")
    fraction = fractional_kelly(win_probability, payoff_ratio, safety_multiplier)
    risk = equity * fraction
    return min(risk / (stop_distance_pct / 100.0), equity * max_leverage)


def expected_edge_gate(
    expected_return_bps: float,
    *,
    fee_bps: float,
    slippage_bps: float,
    spread_bps: float,
    buffer_bps: float = 0.0,
) -> bool:
    """Require edge to exceed all costs plus a fixed buffer."""
    costs = (fee_bps, slippage_bps, spread_bps, buffer_bps)
    if any(cost < 0 or not math.isfinite(cost) for cost in costs):
        raise ValueError("costs must be finite and non-negative")
    if not math.isfinite(expected_return_bps):
        raise ValueError("expected return must be finite")
    return expected_return_bps > math.fsum(costs)


def liquidation_distance_ok(
    distance_pct: float,
    *,
    atr_pct: float,
    max_adverse_excursion_pct: float,
) -> bool:
    """Require liquidation distance >= max(3 * ATR, max adverse excursion)."""
    if min(distance_pct, atr_pct, max_adverse_excursion_pct) < 0:
        raise ValueError("distances must be non-negative")
    required = max(3.0 * atr_pct, max_adverse_excursion_pct)
    return distance_pct >= required
