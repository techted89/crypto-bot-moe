from __future__ import annotations

import pytest

from sizing import (
    expected_edge_gate,
    fractional_kelly,
    kelly_notional,
    liquidation_distance_ok,
)


def test_fractional_kelly_scales_full_kelly_by_safety_multiplier():
    # p=0.6, b=2: full Kelly is 0.4; 25% safety gives 0.1.
    assert fractional_kelly(0.6, 2.0, safety_multiplier=0.25) == pytest.approx(0.1)
    assert fractional_kelly(0.3, 2.0, safety_multiplier=0.25) == 0.0


def test_fractional_kelly_rejects_invalid_probabilities_payoff_and_sizing():
    with pytest.raises(ValueError):
        fractional_kelly(0.0, 2.0)
    with pytest.raises(ValueError):
        fractional_kelly(1.0, 2.0)
    with pytest.raises(ValueError):
        fractional_kelly(0.5, 0.0)
    with pytest.raises(ValueError):
        fractional_kelly(0.5, 2.0, safety_multiplier=0.51)


def test_kelly_notional_converts_fraction_to_risk_and_caps_leverage():
    # 10% of equity risked at a 20% stop distance gives half of equity notional.
    assert kelly_notional(100_000, 0.6, 2.0, stop_distance_pct=20.0,
                          safety_multiplier=0.25, max_leverage=2.0) == pytest.approx(50_000)
    # A tight stop scales notional up to the leverage cap.
    assert kelly_notional(100_000, 0.6, 2.0, stop_distance_pct=2.0,
                          safety_multiplier=0.25, max_leverage=2.0) == pytest.approx(200_000)


def test_expected_edge_gate_requires_margin_over_fees_slippage_spread_and_buffer():
    assert expected_edge_gate(12.0, fee_bps=3.0, slippage_bps=2.0, spread_bps=1.0,
                             buffer_bps=1.0)
    assert not expected_edge_gate(7.0, fee_bps=3.0, slippage_bps=2.0, spread_bps=1.0,
                                 buffer_bps=1.0)
    assert not expected_edge_gate(-1.0, fee_bps=0.0, slippage_bps=0.0,
                                 spread_bps=0.0, buffer_bps=0.0)


def test_liquidation_distance_requires_max_of_three_atr_and_adverse_excursion():
    assert liquidation_distance_ok(30.0, atr_pct=5.0, max_adverse_excursion_pct=12.0)
    assert not liquidation_distance_ok(12.0, atr_pct=5.0, max_adverse_excursion_pct=12.0)
    assert not liquidation_distance_ok(13.0, atr_pct=6.0, max_adverse_excursion_pct=12.0)
