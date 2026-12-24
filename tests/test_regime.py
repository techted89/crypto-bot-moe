from __future__ import annotations

import pytest

from regime import classify_regime


def features(**overrides: float) -> dict[str, float]:
    values = {
        "adx": 15.0,
        "atr_pct": 2.0,
        "spread_bps": 2.0,
        "quote_volume": 1_000_000.0,
        "ema_fast": 100.0,
        "ema_slow": 101.0,
        "return_pct": -0.2,
    }
    values.update(overrides)
    return values


def test_illiquid_overrides_other_regimes():
    assert classify_regime(features(spread_bps=80.0, adx=40.0, atr_pct=10.0)) == "illiquid"


def test_high_volatility_is_selected_for_liquid_markets():
    assert classify_regime(features(atr_pct=8.0, adx=40.0)) == "high_vol"


def test_trend_requires_adx_and_directional_alignment():
    assert classify_regime(features(adx=35.0, ema_fast=110.0, ema_slow=100.0,
                                   return_pct=1.0)) == "trend"


def test_low_adx_liquid_market_is_mean_reverting():
    assert classify_regime(features()) == "mean_revert"


def test_regime_classifier_rejects_nonfinite_features():
    with pytest.raises(ValueError):
        classify_regime(features(atr_pct=float("nan")))
