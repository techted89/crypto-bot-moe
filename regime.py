"""Deterministic market-regime classification from feature scalars."""
from __future__ import annotations

import math
from typing import Literal, Mapping


Regime = Literal["trend", "mean_revert", "high_vol", "illiquid"]


def classify_regime(
    features: Mapping[str, float],
    *,
    min_quote_volume: float = 0.0,
    max_spread_bps: float = 50.0,
    high_vol_atr_pct: float = 5.0,
    trend_adx: float = 25.0,
) -> Regime:
    """Classify trend, mean-reversion, high-volatility, or illiquid conditions.

    Liquidity and volatility gates run before directional logic so a volatile
    illiquid book is never mistaken for a tradable trend.
    """
    required = ("adx", "atr_pct", "spread_bps", "quote_volume",
                "ema_fast", "ema_slow", "return_pct")
    missing = [key for key in required if key not in features]
    if missing:
        raise ValueError(f"missing regime features: {', '.join(missing)}")
    values = {key: float(features[key]) for key in required}
    if any(not math.isfinite(value) for value in values.values()):
        raise ValueError("regime features must be finite")
    if any((min_quote_volume < 0, max_spread_bps < 0, high_vol_atr_pct < 0,
            trend_adx < 0)):
        raise ValueError("thresholds must be non-negative")
    for key in ("adx", "atr_pct", "spread_bps", "quote_volume", "ema_fast", "ema_slow"):
        if values[key] < 0:
            raise ValueError(f"{key} must be non-negative")

    if values["spread_bps"] > max_spread_bps or values["quote_volume"] < min_quote_volume:
        return "illiquid"
    if values["atr_pct"] >= high_vol_atr_pct:
        return "high_vol"
    aligned_up = values["ema_fast"] > values["ema_slow"] and values["return_pct"] >= 0
    aligned_down = values["ema_fast"] < values["ema_slow"] and values["return_pct"] <= 0
    if values["adx"] >= trend_adx and (aligned_up or aligned_down):
        return "trend"
    return "mean_revert"
