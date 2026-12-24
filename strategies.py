"""Pure, stateless strategy functions shared by backtest and live decision loops."""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

from features import adx


@dataclass(frozen=True)
class StrategyContext:
    symbol: str
    timeframe: str
    candle_ts: Any
    close: Sequence[float]
    high: Sequence[float]
    low: Sequence[float]
    volume: Sequence[float]
    ema_fast: float
    ema_slow: float
    adx: float
    htf_adx: float
    htf_slope: float
    bb_upper: float
    bb_lower: float
    vwap: float
    atr: float
    funding_z: float = 0.0
    oi_change: float = 0.0
    basis_bps: float = 0.0
    spread_bps: float = 0.0
    squeeze: bool = False
    oi_divergence: str = "neutral"
    prior_high: float = float("-inf")
    prior_low: float = float("inf")
    avg_volume: float = 0.0


def _last(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("empty sequence")
    return float(values[-1])


def _stable_intent(
    context: StrategyContext,
    action: str,
    confidence: float,
    reason: str = "no_setup",
    strategy_id: str = "moe-multi",
) -> dict[str, Any]:
    candle = context.candle_ts.isoformat() if hasattr(context.candle_ts, "isoformat") else str(context.candle_ts)
    digest = hashlib.sha256(
        json.dumps(
            {"symbol": context.symbol, "tf": context.timeframe, "candle": candle,
             "action": action, "reason": reason, "strategy": strategy_id},
            sort_keys=True, separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return {
        "schema_version": "1.0",
        "symbol": context.symbol,
        "strategy_id": strategy_id,
        "candle_ts": context.candle_ts,
        "action": action,
        "confidence": round(max(0.0, min(1.0, confidence)), 6),
        "reason": reason,
        "max_risk_bps": 25.0,
        "rationale_hash": digest,
        "ttl_ms": 60_000,
        "idempotency_key": f"{strategy_id}:{context.symbol}:{context.timeframe}:{candle}:{action}",
        "quantity": None,
    }


def build_context(
    frame: pd.DataFrame,
    *,
    htf_close: Sequence[float] | None = None,
    htf_ema_fast: Sequence[float] | None = None,
    htf_ema_slow: Sequence[float] | None = None,
    funding_z: float = 0.0,
    oi_change: float = 0.0,
    basis_bps_value: float | None = None,
    spread_bps: float = 0.0,
    squeeze: bool = False,
    oi_divergence: str = "neutral",
    htf_adx: float = 0.0,
    bb_period: int = 20,
    bb_std: float = 2.0,
    adx_period: int = 14,
    ema_fast: int = 12,
    ema_slow: int = 26,
) -> StrategyContext:
    """Compute all features from one closed candle; incomplete data returns HOLD."""
    if frame.empty or len(frame) < max(adx_period + 2, ema_slow + 2, bb_period + 2):
        raise ValueError("insufficient candle history for strategy context")
    required = {"open", "high", "low", "close", "volume"}
    if not required <= set(frame.columns):
        raise ValueError(f"frame missing columns: {sorted(required - set(frame.columns))}")
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    closes = frame["close"].astype(float).tolist()
    highs = frame["high"].astype(float).tolist()
    lows = frame["low"].astype(float).tolist()
    volumes = frame["volume"].astype(float).tolist()
    if any(not math.isfinite(v) for values in (closes, highs, lows, volumes) for v in values):
        raise ValueError("non-finite OHLCV data")
    period = min(bb_period, len(closes))
    mean = sum(closes[-period:]) / period
    variance = sum((value - mean) ** 2 for value in closes[-period:]) / period
    sigma = variance ** 0.5
    atr_period = min(14, len(closes) - 1)
    true_ranges = [
        max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        for i in range(1, len(closes))
    ]
    atr = sum(true_ranges[-atr_period:]) / atr_period
    ema_values: list[float] = [closes[0]]
    alpha_fast = 2.0 / (ema_fast + 1)
    alpha_slow = 2.0 / (ema_slow + 1)
    fast = slow = closes[0]
    for value in closes[1:]:
        fast = alpha_fast * value + (1 - alpha_fast) * fast
        slow = alpha_slow * value + (1 - alpha_slow) * slow
    htf_fast = htf_slow = 0.0
    htf_slope = 0.0
    if htf_close and htf_ema_fast and htf_ema_slow:
        htf_fast, htf_slow = float(htf_ema_fast[-1]), float(htf_ema_slow[-1])
        if len(htf_close) >= 2:
            htf_slope = (float(htf_close[-1]) - float(htf_close[-2])) / float(htf_close[-2])
    volume_avg = sum(volumes[-20:]) / min(20, len(volumes))
    return StrategyContext(
        symbol=str(frame["symbol"].iloc[-1]) if "symbol" in frame.columns else "UNKNOWN",
        timeframe=str(frame["timeframe"].iloc[-1]) if "timeframe" in frame.columns else "1m",
        candle_ts=frame["timestamp"].iloc[-1],
        close=closes,
        high=highs,
        low=lows,
        volume=volumes,
        ema_fast=fast,
        ema_slow=slow,
        adx=adx(highs, lows, closes, adx_period),
        htf_adx=htf_adx,
        htf_slope=htf_slope,
        bb_upper=mean + bb_std * sigma,
        bb_lower=mean - bb_std * sigma,
        vwap=mean,
        atr=atr,
        funding_z=funding_z,
        oi_change=oi_change,
        basis_bps=basis_bps_value or 0.0,
        spread_bps=spread_bps,
        squeeze=squeeze,
        oi_divergence=oi_divergence,
        prior_high=max(highs[-20:-1]),
        prior_low=min(lows[-20:-1]),
        avg_volume=volume_avg,
    )


def generate_intent(context: StrategyContext, strategy_id: str = "moe-multi") -> dict[str, Any]:
    """Return one bounded intent or HOLD for a named strategy."""
    if context.spread_bps > 25:
        return _stable_intent(context, "HOLD", 0.0, "spread_cap", strategy_id)
    if len(context.close) < 30 or context.atr <= 0:
        return _stable_intent(context, "HOLD", 0.0, "insufficient_data", strategy_id)
    close = _last(context.close)
    candle_direction = close > _last(context.high[:-1]) if len(context.high) > 1 else False
    candle_down = close < _last(context.low[:-1]) if len(context.low) > 1 else False

    if strategy_id == "ema_cross":
        if context.ema_fast > context.ema_slow:
            return _stable_intent(context, "BUY", 0.6, "ema_cross", strategy_id)
        if context.ema_fast < context.ema_slow:
            return _stable_intent(context, "SELL", 0.6, "ema_cross", strategy_id)
        return _stable_intent(context, "HOLD", 0.0, "no_setup", strategy_id)
    if strategy_id == "trend":
        if context.htf_adx >= 20 and context.htf_slope > 0 and context.adx >= 20:
            if close > context.ema_fast > context.ema_slow:
                return _stable_intent(context, "BUY", 0.72, "trend_up_regime", strategy_id)
            if close < context.ema_fast < context.ema_slow:
                return _stable_intent(context, "SELL", 0.72, "trend_down_regime", strategy_id)
        return _stable_intent(context, "HOLD", 0.0, "trend_regime_not_ready", strategy_id)
    if strategy_id == "mean_reversion":
        if context.adx < 20:
            if close <= context.bb_lower and close < context.vwap:
                return _stable_intent(context, "BUY", 0.68, "mean_reversion_lower_band", strategy_id)
            if close >= context.bb_upper and close > context.vwap:
                return _stable_intent(context, "SELL", 0.68, "mean_reversion_upper_band", strategy_id)
        return _stable_intent(context, "HOLD", 0.0, "trend_not_mean_reversion", strategy_id)
    if strategy_id != "moe-multi":
        return _stable_intent(context, "HOLD", 0.0, f"unknown_strategy:{strategy_id}", strategy_id)

    # Regime-gated trend following: higher-timeframe alignment plus ADX confirmation.
    if context.htf_adx >= 20 and context.htf_slope > 0 and context.adx >= 20:
        if close > context.ema_fast > context.ema_slow:
            return _stable_intent(context, "BUY", 0.72, "trend_up_regime")
        if close < context.ema_fast < context.ema_slow:
            return _stable_intent(context, "SELL", 0.72, "trend_down_regime")

    # Mean reversion: weak trend plus a >=2 sigma VWAP/BB extension with reversion pressure.
    if context.adx < 20:
        if close <= context.bb_lower and close < context.vwap:
            return _stable_intent(context, "BUY", 0.68, "mean_reversion_lower_band")
        if close >= context.bb_upper and close > context.vwap:
            return _stable_intent(context, "SELL", 0.68, "mean_reversion_upper_band")

    # Volatility squeeze breakout needs volume confirmation, otherwise no trade.
    if context.squeeze and candle_direction and close > context.prior_high and context.volume[-1] > 1.5 * context.avg_volume:
        return _stable_intent(context, "BUY", 0.7, "squeeze_volume_breakout")
    if context.squeeze and candle_down and close < context.prior_low and context.volume[-1] > 1.5 * context.avg_volume:
        return _stable_intent(context, "SELL", 0.7, "squeeze_volume_breakdown")

    # Derivatives carry: fade crowded funding direction; flat OI is not confirmation.
    if abs(context.funding_z) >= 2.0 and context.oi_change > 0:
        return _stable_intent(context, "SELL" if context.funding_z > 0 else "BUY", 0.65, "funding_crowding_fade")

    # OI-divergence fakeout guard: do not chase an unconfirmed price breakout.
    if context.oi_divergence.startswith("weak_") and candle_direction and close > context.prior_high:
        return _stable_intent(context, "HOLD", 0.0, "oi_divergence_fakeout")
    if context.oi_divergence.startswith("weak_") and candle_down and close < context.prior_low:
        return _stable_intent(context, "HOLD", 0.0, "oi_divergence_fakeout")

    # Flat fallback: trade the EMA state once it is non-flat. The small hysteresis
    # used to suppress valid cross signals in quiet markets and left the bot holding.
    if context.ema_fast > context.ema_slow:
        return _stable_intent(context, "BUY", 0.6, "ema_cross")
    if context.ema_fast < context.ema_slow:
        return _stable_intent(context, "SELL", 0.6, "ema_cross")
    return _stable_intent(context, "HOLD", 0.0, "no_setup")


def pairs_spread_intent(
    returns_a: Sequence[float],
    returns_b: Sequence[float],
    *,
    lookback: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    seed_symbol: str = "PAIR",
    candle_ts: Any = None,
) -> dict[str, Any]:
    """OLS hedge ratio + rolling spread z-score; HOLD on insufficient history."""
    if len(returns_a) < lookback or len(returns_b) < lookback:
        return {"action": "HOLD", "confidence": 0.0, "reason": "insufficient_data", "strategy_id": "pairs"}
    a = [float(value) for value in returns_a[-lookback:]]
    b = [float(value) for value in returns_b[-lookback:]]
    mean_a, mean_b = sum(a) / len(a), sum(b) / len(b)
    denominator = sum((value - mean_b) ** 2 for value in b)
    beta = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b)) / denominator if denominator else 1.0
    spread = [x - beta * y for x, y in zip(a, b)]
    mean_s = sum(spread) / len(spread)
    sd = (sum((value - mean_s) ** 2 for value in spread) / len(spread)) ** 0.5
    if sd == 0:
        return {"action": "HOLD", "confidence": 0.0, "reason": "zero_variance", "strategy_id": "pairs"}
    z = (spread[-1] - mean_s) / sd
    if z > entry_z:
        return {"action": "SELL", "confidence": 0.7, "reason": "pairs_rich_a", "beta": beta, "z": z}
    if z < -entry_z:
        return {"action": "BUY", "confidence": 0.7, "reason": "pairs_cheap_a", "beta": beta, "z": z}
    return {"action": "HOLD", "confidence": 0.0, "reason": "spread_at_entry_threshold", "z": z}


def twap_slices(
    quantity: float,
    *,
    slices: int = 5,
    duration_s: float = 300.0,
    seed: int = 7,
    side: str = "BUY",
) -> list[dict[str, Any]]:
    """Deterministic jittered TWAP plan whose quantities sum to the requested size."""
    if quantity <= 0 or slices < 2 or duration_s <= 0:
        raise ValueError("invalid TWAP parameters")
    rng = random.Random(seed)
    weights = [rng.random() + 0.1 for _ in range(slices)]
    total_weight = sum(weights)
    plan = []
    for index, weight in enumerate(weights):
        size = quantity * weight / total_weight
        plan.append({
            "slice": index,
            "side": side.upper(),
            "quantity": size,
            "scheduled_offset_s": duration_s * (index + 0.5) / slices,
        })
    plan[-1]["quantity"] = quantity - sum(item["quantity"] for item in plan[:-1])
    return plan
