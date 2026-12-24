"""Local technical indicators & regime classification (zero external data).

All indicators are computed in pure Python from the ring-buffer / depth book
state maintained by ws_runner.py. No market-math or risk logic is delegated to
an LLM; indicators only enrich the StatPacket that the MoE router consumes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IndicatorSnapshot:
    """Point-in-time indicator values for one symbol."""

    ema_12: float
    ema_26: float
    ema_50: float
    ema_200: float
    rsi_14: float
    macd_line: float
    macd_signal: float
    macd_hist: float
    bb_middle: float
    bb_upper: float
    bb_lower: float
    bb_position: float  # 0 = at lower band, 1 = at upper band, -1 if undefined
    stoch_k: float
    stoch_d: float
    atr: float
    atr_pct: float  # ATR as % of mid
    vwap: float
    vwap_distance_bps: float  # mid vs VWAP in bps
    regime: str  # "trend_up" | "trend_down" | "ranging" | "volatile"


def ema(values: list[float], period: int) -> float:
    if not values:
        return 0.0
    if len(values) < period:
        # not enough history: use latest value as a stable fallback
        return values[-1]
    alpha = 2.0 / (period + 1.0)
    result = values[0]
    for v in values[1:]:
        result = alpha * v + (1.0 - alpha) * result
    return result


def rsi(values: list[float], period: int = 14) -> float:
    if len(values) < period + 1:
        return 50.0
    gains = 0.0
    losses = 0.0
    for i in range(1, period + 1):
        change = values[i] - values[i - 1]
        if change > 0:
            gains += change
        else:
            losses -= change
    avg_gain = gains / period
    avg_loss = losses / period
    if avg_loss == 0.0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def macd(values: list[float]) -> tuple[float, float, float]:
    """Return (macd_line, signal_line, histogram)."""
    if len(values) < 26:
        return 0.0, 0.0, 0.0
    # approximate EMA series via recursive calculation over the full window
    fast = _ema_series(values, 12)
    slow = _ema_series(values, 26)
    line = fast[-1] - slow[-1]
    # signal = EMA(9) of the macd line series; approximate with last 9 diffs
    diffs = [f - s for f, s in zip(fast, slow)]
    signal = _ema_series(diffs, 9)[-1] if len(diffs) >= 9 else line
    return line, signal, line - signal


def _ema_series(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def bollinger(values: list[float], period: int = 20, std_dev: float = 2.0) -> tuple[float, float, float]:
    if len(values) < period:
        mid = values[-1] if values else 0.0
        return mid, mid, mid
    window = values[-period:]
    mean = sum(window) / len(window)
    variance = sum((v - mean) ** 2 for v in window) / len(window)
    sigma = variance**0.5
    return mean, mean + std_dev * sigma, mean - std_dev * sigma


def stochastic(
    highs: list[float], lows: list[float], closes: list[float], period: int = 14
) -> tuple[float, float]:
    if len(closes) < period:
        return 50.0, 50.0
    window_high = max(highs[-period:])
    window_low = min(lows[-period:])
    close = closes[-1]
    if window_high == window_low:
        k = 50.0
    else:
        k = (close - window_low) / (window_high - window_low) * 100.0
    # %D = 3-period SMA of %K; approximate with last value as %K if no history
    d = k
    return k, d


def atr_true_range(highs: list[float], lows: list[float], closes: list[float], period: int = 14) -> float:
    if len(closes) < 2:
        return 0.0
    true_ranges: list[float] = []
    for i in range(1, len(closes)):
        high = highs[i] if i < len(highs) else closes[i]
        low = lows[i] if i < len(lows) else closes[i]
        prev_close = closes[i - 1]
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        true_ranges.append(tr)
    if not true_ranges:
        return 0.0
    window = true_ranges[-period:] if len(true_ranges) >= period else true_ranges
    return sum(window) / len(window)


def vwap_from_depth(
    bids: list[tuple[float, float]], asks: list[tuple[float, float]], mid: float
) -> tuple[float, float]:
    """Volume-weighted average price from the top of book + distance in bps.

    Uses the best 10 levels each side as a liquidity-weighted anchor. Returns
    (vwap, distance_bps). Falls back to mid if no depth.
    """
    total_qty = 0.0
    weighted = 0.0
    for price, qty in bids[:10] + asks[:10]:
        if qty <= 0:
            continue
        weighted += price * qty
        total_qty += qty
    if total_qty <= 0 or mid <= 0:
        return mid, 0.0
    vwap = weighted / total_qty
    distance_bps = ((mid - vwap) / vwap) * 10_000.0
    return vwap, distance_bps


def depth_usd_within(
    bids: list[tuple[float, float]], asks: list[tuple[float, float]], mid: float, pct: float = 0.02
) -> float:
    """USD value of depth within ±pct of mid (liquidity / slippage risk gauge)."""
    low = mid * (1.0 - pct)
    high = mid * (1.0 + pct)
    usd = 0.0
    for price, qty in bids:
        if low <= price <= high:
            usd += price * qty
    for price, qty in asks:
        if low <= price <= high:
            usd += price * qty
    return usd


def classify_regime(
    ema_fast: float,
    ema_slow: float,
    atr_pct: float,
    bb_position: float,
    volume_ratio: float | None = None,
) -> str:
    """Classify market regime: trend_up, trend_down, ranging, volatile.

    Heuristics (all local, tunable):
    - volatile: ATR% > 2% or price outside Bollinger bands
    - trend_up: EMA fast above slow AND price above upper band region
    - trend_down: EMA fast below slow AND price below lower band region
    - ranging: otherwise
    """
    if atr_pct > 2.0 or bb_position < 0.0 or bb_position > 1.0:
        return "volatile"
    if ema_fast > ema_slow * 1.0005:
        return "trend_up"
    if ema_fast < ema_slow * 0.9995:
        return "trend_down"
    return "ranging"


def compute_indicators(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    volumes: list[float] | None = None,
    depth_bids: list[tuple[float, float]] | None = None,
    depth_asks: list[tuple[float, float]] | None = None,
    mid: float | None = None,
) -> IndicatorSnapshot:
    """Full indicator snapshot from price history + optional depth."""
    mid = mid or (closes[-1] if closes else 0.0)
    ema_12 = ema(closes, 12)
    ema_26 = ema(closes, 26)
    ema_50 = ema(closes, 50)
    ema_200 = ema(closes, 200)
    rsi_val = rsi(closes, 14)
    macd_line, macd_signal, macd_hist = macd(closes)
    bb_mid, bb_up, bb_low = bollinger(closes, 20, 2.0)
    bb_pos = (mid - bb_low) / (bb_up - bb_low) if bb_up > bb_low else -1.0
    stoch_k, stoch_d = stochastic(highs, lows, closes, 14)
    atr_val = atr_true_range(highs, lows, closes, 14)
    atr_pct = (atr_val / mid * 100.0) if mid > 0 else 0.0

    depth_bids = depth_bids or []
    depth_asks = depth_asks or []
    vwap_val, vwap_dist = vwap_from_depth(depth_bids, depth_asks, mid) if mid > 0 else (mid, 0.0)

    regime = classify_regime(ema_12, ema_26, atr_pct, bb_pos)

    return IndicatorSnapshot(
        ema_12=ema_12,
        ema_26=ema_26,
        ema_50=ema_50,
        ema_200=ema_200,
        rsi_14=rsi_val,
        macd_line=macd_line,
        macd_signal=macd_signal,
        macd_hist=macd_hist,
        bb_middle=bb_mid,
        bb_upper=bb_up,
        bb_lower=bb_low,
        bb_position=bb_pos,
        stoch_k=stoch_k,
        stoch_d=stoch_d,
        atr=atr_val,
        atr_pct=atr_pct,
        vwap=vwap_val,
        vwap_distance_bps=vwap_dist,
        regime=regime,
    )


def indicator_summary(indicators: IndicatorSnapshot) -> dict[str, Any]:
    """JSON-serializable summary for MoE router payload."""
    return {
        "ema_delta_pct": round(((indicators.ema_12 - indicators.ema_26) / max(indicators.ema_26, 1e-9)) * 100, 4),
        "rsi_14": round(indicators.rsi_14, 2),
        "macd_hist": round(indicators.macd_hist, 6),
        "bb_position": round(indicators.bb_position, 4),
        "stoch_k": round(indicators.stoch_k, 2),
        "atr_pct": round(indicators.atr_pct, 4),
        "vwap_distance_bps": round(indicators.vwap_distance_bps, 2),
        "regime": indicators.regime,
    }
