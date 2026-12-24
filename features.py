"""Deterministic multi-timeframe and derivatives feature calculations."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import pandas as pd

TIMEFRAMES = {"1m": pd.Timedelta(minutes=1), "5m": pd.Timedelta(minutes=5), "15m": pd.Timedelta(minutes=15), "1h": pd.Timedelta(hours=1)}


def funding_zscore(rates: Sequence[float], window: int | None = None) -> float:
    """Z-score of the latest funding sample against its trailing population."""
    values = list(rates[-window:] if window else rates)
    if len(values) < 2:
        return 0.0
    mean = math.fsum(values) / len(values)
    std = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / len(values))
    return (values[-1] - mean) / std if std else 0.0


def basis_bps(perpetual: float, spot: float) -> float:
    if spot <= 0 or perpetual <= 0:
        raise ValueError("prices must be positive")
    return (perpetual - spot) / spot * 10_000.0


def open_interest_divergence(prices: Sequence[float], open_interest: Sequence[float]) -> str:
    """Classify breakout conviction without using future observations."""
    if len(prices) < 2 or len(open_interest) < 2:
        return "insufficient_data"
    price_up = prices[-1] > prices[-2]
    oi_up = open_interest[-1] > open_interest[-2]
    if price_up:
        return "confirmed_long_breakout" if oi_up else "weak_long_breakout"
    if prices[-1] < prices[-2]:
        return "confirmed_short_breakout" if oi_up else "weak_short_breakout"
    return "neutral"


def book_imbalance(bids: Sequence[tuple[float, float]], asks: Sequence[tuple[float, float]], levels: int = 10) -> float:
    """Bid volume share in [0, 1]; 0.5 for empty depth."""
    bid_qty = math.fsum(qty for _, qty in bids[:levels] if qty > 0)
    ask_qty = math.fsum(qty for _, qty in asks[:levels] if qty > 0)
    total = bid_qty + ask_qty
    return bid_qty / total if total else 0.5


def cumulative_volume_delta(trades: Iterable[Mapping[str, float | str]]) -> float:
    """Aggressor-signed trade volume (unlike a depth-change OFI proxy)."""
    return math.fsum(float(t["qty"]) * (1 if str(t["side"]).lower() == "buy" else -1) for t in trades)


def align_timeframes(frames: Mapping[str, pd.DataFrame], columns: Sequence[str] | None = None, base: str = "1m") -> pd.DataFrame:
    """As-of join *closed* higher-timeframe candles, preventing lookahead.

    Input timestamps denote candle-open UTC times. A higher timeframe candle
    becomes visible only after its duration elapses, not when it opens.
    """
    if base not in frames:
        raise ValueError(f"missing base timeframe {base}")
    columns = list(columns or ["open", "high", "low", "close", "volume"])
    base_frame = frames[base]
    result = base_frame.sort_values("timestamp").reset_index(drop=True)
    for timeframe, frame in frames.items():
        if timeframe == base:
            continue
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"unsupported timeframe {timeframe}")
        renamed = {column: f"{column}_{timeframe}" for column in columns}
        right = frame[["timestamp", *columns]].sort_values("timestamp").rename(columns=renamed).copy()
        right["timestamp"] = right["timestamp"] + TIMEFRAMES[timeframe]
        result = pd.merge_asof(result, right, on="timestamp", direction="backward", allow_exact_matches=True)
    return result


def adx(highs: Sequence[float], lows: Sequence[float], closes: Sequence[float], period: int = 14) -> float:
    """Average directional index using the latest same-period TR/DM averages.

    The common smoothing seed differs across vendors; this function documents
    the simple trailing seed used consistently in backtest and live paths.
    """
    if period < 1 or len(closes) < 2:
        return 0.0
    tr: list[float] = []
    plus: list[float] = []
    minus: list[float] = []
    for i in range(1, len(closes)):
        up = highs[i] - highs[i - 1]
        down = lows[i - 1] - lows[i]
        tr.append(max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1])))
        plus.append(up if up > down and up > 0 else 0.0)
        minus.append(down if down > up and down > 0 else 0.0)
    tr_window, plus_window, minus_window = tr[-period:], plus[-period:], minus[-period:]
    atr = math.fsum(tr_window) / len(tr_window)
    if atr <= 0:
        return 0.0
    plus_di = 100 * (math.fsum(plus_window) / len(plus_window)) / atr
    minus_di = 100 * (math.fsum(minus_window) / len(minus_window)) / atr
    return 100 * abs(plus_di - minus_di) / (plus_di + minus_di) if plus_di + minus_di else 0.0
