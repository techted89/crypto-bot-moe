"""Technical indicators via pandas-ta, with pure-Python fallback.

pandas-ta is optional (it pulls numba/scipy which may not build on all hosts).
When pandas-ta is available, this module computes indicators on pandas
DataFrames in vectorized form. When unavailable, it falls back to the pure
Python implementations in `indicators.py` applied per-symbol.

All functions are deterministic and side-effect free: they take a DataFrame
and return a DataFrame with appended indicator columns. Market math is never
delegated to an LLM.
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

_PANDAS_TA_AVAILABLE = False

def _load_ta():
    """Import pandas_ta lazily; returns the module or None."""
    global _PANDAS_TA_AVAILABLE
    try:
        import pandas_ta as ta_mod  # type: ignore
        _PANDAS_TA_AVAILABLE = True
        return ta_mod
    except Exception:  # pragma: no cover - optional dependency
        _PANDAS_TA_AVAILABLE = False
        return None

from indicators import (  # noqa: E402
    ema as _py_ema,
    rsi as _py_rsi,
    macd as _py_macd,
    bollinger as _py_bb,
    stochastic as _py_stoch,
    atr_true_range as _py_atr,
    compute_indicators as _py_compute_indicators,
)


def available() -> bool:
    return _PANDAS_TA_AVAILABLE


def _ensure_columns(df: pd.DataFrame) -> None:
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Append common technical indicator columns to an OHLCV DataFrame.

    Returns a new DataFrame (does not mutate in place). Columns added:
    ema_12, ema_26, ema_50, ema_200, rsi_14, macd, macd_signal, macd_hist,
    bb_middle, bb_upper, bb_lower, bb_position, stoch_k, stoch_d, atr,
    atr_pct, vwap, vwap_distance_bps, regime.
    """
    _ensure_columns(df)
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]
    volume = out["volume"]

    if _PANDAS_TA_AVAILABLE:
        try:
            ta = _load_ta()
            if ta is None:
                raise ImportError("pandas_ta unavailable")
            out["ema_12"] = ta.ema(close, length=12)
            out["ema_26"] = ta.ema(close, length=26)
            out["ema_50"] = ta.ema(close, length=50)
            out["ema_200"] = ta.ema(close, length=200)
            out["rsi_14"] = ta.rsi(close, length=14)
            macd_df = ta.macd(close, fast=12, slow=26, signal=9)
            if macd_df is not None and not macd_df.empty:
                macd_col = [c for c in macd_df.columns if "MACD" in c.upper() and "HIST" not in c.upper()]
                sig_col = [c for c in macd_df.columns if "MACD" in c.upper() and "SIGNAL" in c.upper()]
                hist_col = [c for c in macd_df.columns if "HIST" in c.upper()]
                out["macd"] = macd_df[macd_col[0]] if macd_col else 0.0
                out["macd_signal"] = macd_df[sig_col[0]] if sig_col else 0.0
                out["macd_hist"] = macd_df[hist_col[0]] if hist_col else 0.0
            bb = ta.bbands(close, length=20, std=2.0)
            if bb is not None and not bb.empty:
                bb_cols = [c for c in bb.columns if "BBB" not in c.upper()]
                out["bb_middle"] = bb[bb_cols[0]] if len(bb_cols) > 0 else close
                out["bb_upper"] = bb[bb_cols[1]] if len(bb_cols) > 1 else close
                out["bb_lower"] = bb[bb_cols[2]] if len(bb_cols) > 2 else close
            out["stoch_k"] = ta.stoch(high, low, close, k=14)["STOCHk_14_3_3"] if hasattr(ta.stoch(high, low, close, k=14), "__getitem__") else 50.0
            out["atr"] = ta.atr(high, low, close, length=14)
        except Exception:
            # Fall through to pure Python below
            pass

    if not _PANDAS_TA_AVAILABLE:
        closes = close.tolist()
        highs = high.tolist()
        lows = low.tolist()
        out["ema_12"] = pd.Series([_py_ema(closes[: i + 1], 12) for i in range(len(closes))], index=out.index)
        out["ema_26"] = pd.Series([_py_ema(closes[: i + 1], 26) for i in range(len(closes))], index=out.index)
        out["ema_50"] = pd.Series([_py_ema(closes[: i + 1], 50) for i in range(len(closes))], index=out.index)
        out["ema_200"] = pd.Series([_py_ema(closes[: i + 1], 200) for i in range(len(closes))], index=out.index)
        out["rsi_14"] = pd.Series([_py_rsi(closes[: i + 1], 14) for i in range(len(closes))], index=out.index)
        macd_vals = [_py_macd(closes[: i + 1]) for i in range(len(closes))]
        out["macd"] = pd.Series([m[0] for m in macd_vals], index=out.index)
        out["macd_signal"] = pd.Series([m[1] for m in macd_vals], index=out.index)
        out["macd_hist"] = pd.Series([m[2] for m in macd_vals], index=out.index)
        bb_vals = [_py_bb(closes[: i + 1], 20, 2.0) for i in range(len(closes))]
        out["bb_middle"] = pd.Series([b[0] for b in bb_vals], index=out.index)
        out["bb_upper"] = pd.Series([b[1] for b in bb_vals], index=out.index)
        out["bb_lower"] = pd.Series([b[2] for b in bb_vals], index=out.index)
        stoch_vals = [_py_stoch(highs[: i + 1], lows[: i + 1], closes[: i + 1], 14) for i in range(len(closes))]
        out["stoch_k"] = pd.Series([s[0] for s in stoch_vals], index=out.index)
        out["stoch_d"] = pd.Series([s[1] for s in stoch_vals], index=out.index)
        atr_vals = [_py_atr(highs[: i + 1], lows[: i + 1], closes[: i + 1], 14) for i in range(len(closes))]
        out["atr"] = pd.Series(atr_vals, index=out.index)

    mid = close
    bb_upper = out.get("bb_upper", close)
    bb_lower = out.get("bb_lower", close)
    out["bb_position"] = (mid - bb_lower) / (bb_upper - bb_lower).replace(0, math.nan)
    out["bb_position"] = out["bb_position"].fillna(-1.0)
    out["atr_pct"] = (out["atr"] / mid) * 100.0

    # VWAP (cumulative typical price * volume / cumulative volume)
    typical = (high + low + close) / 3.0
    out["vwap"] = (typical * volume).cumsum() / volume.cumsum().replace(0, math.nan)
    out["vwap"] = out["vwap"].fillna(close)
    out["vwap_distance_bps"] = ((mid - out["vwap"]) / out["vwap"].replace(0, math.nan)) * 10_000.0
    out["vwap_distance_bps"] = out["vwap_distance_bps"].fillna(0.0)

    # Regime classification (vectorized heuristic)
    ema_fast = out["ema_12"]
    ema_slow = out["ema_26"]
    atr_pct = out["atr_pct"]
    bb_pos = out["bb_position"]
    regime = pd.Series("ranging", index=out.index, dtype=object)
    regime[(atr_pct > 2.0) | (bb_pos < 0.0) | (bb_pos > 1.0)] = "volatile"
    regime[(ema_fast > ema_slow * 1.0005) & (regime != "volatile")] = "trend_up"
    regime[(ema_fast < ema_slow * 0.9995) & (regime != "volatile")] = "trend_down"
    out["regime"] = regime

    return out


def latest_indicators(df: pd.DataFrame) -> dict[str, Any]:
    """Return the most recent row's indicators as a plain dict."""
    if df.empty:
        return {}
    row = df.iloc[-1]
    return {col: (float(row[col]) if pd.api.types.is_numeric_dtype(df[col]) else str(row[col]))
            for col in df.columns if col not in ("timestamp", "open", "high", "low", "close", "volume")}


def regime_from_df(df: pd.DataFrame) -> str:
    """Return the latest regime label."""
    if "regime" not in df.columns or df.empty:
        return "ranging"
    return str(df["regime"].iloc[-1])


# Detect pandas_ta availability at import time.
_load_ta()


def snapshot_from_ohlcv(df: pd.DataFrame, symbol: str = "") -> dict[str, Any]:
    """Convert the latest OHLCV row + indicators into a StatPacket-compatible dict."""
    if df.empty:
        return {}
    row = df.iloc[-1]
    ind = latest_indicators(df)
    return {
        "symbol": symbol,
        "bid": float(row.get("close", 0.0)),  # OHLCV lacks bid/ask; use close as proxy
        "ask": float(row.get("close", 0.0)),
        "atr": float(ind.get("atr", 0.0)),
        "ema_fast": float(ind.get("ema_12", row.get("close", 0.0))),
        "ema_slow": float(ind.get("ema_26", row.get("close", 0.0))),
        "regime": ind.get("regime", "ranging"),
        "rsi_14": float(ind.get("rsi_14", 50.0)),
        "macd_hist": float(ind.get("macd_hist", 0.0)),
        "bb_position": float(ind.get("bb_position", -1.0)),
        "atr_pct": float(ind.get("atr_pct", 0.0)),
        "vwap_distance_bps": float(ind.get("vwap_distance_bps", 0.0)),
    }
