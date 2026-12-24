"""Market data acquisition via CCXT + pandas.

Provides a unified, read-only market data layer:
- OHLCV candles (1m/5m/15m/1h) from Binance spot + USDT-M futures and Bybit
- Order book snapshots (L2)
- Ticker / 24h stats (price, change, volume, quote volume)
- Open interest (futures)
- Funding rate (futures)

All functions return pandas DataFrames / dicts. No signing, no order placement.
API keys are optional (raise rate limits for public endpoints); secrets never
leak into logs or the agent tool surface.

Dependencies: ccxt, pandas (pandas-ta optional for indicator computation).
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

try:
    import ccxt.async_support as ccxt_async
    import ccxt  # sync for REST convenience
    _CCXT_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _CCXT_AVAILABLE = False

try:
    import pandas_ta as ta  # noqa: F401
    _PANDAS_TA_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _PANDAS_TA_AVAILABLE = False

EXCHANGE_MAP = {
    "binance": "binance",
    "binance_futures": "binanceusdm",
    "bybit": "bybit",
    "bybit_futures": "bybit",
}


@dataclass
class MarketDataConfig:
    exchange: str = "binance"
    market: str = "spot"  # "spot" | "futures"
    symbols: list[str] = field(default_factory=lambda: ["BTC/USDT"])
    timeframes: list[str] = field(default_factory=lambda: ["1m", "5m", "15m", "1h"])
    ohlcv_limit: int = 500
    api_key: str | None = None
    api_secret: str | None = None
    enable_rate_limit: bool = True
    sandbox: bool = False  # testnet where supported


class MarketData:
    """Thin wrapper around CCXT async + pandas for market data retrieval.

    Methods are async where they touch the network; sync helpers operate on
    locally cached DataFrames.
    """

    def __init__(self, config: MarketDataConfig | None = None) -> None:
        self.config = config or MarketDataConfig()
        self._exchange: Any | None = None
        self._ohlcv_cache: dict[str, pd.DataFrame] = {}
        self._ticker_cache: dict[str, dict[str, Any]] = {}

    async def _client(self) -> Any:
        if not _CCXT_AVAILABLE:
            raise RuntimeError("ccxt not installed: pip install ccxt pandas")
        if self._exchange is None:
            cls = getattr(ccxt_async, EXCHANGE_MAP.get(self.config.exchange, self.config.exchange))
            opts: dict[str, Any] = {
                "enableRateLimit": self.config.enable_rate_limit,
            }
            if self.config.api_key:
                opts["apiKey"] = self.config.api_key
            if self.config.api_secret:
                opts["secret"] = self.config.api_secret
            if self.config.sandbox:
                opts["options"] = {"defaultType": "swap" if self.config.market == "futures" else "spot"}
            self._exchange = cls(opts)
            if self.config.market == "futures":
                try:
                    self._exchange.options["defaultType"] = "swap"
                except Exception:
                    pass
        return self._exchange

    async def close(self) -> None:
        if self._exchange is not None:
            await self._exchange.close()
            self._exchange = None

    async def fetch_ohlcv(self, symbol: str, timeframe: str = "1m", limit: int | None = None) -> pd.DataFrame:
        """Fetch OHLCV candles as a pandas DataFrame with columns:
        [timestamp, open, high, low, close, volume] + derived returns."""
        exchange = await self._client()
        limit = limit or self.config.ohlcv_limit
        raw = await exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.sort_values("timestamp").reset_index(drop=True)
        df["return_1"] = df["close"].pct_change()
        df["log_return"] = (df["close"] / df["close"].shift(1)).apply(lambda x: __import__("math").log(x) if x > 0 else 0.0)
        self._ohlcv_cache[f"{symbol}:{timeframe}"] = df
        return df

    async def fetch_order_book(self, symbol: str, limit: int = 50) -> dict[str, Any]:
        exchange = await self._client()
        ob = await exchange.fetch_order_book(symbol, limit=limit)
        return {
            "symbol": symbol,
            "timestamp": ob.get("timestamp"),
            "datetime": ob.get("datetime"),
            "bids": ob.get("bids", []),
            "asks": ob.get("asks", []),
            "bid_depth_usd": sum(p * q for p, q in ob.get("bids", [])[:20]),
            "ask_depth_usd": sum(p * q for p, q in ob.get("asks", [])[:20]),
            "spread": (ob["asks"][0][0] - ob["bids"][0][0]) if ob.get("asks") and ob.get("bids") else 0.0,
        }

    async def fetch_ticker(self, symbol: str) -> dict[str, Any]:
        exchange = await self._client()
        tk = await exchange.fetch_ticker(symbol)
        self._ticker_cache[symbol] = tk
        return {
            "symbol": symbol,
            "last": tk.get("last"),
            "bid": tk.get("bid"),
            "ask": tk.get("ask"),
            "high": tk.get("high"),
            "low": tk.get("low"),
            "change": tk.get("change"),
            "percentage": tk.get("percentage"),
            "base_volume": tk.get("baseVolume"),
            "quote_volume": tk.get("quoteVolume"),
            "timestamp": tk.get("timestamp"),
        }

    async def fetch_open_interest(self, symbol: str) -> float | None:
        if not _CCXT_AVAILABLE:
            return None
        exchange = await self._client()
        try:
            oi = await exchange.fetch_open_interest(symbol)
            return float(oi.get("openInterestAmount", oi.get("openInterest", 0.0) or 0.0))
        except Exception:
            return None

    async def fetch_funding_rate(self, symbol: str) -> float | None:
        exchange = await self._client()
        try:
            fr = await exchange.fetch_funding_rate(symbol)
            return float(fr.get("fundingRate", 0.0) or 0.0)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Local analysis on cached DataFrames
    # ------------------------------------------------------------------
    def get_ohlcv(self, symbol: str, timeframe: str = "1m") -> pd.DataFrame | None:
        return self._ohlcv_cache.get(f"{symbol}:{timeframe}")

    def latest_close(self, symbol: str, timeframe: str = "1m") -> float | None:
        df = self.get_ohlcv(symbol, timeframe)
        if df is None or df.empty:
            return None
        return float(df["close"].iloc[-1])

    def ohlcv_summary(self, symbol: str, timeframe: str = "1m") -> dict[str, Any]:
        df = self.get_ohlcv(symbol, timeframe)
        if df is None or df.empty:
            return {}
        close = df["close"]
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "rows": len(df),
            "first_ts": str(df["timestamp"].iloc[0]),
            "last_ts": str(df["timestamp"].iloc[-1]),
            "latest_close": float(close.iloc[-1]),
            "high_24h": float(close.max()),
            "low_24h": float(close.min()),
            "change_pct": float((close.iloc[-1] / close.iloc[0] - 1.0) * 100.0) if len(close) > 1 else 0.0,
            "volume_sum": float(df["volume"].sum()),
            "volatility_pct": float(close.pct_change().std() * 100.0) if len(close) > 1 else 0.0,
        }


def market_data_available() -> dict[str, bool]:
    return {"ccxt": _CCXT_AVAILABLE, "pandas_ta": _PANDAS_TA_AVAILABLE}
