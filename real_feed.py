"""Real, read-only exchange market data adapter.

The bot consumes public exchange OHLCV/order-book/ticker/funding/OI data. It
has no synthetic price generator and no fake-data fallback: if the exchange
cannot supply data, polling raises FeedError and the engine stops rather than
inventing a market.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import time
from typing import Any, Callable, Mapping

from execution_sim import BookLevel, L2Book
from runtime_pipeline import Candle


_EXCHANGE_CLASSES = {
    "binance": "binance",
    "binance_futures": "binanceusdm",
    "bybit": "bybit",
    "bybit_futures": "bybit",
    "kraken": "kraken",
    "okx": "okx",
}
_TIMEFRAME_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000}


class FeedError(RuntimeError):
    """The real exchange could not supply data; never substitute fake data."""


class FeedGapError(FeedError):
    """The exchange returned a non-contiguous candle sequence."""


@dataclass(frozen=True)
class RealPoll:
    new_candles: Mapping[str, list[Candle]]
    books: Mapping[str, L2Book]
    last_prices: Mapping[str, float]
    funding_rates: Mapping[str, float | None]
    open_interest: Mapping[str, float | None]


class RealExchangeFeed:
    def __init__(
        self,
        symbols: tuple[str, ...] | list[str],
        *,
        exchange_id: str = "binance",
        market: str = "spot",
        timeframe: str = "5m",
        history_limit: int = 300,
        poll_limit: int = 10,
        exchange_factory: Callable[[], Any] | None = None,
    ) -> None:
        if timeframe not in _TIMEFRAME_MS:
            raise ValueError(f"unsupported timeframe {timeframe}")
        if not symbols:
            raise ValueError("at least one symbol is required")
        self.symbols = tuple(symbol.upper() for symbol in symbols)
        self.exchange_id = exchange_id
        self.market = market
        self.timeframe = timeframe
        self.timeframe_ms = _TIMEFRAME_MS[timeframe]
        self.history_limit = history_limit
        self.poll_limit = poll_limit
        self.exchange = exchange_factory() if exchange_factory is not None else self._create_exchange()
        self.history: dict[str, list[Candle]] = {symbol: [] for symbol in self.symbols}
        self._last_bar_ts: dict[str, datetime | None] = {symbol: None for symbol in self.symbols}
        self._last_poll_ts: dict[str, float] = {symbol: 0.0 for symbol in self.symbols}

    def _create_exchange(self) -> Any:
        try:
            import ccxt.async_support as ccxt
        except ImportError as exc:  # pragma: no cover
            raise FeedError("ccxt is required for real market data") from exc
        cls_name = _EXCHANGE_CLASSES.get(self.exchange_id)
        if cls_name is None:
            raise FeedError(f"unsupported exchange {self.exchange_id}")
        exchange = getattr(ccxt, cls_name)({"enableRateLimit": True})
        if self.market == "futures":
            try:
                exchange.options["defaultType"] = "swap"
            except Exception:
                pass
        return exchange

    async def close(self) -> None:
        close = getattr(self.exchange, "close", None)
        if close is not None:
            await close()

    def _candle_from_row(self, symbol: str, row: list[Any], book: L2Book | None = None) -> Candle:
        timestamp_ms = int(row[0])
        open_price, high, low, close, volume = (float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]))
        candle_ts = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
        bids = book.bids if book is not None else ()
        asks = book.asks if book is not None else ()
        return Candle(
            symbol=symbol,
            timeframe=self.timeframe,
            candle_ts=candle_ts,
            open=open_price,
            high=high,
            low=low,
            close=close,
            volume=volume,
            bids=bids,
            asks=asks,
            atr=max(high - low, abs(close - open_price), 1e-12),
        )

    def _rows_to_candles(self, symbol: str, rows: list[list[Any]], book: L2Book | None = None) -> list[Candle]:
        candles = [self._candle_from_row(symbol, row, book) for row in rows if len(row) >= 6]
        closes = [candle.close for candle in candles]
        highs = [candle.high for candle in candles]
        lows = [candle.low for candle in candles]
        from features import adx

        for index, candle in enumerate(candles):
            if index == 0:
                candle_atr = max(candle.high - candle.low, abs(candle.close - candle.open), 1e-12)
            else:
                prior = candles[index - 1]
                candle_atr = max(
                    candle.high - candle.low,
                    abs(candle.close - candle.open),
                    abs(candle.close - prior.close),
                    1e-12,
                )
            # Replace the frozen dataclass by rebuilding with a sensible ATR.
            candles[index] = replace(
                candle,
                atr=candle_atr,
                htf_adx=adx(highs[: index + 1], lows[: index + 1], closes[: index + 1], 14),
                htf_ema_fast=self._ema(closes[: index + 1], 12),
                htf_ema_slow=self._ema(closes[: index + 1], 26),
            )
        return candles

    @staticmethod
    def _ema(values: list[float], period: int) -> float:
        if not values:
            return 0.0
        alpha = 2.0 / (period + 1.0)
        ema = values[0]
        for value in values[1:]:
            ema = alpha * value + (1 - alpha) * ema
        return ema

    async def _fetch(self, name: str, *args: Any, **kwargs: Any) -> Any:
        method = getattr(self.exchange, name, None)
        if method is None:
            raise FeedError(f"exchange does not implement {name}")
        try:
            return await method(*args, **kwargs)
        except Exception as exc:
            raise FeedError(f"{name} failed for {args[:1]}: {exc}") from exc

    async def _fetch_book(self, symbol: str) -> L2Book:
        raw = await self._fetch("fetch_order_book", symbol, 20)
        bids = tuple(
            BookLevel(float(entry[0]), float(entry[1]))
            for entry in raw.get("bids", [])
            if len(entry) >= 2 and float(entry[1]) > 0
        )
        asks = tuple(
            BookLevel(float(entry[0]), float(entry[1]))
            for entry in raw.get("asks", [])
            if len(entry) >= 2 and float(entry[1]) > 0
        )
        if not bids or not asks:
            raise FeedError(f"empty order book for {symbol}")
        if min(level.price for level in asks) < max(level.price for level in bids):
            raise FeedError(f"crossed order book for {symbol}")
        return L2Book(bids=bids, asks=asks)

    async def warmup(self) -> dict[str, list[Candle]]:
        """Fetch real historical OHLCV and the current real book."""
        for symbol in self.symbols:
            rows = await self._fetch("fetch_ohlcv", symbol, self.timeframe, None, self.history_limit)
            candles = self._rows_to_candles(symbol, rows)
            now = datetime.now(timezone.utc)
            closed = [
                candle for candle in candles
                if candle.candle_ts + timedelta(milliseconds=self.timeframe_ms) <= now
            ]
            if len(closed) < 50:
                raise FeedError(f"insufficient real history for {symbol}: {len(closed)} candles")
            book = await self._fetch_book(symbol)
            closed[-1] = replace(closed[-1], bids=book.bids, asks=book.asks)
            self.history[symbol] = closed
            self._last_bar_ts[symbol] = closed[-1].candle_ts
            self._last_poll_ts[symbol] = time.time()
        return self.history

    async def poll(self) -> RealPoll:
        """Fetch the newest closed candles and current real book/ticker/funding/OI."""
        new_candles: dict[str, list[Candle]] = {}
        books: dict[str, L2Book] = {}
        last_prices: dict[str, float] = {}
        funding_rates: dict[str, float | None] = {}
        open_interest: dict[str, float | None] = {}
        now = datetime.now(timezone.utc)
        for symbol in self.symbols:
            rows = await self._fetch("fetch_ohlcv", symbol, self.timeframe, None, self.poll_limit)
            candles = self._rows_to_candles(symbol, rows)
            closed = [
                candle for candle in candles
                if candle.candle_ts + timedelta(milliseconds=self.timeframe_ms) <= now
            ]
            last_ts = self._last_bar_ts.get(symbol)
            fresh = [candle for candle in closed if last_ts is None or candle.candle_ts > last_ts]
            if last_ts is not None and fresh and fresh[0].candle_ts > last_ts + timedelta(milliseconds=self.timeframe_ms) + timedelta(seconds=2):
                raise FeedGapError(
                    f"candle gap for {symbol}: expected {last_ts + timedelta(milliseconds=self.timeframe_ms)}, got {fresh[0].candle_ts}"
                )
            if fresh:
                self.history[symbol].extend(fresh)
                self._last_bar_ts[symbol] = fresh[-1].candle_ts
            book = await self._fetch_book(symbol)
            books[symbol] = book
            if self.history[symbol]:
                self.history[symbol][-1] = replace(
                    self.history[symbol][-1], bids=book.bids, asks=book.asks
                )
            ticker = await self._fetch("fetch_ticker", symbol)
            last = ticker.get("last")
            if last is None:
                last = (book.bids[0].price + book.asks[0].price) / 2
            last_prices[symbol] = float(last)
            try:
                funding_raw = await self._fetch("fetch_funding_rate", symbol)
                funding_rates[symbol] = float(funding_raw.get("fundingRate", 0.0))
            except FeedError:
                funding_rates[symbol] = None
            try:
                oi_raw = await self._fetch("fetch_open_interest", symbol)
                open_interest[symbol] = float(
                    oi_raw.get("openInterestAmount", oi_raw.get("openInterest", 0.0))
                )
            except FeedError:
                open_interest[symbol] = None
            new_candles[symbol] = fresh
            self._last_poll_ts[symbol] = time.time()
        return RealPoll(new_candles, books, last_prices, funding_rates, open_interest)
