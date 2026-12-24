from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from real_feed import FeedError, FeedGapError, RealExchangeFeed


class StubExchange:
    def __init__(self, rows: dict[str, list[list[float]]], books: dict[str, dict]):
        self.rows = rows
        self.books = books
        self.fail_ohlcv = False

    async def fetch_ohlcv(self, symbol, timeframe, since=None, limit=None):
        if self.fail_ohlcv:
            raise RuntimeError("stub exchange failure")
        return self.rows[symbol]

    async def fetch_order_book(self, symbol, limit=20):
        return self.books[symbol]

    async def fetch_ticker(self, symbol):
        return {"last": self.books[symbol]["asks"][0][0]}

    async def fetch_funding_rate(self, symbol):
        return {"fundingRate": 0.0001}

    async def fetch_open_interest(self, symbol):
        return {"openInterestAmount": 1234.5}


def rows_for(symbol: str, count: int = 120, timeframe_minutes: int = 1) -> list[list[float]]:
    now = datetime.now(timezone.utc).replace(microsecond=0)
    start = now - timedelta(minutes=5 + timeframe_minutes * count)
    rows = []
    price = 100_000.0
    for index in range(count):
        ts = int((start + timedelta(minutes=timeframe_minutes * index)).timestamp() * 1000)
        close = price * (1.0 + (0.0002 if index % 3 == 0 else -0.0001))
        rows.append([ts, price, close * 1.001, close * 0.999, close, 10.0 + index])
        price = close
    return rows


def make_feed(rows, books, **kwargs):
    exchange = StubExchange(rows, books)
    feed = RealExchangeFeed(
        ("BTC/USDT",),
        exchange_factory=lambda: exchange,
        timeframe=kwargs.pop("timeframe", "1m"),
        **kwargs,
    )
    return feed, exchange


def test_warmup_uses_only_real_exchange_rows_and_current_book():
    rows = rows_for("BTC/USDT")
    books = {"BTC/USDT": {"bids": [[99_990.0, 1.0]], "asks": [[100_010.0, 1.0]]}}
    feed, _ = make_feed({"BTC/USDT": rows}, books)
    history = asyncio.run(feed.warmup())
    bars = history["BTC/USDT"]
    assert len(bars) == 120
    assert bars[0].close == rows[0][4]
    assert bars[-1].close == rows[-1][4]
    assert bars[-1].bids[0].price == 99_990.0
    assert bars[-1].asks[0].price == 100_010.0
    assert all(bar.atr > 0 for bar in bars)


def test_poll_returns_only_new_closed_candles_and_current_book():
    rows = rows_for("BTC/USDT")
    books = {"BTC/USDT": {"bids": [[99_990.0, 1.0]], "asks": [[100_010.0, 1.0]]}}
    feed, _ = make_feed({"BTC/USDT": rows}, books)
    asyncio.run(feed.warmup())
    poll = asyncio.run(feed.poll())
    assert poll.new_candles["BTC/USDT"] == []

    new_row = [rows[-1][0] + 60_000, rows[-1][4] * 1.001, rows[-1][4] * 1.002,
               rows[-1][4] * 0.999, rows[-1][4] * 1.0005, 5.0]
    rows.append(new_row)
    books["BTC/USDT"] = {"bids": [[99_980.0, 2.0]], "asks": [[100_020.0, 2.0]]}
    poll = asyncio.run(feed.poll())
    assert len(poll.new_candles["BTC/USDT"]) == 1
    assert poll.new_candles["BTC/USDT"][0].close == new_row[4]
    assert poll.books["BTC/USDT"].bids[0].price == 99_980.0
    assert poll.last_prices["BTC/USDT"] == 100_020.0
    assert poll.funding_rates["BTC/USDT"] == pytest.approx(0.0001)
    assert poll.open_interest["BTC/USDT"] == pytest.approx(1234.5)


def test_poll_rejects_candle_gaps():
    rows = rows_for("BTC/USDT")
    books = {"BTC/USDT": {"bids": [[99_990.0, 1.0]], "asks": [[100_010.0, 1.0]]}}
    feed, _ = make_feed({"BTC/USDT": rows}, books)
    asyncio.run(feed.warmup())
    # Replace the newest row with a bar 5 minutes later, skipping a minute.
    rows[-1][0] = rows[-1][0] + 4 * 60_000
    rows.append([rows[-1][0] + 60_000, rows[-1][4], rows[-1][4], rows[-1][4], rows[-1][4], 1.0])
    with pytest.raises(FeedGapError):
        asyncio.run(feed.poll())


def test_exchange_failure_raises_instead_of_using_fake_data():
    rows = rows_for("BTC/USDT")
    books = {"BTC/USDT": {"bids": [[99_990.0, 1.0]], "asks": [[100_010.0, 1.0]]}}
    feed, exchange = make_feed({"BTC/USDT": rows}, books)
    asyncio.run(feed.warmup())
    exchange.fail_ohlcv = True
    with pytest.raises(FeedError):
        asyncio.run(feed.poll())
