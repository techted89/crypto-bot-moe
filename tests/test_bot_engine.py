from __future__ import annotations

from decimal import Decimal
import asyncio
from datetime import datetime, timedelta, timezone
import threading
import time

from bot_engine import BotEngine, BotEngineConfig
from bot_ledger import BotLedger
from real_feed import RealExchangeFeed


class StubExchange:
    def __init__(self, rows: dict[str, list[list[float]]], books: dict[str, dict]):
        self.rows = rows
        self.books = books
        self.appended = 0

    async def fetch_ohlcv(self, symbol, timeframe, since=None, limit=None):
        if self.appended < 500:
            for _ in range(5):
                base = self.rows[symbol][-1]
                ts = base[0] + 60_000
                close = base[4] * (1.01 if self.appended % 2 else 0.99)
                self.rows[symbol].append([ts, close * 0.999, close * 1.001, close * 0.998, close, 3.0])
                self.appended += 1
        rows = self.rows[symbol]
        return rows[-limit:] if limit else rows

    async def fetch_order_book(self, symbol, limit=20):
        return self.books[symbol]

    async def fetch_ticker(self, symbol):
        return {"last": self.books[symbol]["asks"][0][0]}

    async def fetch_funding_rate(self, symbol):
        return {"fundingRate": 0.0001}

    async def fetch_open_interest(self, symbol):
        return {"openInterestAmount": 1000.0}


def rows_for(symbol: str, count: int = 120):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    start = now - timedelta(minutes=120 + count)
    rows = []
    price = 100_000.0
    for index in range(count):
        ts = int((start + timedelta(minutes=index)).timestamp() * 1000)
        close = price * (1.0 + (0.0002 if index % 3 == 0 else -0.0001))
        rows.append([ts, price, close * 1.001, close * 0.999, close, 10.0 + index])
        price = close
    return rows


def make_engine(tmp_path, *, bars=120):
    rows = rows_for("BTC/USDT", 120)
    books = {"BTC/USDT": {"bids": [[99_990.0, 1.0]], "asks": [[100_010.0, 1.0]]}}
    exchange = StubExchange({"BTC/USDT": rows}, books)
    feed = RealExchangeFeed(
        ("BTC/USDT",),
        exchange_factory=lambda: exchange,
        timeframe="1m",
        history_limit=120,
    )
    return BotEngine(
        BotEngineConfig(
            symbols=("BTC/USDT",),
            starting_balance=Decimal("10000"),
            bars=bars,
            timeframe="1m",
            db_path=tmp_path / "bot.sqlite",
            runtime_db_path=tmp_path / "runtime.sqlite",
        ),
        feed=feed,
    )


def test_engine_uses_real_exchange_and_records_fills(tmp_path):
    engine = make_engine(tmp_path)
    status = asyncio.run(engine.run(max_bars=60, interval_s=0))
    assert status["bars_processed"] >= 60
    assert status["fills_total"] > 0
    assert status["equity"] > 0
    assert status["cash"] >= 0
    assert status["stop_requested"] is False


def make_multi_engine(tmp_path, *, symbols=("BTC/USDT", "ETH/USDT"), strategies=("moe-multi", "ema_cross")):
    rows = {symbol: rows_for(symbol, 120) for symbol in symbols}
    books = {
        symbol: {"bids": [[99_990.0, 1.0]], "asks": [[100_010.0, 1.0]]}
        for symbol in symbols
    }
    exchange = StubExchange(rows, books)
    feed = RealExchangeFeed(
        symbols,
        exchange_factory=lambda: exchange,
        timeframe="1m",
        history_limit=120,
    )
    return BotEngine(
        BotEngineConfig(
            symbols=symbols,
            starting_balance=Decimal("10000"),
            bars=120,
            timeframe="1m",
            market="futures",
            max_leverage=2.0,
            strategies=strategies,
            strategy_map={symbol: strategies for symbol in symbols},
            db_path=tmp_path / "multi.sqlite",
            runtime_db_path=tmp_path / "multi_runtime.sqlite",
        ),
        feed=feed,
    )


def test_engine_multi_symbol_multi_strategy_futures(tmp_path):
    engine = make_multi_engine(tmp_path)
    status = asyncio.run(engine.run(max_bars=40, interval_s=0))
    assert len(status["tasks"]) == 2
    assert status["fills_total"] > 0
    assert len(engine.last_strategy_reports) >= 3
    assert engine._spec("BTC/USDT").market_type == "linear_perp"
    assert all(task["bars"] > 0 for task in status["tasks"])


def test_engine_topup_is_visible_to_later_iterations(tmp_path):
    engine = make_engine(tmp_path, bars=80)
    asyncio.run(engine.run(max_bars=20))
    engine.add_balance(Decimal("500"), note="test topup")
    asyncio.run(engine.run(max_bars=40))
    status = engine.status()
    assert status["deposited"] >= 10500
    assert status["bars_processed"] > 0


def test_engine_stop_control_halts_the_loop(tmp_path):
    engine = make_engine(tmp_path, bars=1000)

    async def scenario():
        await engine.iterate()
        engine.request_stop()
        return await engine.run(max_bars=1000)

    status = asyncio.run(scenario())
    assert status["bars_processed"] >= 1
    assert status["stop_requested"] is True


def test_engine_pause_halts_processing(tmp_path):
    engine = make_engine(tmp_path, bars=1000)
    engine.set_paused(True)
    status = asyncio.run(engine.run(max_bars=100))
    assert status["bars_processed"] == 0
    assert status["paused"] is True


def test_status_exposes_components_and_moe_agent(tmp_path):
    engine = make_engine(tmp_path)
    status = asyncio.run(engine.run(max_bars=10))
    components = status["components"]
    for name in ("data_feed", "ingestion", "strategy_risk", "oms_execution", "ledger", "automation", "moe_agent", "controls"):
        assert name in components
    assert components["moe_agent"]["mode"] == "local_deterministic"
    assert components["moe_agent"]["last_action"] in {"BUY", "SELL", "HOLD"}
    assert components["controls"]["bars_processed"] == status["bars_processed"]
    from bot_tui import _component_lines

    rendered = "\n".join(_component_lines(status))
    assert "moe_agent" in rendered
    assert "data_feed" in rendered


def test_start_clears_stale_stop_control(tmp_path):
    stale = make_engine(tmp_path)
    stale.request_stop()
    assert asyncio.run(stale.run(max_bars=5))["bars_processed"] == 0
    fresh = make_engine(tmp_path)
    status = asyncio.run(fresh.start(max_bars=5))
    assert status["bars_processed"] > 0
    assert status["stop_requested"] is False


def test_external_topup_from_another_connection_is_seen_by_the_running_engine(tmp_path):
    engine = make_engine(tmp_path, bars=300)

    async def scenario():
        thread = threading.Thread(
            target=lambda: asyncio.run(engine.run(max_bars=300, interval_s=0.01)),
            daemon=True,
        )
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and engine.iterations < 20:
                time.sleep(0.02)
            external = BotLedger(engine.config.db_path, starting_balance=0)
            external.add_balance(Decimal("1000"), note="external topup")
            external.close()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and engine.status()["deposited"] < 11000:
                time.sleep(0.02)
            assert engine.status()["deposited"] >= 11000
        finally:
            engine.request_stop()
            thread.join(timeout=10)

    asyncio.run(scenario())
    assert engine.iterations >= 20
