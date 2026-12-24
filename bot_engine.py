"""Automated real-market-data bot: exchange ingestion -> strategy/risk/execution -> paper ledger."""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
import asyncio
import math
from pathlib import Path
import time
from typing import Any, Mapping

import indicators
from automation import AutomationPolicy, AutomationRunner, MarketObservation
from bot_ledger import BotLedger
from execution_sim import L2Book
from features import book_imbalance
from instruments import InstrumentSpec
from leverage import LiquidationMonitor, MaintenanceTier
from oms import OrderManagementSystem
from risk import PortfolioRiskGate, RiskConfig
from runtime_pipeline import Candle, execute_candles
from real_feed import RealExchangeFeed, RealPoll
from storage import RuntimeStore
from strategies import build_context  # noqa: F401  (kept for direct strategy integration)


@dataclass(frozen=True)
class BotEngineConfig:
    symbols: tuple[str, ...] = ("BTC/USDT",)
    starting_balance: Decimal = Decimal("10000")
    bars: int = 200
    timeframe: str = "5m"
    exchange_id: str = "kraken"
    market: str = "spot"
    spread_bps: float = 2.0
    db_path: Path = Path("data/bot_ledger.sqlite")
    runtime_db_path: Path = Path("data/bot_runtime.sqlite")
    funding_interval_seconds: float = 28_800.0
    max_leverage: float = 2.0
    tick_size: float = 0.01
    lot_size: float = 0.001
    min_notional: float = 5.0
    taker_fee: float = 0.0005
    maker_fee: float = 0.0002
    stop_loss_pct: float = 0.02


class BotEngine:
    def __init__(
        self,
        config: BotEngineConfig | None = None,
        *,
        feed: RealExchangeFeed | None = None,
        ledger: BotLedger | None = None,
        risk_gate: PortfolioRiskGate | None = None,
        oms=None,
        store: RuntimeStore | None = None,
        liquidation_monitor: LiquidationMonitor | None = None,
        automation_runner: AutomationRunner | None = None,
    ) -> None:
        self.config = config or BotEngineConfig()
        self.feed = feed or RealExchangeFeed(
            self.config.symbols,
            exchange_id=self.config.exchange_id,
            market=self.config.market,
            timeframe=self.config.timeframe,
            history_limit=max(50, self.config.bars),
        )
        self.candles: dict[str, list[Candle]] = {symbol: [] for symbol in self.config.symbols}
        self.ledger = ledger or BotLedger(self.config.db_path, starting_balance=self.config.starting_balance)
        self._risk_leverage = min(self.config.max_leverage, 0.5)
        self._initialized = False
        self.bars_processed = 0
        self._last_poll_ts: dict[str, float] = {symbol: 0.0 for symbol in self.config.symbols}
        self.risk_gate = risk_gate or PortfolioRiskGate(
            RiskConfig(
                max_spread_bps=25.0,
                risk_per_trade_pct=0.5,
                max_leverage=self._risk_leverage,
                max_gross_exposure_usd=50_000.0,
                max_net_exposure_usd=25_000.0,
                max_concurrent_positions=3,
                max_daily_loss_usd=500.0,
                max_drawdown_pct=10.0,
                max_consecutive_losses=5,
                min_hold_bars=3,
                post_stop_cooldown_bars=3,
                reversal_confidence=0.70,
                confidence_floor=0.55,
            ),
            initial_equity_usd=float(self.config.starting_balance),
        )
        self.oms = oms or OrderManagementSystem()
        self.store = store or RuntimeStore(self.config.runtime_db_path)
        self.liquidation_monitor = liquidation_monitor or LiquidationMonitor(
            (MaintenanceTier(0, 0.005), MaintenanceTier(1_000, 0.004)),
            safety_buffer_pct=5.0,
        )
        self.automation_runner = automation_runner
        self.automation_runners = {
            symbol: automation_runner or AutomationRunner(
                AutomationPolicy(), self._spec(symbol), self.risk_gate
            )
            for symbol in self.config.symbols
        }
        self.iterations = 0
        self._marks: dict[str, float] = {}
        self._previous_prices: dict[str, float] = {}
        self.last_status: dict[str, Any] = {}
        self.last_reports: dict[str, Any] = {}

    def _spec(self, symbol: str) -> InstrumentSpec:
        return InstrumentSpec(
            symbol=symbol,
            tick_size=self.config.tick_size,
            lot_size=self.config.lot_size,
            min_notional=self.config.min_notional,
            taker_fee=self.config.taker_fee,
            maker_fee=self.config.maker_fee,
            maintenance_margin_rate=0.005,
            max_leverage=self.config.max_leverage,
        )

    def _control(self, key: str) -> str:
        return self.ledger.get_control(key)

    def add_balance(self, amount: Decimal | float | int, *, note: str = "topup") -> float:
        return self.ledger.add_balance(amount, note=note)

    def request_stop(self) -> None:
        self.ledger.set_control("stop_requested", "1")

    def set_paused(self, paused: bool) -> None:
        self.ledger.set_control("paused", "1" if paused else "0")

    def _sync_risk_position(self, symbol: str, side: str, quantity: float, price: float) -> None:
        self.risk_gate.close_position(symbol, bar_index=self.iterations, stop_out=False)
        self.risk_gate.register_position(
            symbol, side, self.iterations, quantity * price
        )

    def _manage_open_positions(self, marks: Mapping[str, float]) -> None:
        for symbol, mark in marks.items():
            status = self.ledger.status({symbol: mark})
            for position in status["open_positions"]:
                if position["symbol"] != symbol:
                    continue
                entry = float(position["entry_price"])
                adverse = (
                    (entry - mark) / entry if position["side"] == "LONG"
                    else (mark - entry) / entry
                )
                if adverse < self.config.stop_loss_pct:
                    continue
                close_side = "SELL" if position["side"] == "LONG" else "BUY"
                fee = position["qty"] * mark * self._spec(symbol).taker_fee
                self.ledger.record_fill(
                    symbol,
                    close_side,
                    position["qty"],
                    mark,
                    fee,
                    reason="stop_loss",
                )
                self.risk_gate.close_position(symbol, bar_index=self.iterations, stop_out=True)
                self.ledger._event(
                    "stop_loss",
                    f"{symbol} stopped at {mark:.2f} (adverse {adverse:.2%})",
                    symbol=symbol,
                    data={"adverse_pct": adverse, "entry": entry, "mark": mark},
                )

    def _apply_report(self, report: Any, symbol: str) -> None:
        self.last_reports[symbol] = report
        if report.filled_quantity > 0 and report.intent is not None:
            action = report.intent.get("action")
            if action in {"BUY", "SELL"}:
                self.ledger.record_fill(
                    symbol,
                    action,
                    report.filled_quantity,
                    report.average_price,
                    report.fee,
                    order_id=report.order_id or "",
                    reason=report.reason,
                )
                self._sync_risk_position(symbol, action, report.filled_quantity, report.average_price)
        if report.status in {"blocked", "rejected", "liquidation_risk"}:
            self.ledger._event(
                "bot_event",
                f"{symbol} {report.status}: {report.reason}",
                symbol=symbol,
                data={"status": report.status, "reason": report.reason},
            )

    def _apply_automation(self, symbol: str, index: int, bar: Candle, poll: RealPoll) -> None:
        if index < 20:
            return
        book = poll.books[symbol]
        closes = [c.close for c in self.candles[symbol][: index + 1]]
        previous = self._previous_prices.get(symbol, bar.close)
        price = poll.last_prices.get(symbol, bar.close)
        observation = MarketObservation(
            symbol=symbol,
            candle_ts=bar.candle_ts,
            bar_index=index,
            price=price,
            previous_price=previous,
            atr=bar.atr,
            ema_fast=bar.htf_ema_fast or bar.close,
            ema_slow=bar.htf_ema_slow or bar.close,
            rsi=indicators.rsi(closes, 14),
            funding_z=bar.funding_z,
            oi_change=bar.oi_change,
            spread_bps=(book.asks[0].price - book.bids[0].price) / ((book.bids[0].price + book.asks[0].price) / 2) * 10_000,
            book_imbalance=book_imbalance(
                [(level.price, level.size) for level in book.bids],
                [(level.price, level.size) for level in book.asks],
            ),
            equity_usd=self.ledger.status({symbol: price})["equity"],
            liquidation_status=self.liquidation_monitor.mark(symbol, price)
            if symbol in self.liquidation_monitor.symbols else None,
        )
        cycle = (self.automation_runner or self.automation_runners[symbol]).run(observation, book)
        for action in cycle.actions:
            if action.status in {"filled", "partial"} and action.risk_allowed:
                self.ledger.record_fill(
                    symbol,
                    action.side,
                    action.quantity,
                    action.average_price,
                    action.fee,
                    order_id=action.order_id,
                    reason=action.event_name,
                )
                self._sync_risk_position(symbol, action.side, action.quantity, action.average_price)
        if cycle.events:
            self.ledger._event(
                "automation",
                cycle.analysis.summary,
                symbol=symbol,
                data={"events": [event.name for event in cycle.events]},
            )
        self._previous_prices[symbol] = price

    def _liquidation_and_funding(self, poll: RealPoll) -> None:
        now = time.time()
        for symbol, mark in poll.last_prices.items():
            if symbol in self.liquidation_monitor.symbols:
                status = self.liquidation_monitor.mark(symbol, mark)
                if status.status != "safe":
                    self.ledger._event(
                        "liquidation_risk",
                        f"{symbol} {status.status} at distance {status.distance_pct:.2f}%",
                        symbol=symbol,
                        data={"status": status.status, "distance_pct": status.distance_pct},
                    )
                    if status.status == "liquidated":
                        positions = self.ledger.status({symbol: mark})["open_positions"]
                        for position in positions:
                            if position["symbol"] == symbol:
                                close_side = "SELL" if position["side"] == "LONG" else "BUY"
                                self.ledger.record_fill(
                                    symbol,
                                    close_side,
                                    position["qty"],
                                    mark,
                                    0.0,
                                    reason="liquidation",
                                )
                        self.liquidation_monitor.close(symbol)
            rate = poll.funding_rates.get(symbol)
            if rate is None:
                rate = 0.0001 * math.tanh(0.0)
            previous = self._last_poll_ts.get(symbol, now - 1.0)
            dt_seconds = max(0.0, now - previous)
            self._last_poll_ts[symbol] = now
            self.ledger.accrue_funding(
                symbol,
                mid=mark,
                rate=float(rate),
                dt_seconds=dt_seconds,
                interval_seconds=self.config.funding_interval_seconds,
            )

    async def iterate(self) -> dict[str, Any]:
        self.ledger.sync_from_db()
        self.risk_gate.equity_usd = max(0.0, self.ledger.status(self._marks)["equity"])
        if self._control("stop_requested") == "1":
            self.last_status = self.status()
            return self.last_status
        if self._control("paused") == "1":
            self.last_status = self.status()
            return self.last_status

        poll = await self.feed.poll()
        marks: dict[str, float] = {}
        for symbol, price in poll.last_prices.items():
            self._marks[symbol] = price
            marks[symbol] = price

        for symbol, fresh in poll.new_candles.items():
            if not fresh:
                continue
            candles = self.candles.get(symbol, []) + fresh
            book = poll.books.get(symbol)
            if book is not None:
                candles[-1] = replace(
                    candles[-1],
                    bids=book.bids,
                    asks=book.asks,
                )
            self.candles[symbol] = candles
            try:
                report = execute_candles(
                    candles,
                    risk_gate=self.risk_gate,
                    oms=self.oms,
                    store=self.store,
                    spec=self._spec(symbol),
                    liquidation_monitor=self.liquidation_monitor,
                )
            except Exception as error:
                self.ledger._event(
                    "pipeline_error",
                    f"{symbol}: {error}",
                    symbol=symbol,
                    data={"error": str(error)},
                )
                report = None
            if report is not None:
                self._apply_report(report, symbol)
            marks[symbol] = fresh[-1].close
            self._previous_prices[symbol] = fresh[-1].close
            self.bars_processed += len(fresh)

        self._liquidation_and_funding(poll)
        for symbol in poll.last_prices:
            bars = self.candles.get(symbol, [])
            if not bars:
                continue
            self._apply_automation(symbol, len(bars) - 1, bars[-1], poll)
        self._manage_open_positions(marks)
        self.ledger.snapshot(marks)
        self.iterations += 1
        self.ledger.set_control("bars_processed", str(self.bars_processed))
        self.last_status = self.ledger.status(marks)
        return self.last_status

    async def run(self, *, max_bars: int | None = None, interval_s: float = 0.0) -> dict[str, Any]:
        if not self._initialized:
            self.candles = await self.feed.warmup()
            self._initialized = True
        started = time.monotonic()
        try:
            while True:
                if self._control("stop_requested") == "1":
                    break
                if max_bars is not None and self.iterations >= max_bars:
                    break
                status = await self.iterate()
                if self._control("paused") == "1":
                    break
                if interval_s > 0:
                    await asyncio.sleep(interval_s)
                if max_bars is not None and self.iterations >= max_bars:
                    break
                if time.monotonic() - started > 3600:
                    break
        finally:
            close = getattr(self.feed, "close", None)
            if close is not None:
                try:
                    await close()
                except Exception:
                    pass
        self.last_status = self.status()
        return self.last_status

    def status(self) -> dict[str, Any]:
        self.ledger.sync_from_db()
        status = self.ledger.status(self._marks)
        status.update({
            "bars_processed": self.bars_processed,
            "iterations": self.iterations,
            "symbols": list(self.candles),
            "running": self._control("stop_requested") != "1",
            "last_reports": {
                symbol: {
                    "status": getattr(report, "status", None),
                    "reason": getattr(report, "reason", None),
                    "order_id": getattr(report, "order_id", None),
                }
                for symbol, report in self.last_reports.items()
            },
        })
        return status
