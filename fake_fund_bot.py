#!/usr/bin/env python3
"""Fake-fund automated trading bot — fully simulated, no live orders.

Design (per the MoE skill rules):
- Market data is mainnet public read-only depth (Binance fstream/stream, Bybit
  linear/spot) plus best-effort funding from the Binance premium index. No keys.
- Market math (EMA, ATR proxy, spread bps, sizing, stop-loss) is local Python only.
- Decisions route through FreeMoERouter (NIM -> OpenRouter -> OpenCode -> local
  deterministic fallback), woken only on material state changes.
- A custom fake fund coin (default FUND, pegged at --fund-value USD per coin)
  holds all balances and PnL. Trades are simulated on a fake ledger: fills cross
  the spread (BUY at ask, SELL at bid), per-side slippage and taker fees apply,
  futures funding accrues per cycle, positions flip/close, stop-loss exits fire.
- Ledger: SQLite (fills, positions, funding, trades, equity_curve, meta) with a
  final report (realized/unrealized PnL, fees, funding, win rate, drawdown).
- Hermes plugin tool `bot_fund_report` exposes the final ledger calculation.

Dependencies: httpx, websockets (same as ws_runner.py).
Run:  python3 fake_fund_bot.py --symbols BTC/USDT --market futures --duration 60
Report: python3 fake_fund_bot.py --report-only --db data/fake_fund_ledger.sqlite
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bot_moe_testnet import FreeMoERouter, StatPacket  # noqa: E402
from ws_runner import (  # noqa: E402
    MAX_SPREAD_BPS,
    DepthBook,
    SymbolState,
    binance_depth,
    bybit_depth,
    default_endpoints,
    fetch_funding,
    material_change,
    update_state,
)

FEE_BPS = {"spot": 6.0, "futures": 5.0}


class FakeFundLedger:
    """SQLite ledger for a custom fake fund coin.

    All money is in fund coins: USD amounts are divided by fund_value (the peg).
    Fills cross the spread (BUY at ask, SELL at bid), apply per-side slippage
    and taker fees, funding accrues on futures positions, positions flip/close,
    stop-loss exits fire, and closed round trips are recorded as trades.
    """

    def __init__(
        self,
        db_path: Path,
        fund_name: str = "FUND",
        fund_value: float = 1.0,
        starting_fund: float = 10_000.0,
        slippage_bps: float = 2.0,
    ) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.fund_name = fund_name
        self.fund_value = float(fund_value)
        self.slippage_bps = float(slippage_bps)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_schema(starting_fund)

    def _create_schema(self, starting_fund: float) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS fills (
                id TEXT PRIMARY KEY, ts REAL NOT NULL, symbol TEXT NOT NULL,
                side TEXT NOT NULL, qty_base REAL NOT NULL, ref_price REAL NOT NULL,
                fill_price REAL NOT NULL, fee_fund REAL NOT NULL, slippage_fund REAL NOT NULL,
                provider TEXT NOT NULL, market TEXT NOT NULL, reason TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS positions (
                symbol TEXT PRIMARY KEY, side TEXT NOT NULL, qty_base REAL NOT NULL,
                entry_price REAL NOT NULL, entry_fee_fund REAL NOT NULL,
                stop_bps REAL NOT NULL, opened_ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS funding (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, symbol TEXT NOT NULL,
                amount_fund REAL NOT NULL, rate REAL NOT NULL, notional_usd REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, symbol TEXT NOT NULL,
                side TEXT NOT NULL, qty_base REAL NOT NULL, entry_price REAL NOT NULL,
                exit_price REAL NOT NULL, fee_fund REAL NOT NULL, slippage_fund REAL NOT NULL,
                pnl_fund REAL NOT NULL, reason TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS equity_curve (
                ts REAL PRIMARY KEY, equity_fund REAL NOT NULL,
                realized_cum REAL NOT NULL, fees_cum REAL NOT NULL, funding_cum REAL NOT NULL
            );
            """
        )
        for key, value in (
            ("fund_name", self.fund_name),
            ("fund_value", str(self.fund_value)),
            ("starting_fund", str(starting_fund)),
            ("slippage_bps", str(self.slippage_bps)),
        ):
            self.conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)", (key, value))
        self.conn.commit()

    def _usd_to_fund(self, usd: float) -> float:
        return usd / self.fund_value

    def _starting_fund(self) -> float:
        row = self.conn.execute("SELECT value FROM meta WHERE key='starting_fund'").fetchone()
        return float(row[0]) if row else 0.0

    def get_position(self, symbol: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM positions WHERE symbol=?", (symbol,)).fetchone()
        return dict(row) if row else None

    def has_position(self, symbol: str) -> bool:
        return self.get_position(symbol) is not None

    def equity(self, marks: dict[str, float]) -> float:
        cash = self._starting_fund()
        cash -= self.conn.execute("SELECT COALESCE(SUM(fee_fund), 0) FROM fills").fetchone()[0]
        cash -= self.conn.execute("SELECT COALESCE(SUM(slippage_fund), 0) FROM fills").fetchone()[0]
        cash -= self.conn.execute("SELECT COALESCE(SUM(amount_fund), 0) FROM funding").fetchone()[0]
        for pos in self.conn.execute("SELECT * FROM positions").fetchall():
            mid = marks.get(pos["symbol"])
            if mid is None:
                continue
            sign = 1.0 if pos["side"] == "LONG" else -1.0
            cash += sign * pos["qty_base"] * (mid - pos["entry_price"])
        return cash

    def _fill_price(self, stats: StatPacket, side: str, notional_usd: float = 0.0) -> float:
        # Depth-aware slippage: thicker book -> tighter fill, thin book -> more slippage.
        base_slip = self.slippage_bps / 10_000.0
        slip = base_slip
        depth = stats.depth_usd_2pct if stats and stats.depth_usd_2pct > 0 else 0.0
        if depth > 0 and notional_usd > 0:
            # impact scales with order size relative to available depth; cap at 5x base.
            impact = min(notional_usd / depth, 5.0)
            slip = base_slip * (1.0 + impact)
        return stats.ask * (1.0 + slip) if side == "BUY" else stats.bid * (1.0 - slip)

    def _close(self, symbol: str, pos: dict[str, Any], stats: StatPacket, market: str,
               provider: str, reason: str) -> float:
        side = "SELL" if pos["side"] == "LONG" else "BUY"
        fill = self._fill_price(stats, side, notional_usd=pos["qty_base"] * stats.mid)
        qty = pos["qty_base"]
        fee_usd = qty * fill * (FEE_BPS.get(market, 6.0) / 10_000.0)
        slip_usd = qty * abs(fill - stats.mid)
        fee_fund = self._usd_to_fund(fee_usd)
        slip_fund = self._usd_to_fund(slip_usd)
        sign = 1.0 if pos["side"] == "LONG" else -1.0
        pnl = sign * qty * (fill - pos["entry_price"]) - pos["entry_fee_fund"] - fee_fund
        fill_id = f"{int(time.time() * 1000):013d}{symbol}{side}close"[:32]
        self.conn.execute(
            "INSERT INTO fills VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (fill_id, time.time(), symbol, side, qty, stats.mid, fill, fee_fund, slip_fund, provider, market, reason),
        )
        self.conn.execute(
            "INSERT INTO trades VALUES (NULL,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), symbol, pos["side"], qty, pos["entry_price"], fill, fee_fund, slip_fund, pnl, reason),
        )
        self.conn.execute("DELETE FROM positions WHERE symbol=?", (symbol,))
        self.conn.commit()
        return pnl

    def execute(
        self,
        symbol: str,
        side: str,
        stats: StatPacket,
        market: str,
        provider: str,
        reason: str,
        stop_bps: float = 50.0,
    ) -> dict[str, Any]:
        pos = self.get_position(symbol)
        desired = "LONG" if side == "BUY" else "SHORT"
        if pos is not None and pos["side"] == desired:
            return {"status": "hold", "reason": "already_in_position"}
        if pos is not None:
            self._close(symbol, pos, stats, market, provider, "flip")
        stop_dist = stats.mid * (stop_bps / 10_000.0)
        size_usd = stats.suggested_size_usd(stop_dist)
        if size_usd <= 0:
            return {"status": "hold", "reason": "zero_size"}
        # Regime-aware sizing: trim exposure in volatile or ranging regimes,
        # full size only in confident trending regimes.
        indicators = stats.indicators
        if indicators:
            if indicators.regime == "volatile":
                size_usd *= 0.25  # sit out most of chop
            elif indicators.regime == "ranging":
                size_usd *= 0.5   # mean-reversion is lower conviction
        if size_usd <= 0:
            return {"status": "hold", "reason": "zero_size"}
        fill = self._fill_price(stats, side, notional_usd=size_usd)
        qty = size_usd / fill
        if qty <= 0:
            return {"status": "hold", "reason": "zero_qty"}
        fee_usd = qty * fill * (FEE_BPS.get(market, 6.0) / 10_000.0)
        slip_usd = qty * abs(fill - stats.mid)
        fee_fund = self._usd_to_fund(fee_usd)
        slip_fund = self._usd_to_fund(slip_usd)
        fill_id = f"{int(time.time() * 1000):013d}{symbol}{side}"[:32]
        self.conn.execute(
            "INSERT INTO fills VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (fill_id, time.time(), symbol, side, qty, stats.mid, fill, fee_fund, slip_fund, provider, market, reason),
        )
        self.conn.execute(
            "INSERT INTO positions VALUES (?,?,?,?,?,?,?)",
            (symbol, desired, qty, fill, fee_fund, stop_bps, time.time()),
        )
        self.conn.commit()
        return {
            "status": "opened",
            "symbol": symbol,
            "side": desired,
            "qty_base": qty,
            "fill_price": fill,
            "fee_fund": fee_fund,
            "slippage_fund": slip_fund,
        }

    def accrue_funding(self, symbol: str, mid: float, rate: float, dt_s: float, interval_s: float) -> float:
        pos = self.get_position(symbol)
        if pos is None or rate == 0.0 or dt_s <= 0:
            return 0.0
        sign = 1.0 if pos["side"] == "LONG" else -1.0
        notional_usd = pos["qty_base"] * mid
        amount = -sign * notional_usd * rate * (dt_s / interval_s)
        amount_fund = self._usd_to_fund(amount)
        self.conn.execute(
            "INSERT INTO funding VALUES (NULL,?,?,?,?,?)",
            (time.time(), symbol, amount_fund, rate, notional_usd),
        )
        self.conn.commit()
        return amount_fund

    def snapshot_equity(self, marks: dict[str, float]) -> float:
        realized = self.conn.execute("SELECT COALESCE(SUM(pnl_fund), 0) FROM trades").fetchone()[0]
        fees = self.conn.execute("SELECT COALESCE(SUM(fee_fund), 0) FROM fills").fetchone()[0]
        funding = self.conn.execute("SELECT COALESCE(SUM(amount_fund), 0) FROM funding").fetchone()[0]
        equity = self.equity(marks)
        self.conn.execute(
            "INSERT OR REPLACE INTO equity_curve VALUES (?,?,?,?,?)",
            (time.time(), equity, realized, fees, funding),
        )
        self.conn.commit()
        return equity

    def report(self, marks: dict[str, float] | None = None) -> dict[str, Any]:
        trades = self.conn.execute(
            "SELECT COUNT(*) c, SUM(CASE WHEN pnl_fund > 0 THEN 1 ELSE 0 END) wins, COALESCE(SUM(pnl_fund), 0) pnl FROM trades"
        ).fetchone()
        fills = self.conn.execute(
            "SELECT COUNT(*) c, COALESCE(SUM(fee_fund), 0) fees, COALESCE(SUM(slippage_fund), 0) slip FROM fills"
        ).fetchone()
        funding = self.conn.execute("SELECT COALESCE(SUM(amount_fund), 0) FROM funding").fetchone()[0]
        curve = self.conn.execute("SELECT equity_fund FROM equity_curve ORDER BY ts").fetchall()
        peak = float("-inf")
        mdd = 0.0
        for (eq,) in curve:
            peak = max(peak, eq)
            if peak > 0:
                mdd = max(mdd, (peak - eq) / peak)
        by_symbol = [
            dict(r)
            for r in self.conn.execute(
                "SELECT symbol, COUNT(*) c, COALESCE(SUM(pnl_fund), 0) pnl FROM trades GROUP BY symbol"
            )
        ]
        return {
            "fund": self.fund_name,
            "fund_value_usd": self.fund_value,
            "starting_fund": self._starting_fund(),
            "fills": fills["c"],
            "fees_fund": round(fills["fees"], 6),
            "slippage_fund": round(fills["slip"], 6),
            "funding_fund": round(funding, 6),
            "trades_closed": trades["c"],
            "winning_trades": trades["wins"] or 0,
            "win_rate": round((trades["wins"] or 0) / trades["c"], 4) if trades["c"] else 0.0,
            "realized_pnl_fund": round(trades["pnl"], 6),
            "open_positions": self.conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0],
            "current_equity_fund": round(self.equity(marks or {}), 6),
            "max_drawdown": round(mdd, 6),
            "equity_curve_points": len(curve),
            "by_symbol": by_symbol,
        }


def _marks(books: dict[str, DepthBook], symbols: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for symbol in symbols:
        bid, ask = books[symbol].best_bid(), books[symbol].best_ask()
        if bid is not None and ask is not None:
            out[symbol] = (bid + ask) / 2.0
    return out


def _parse_symbols(raw: str) -> list[str]:
    return [s.strip().upper() for s in raw.split(",") if s.strip()]


async def run(args: argparse.Namespace) -> None:
    symbols = _parse_symbols(args.symbols)
    exchanges = [e.strip().lower() for e in args.exchanges.split(",") if e.strip()]
    router = FreeMoERouter(default_endpoints())
    ledger = FakeFundLedger(Path(args.db), args.fund_name, args.fund_value, args.starting_fund, args.slippage_bps)
    books = {symbol: DepthBook(symbol) for symbol in symbols}
    states = {symbol: SymbolState(symbol) for symbol in symbols}
    last_ts = {symbol: time.monotonic() for symbol in symbols}
    queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
    start = time.monotonic()
    last_heartbeat = 0.0

    tasks: list[asyncio.Task] = []
    for ex in exchanges:
        for symbol in symbols:
            if ex == "binance":
                tasks.append(asyncio.create_task(binance_depth(symbol, books[symbol], queue, args.market)))
            elif ex == "bybit":
                tasks.append(asyncio.create_task(bybit_depth(symbol, books[symbol], queue, args.market)))

    print(
        f"fake-fund bot: symbols={symbols} market={args.market} exchanges={exchanges} "
        f"fund={args.fund_name} peg={args.fund_value} starting={args.starting_fund} "
        f"slippage={args.slippage_bps}bps db={args.db} duration={args.duration or 'inf'}s"
    )

    async with httpx.AsyncClient() as rest:
        try:
            while True:
                if args.duration and time.monotonic() - start >= args.duration:
                    break
                try:
                    _, symbol = await asyncio.wait_for(queue.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    if time.monotonic() - last_heartbeat >= 30:
                        last_heartbeat = time.monotonic()
                        print(f"[{time.strftime('%H:%M:%S')}] heartbeat equity={ledger.equity(_marks(books, symbols)):.6f} {args.fund_name}")
                    continue
                book = books[symbol]
                stats = book.stat_packet()
                if stats is None:
                    continue
                rate = await fetch_funding(rest, symbol, args.market)
                stats.funding_rate = rate
                marks = _marks(books, symbols)
                stats.equity_usd = ledger.equity(marks) * args.fund_value

                dt = time.monotonic() - last_ts[symbol]
                last_ts[symbol] = time.monotonic()
                if ledger.has_position(symbol) and rate != 0.0:
                    paid = ledger.accrue_funding(symbol, stats.mid, rate, dt, args.funding_interval)
                    if abs(paid) > 1e-12:
                        print(f"[{time.strftime('%H:%M:%S')}] {symbol} funding {paid:+.6f} {args.fund_name} rate={rate:.6f}")

                pos = ledger.get_position(symbol)
                if pos is not None and stats.spread_bps <= MAX_SPREAD_BPS:
                    adverse = (
                        (pos["entry_price"] - stats.mid) / stats.mid * 10_000.0
                        if pos["side"] == "LONG"
                        else (stats.mid - pos["entry_price"]) / stats.mid * 10_000.0
                    )
                    if adverse >= pos["stop_bps"]:
                        pnl = ledger._close(symbol, pos, stats, args.market, "bot", "stop")
                        print(f"[{time.strftime('%H:%M:%S')}] {symbol} STOP exit pnl={pnl:+.6f} {args.fund_name}")
                        continue

                if stats.spread_bps > MAX_SPREAD_BPS:
                    continue
                state = states[symbol]
                if not material_change(state, stats):
                    continue

                intent = await router.decide_intent(stats)
                action = intent.get("action", "HOLD")
                if action in ("BUY", "SELL"):
                    result = ledger.execute(
                        symbol,
                        action,
                        stats,
                        args.market,
                        intent.get("_provider", "local"),
                        intent.get("reason", ""),
                        float(intent.get("stop_bps", 50.0)),
                    )
                    if result["status"] in ("opened", "hold") and result["status"] != "hold":
                        print(
                            f"[{time.strftime('%H:%M:%S')}] {symbol} {action} -> opened "
                            f"qty={result['qty_base']:.6f} fill={result['fill_price']:.2f} "
                            f"fee={result['fee_fund']:.6f} provider={intent.get('_provider')} reason={intent.get('reason')}"
                        )
                    elif result["status"] == "hold" and result.get("reason") == "already_in_position":
                        print(f"[{time.strftime('%H:%M:%S')}] {symbol} {action} ignored: {result['reason']}")
                ledger.snapshot_equity(marks)
                update_state(state, stats, action if action in ("BUY", "SELL") else "HOLD")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    print("\n=== final ledger report ===")
    print(json.dumps(ledger.report(), indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fake-fund simulated crypto trading bot (mainnet data, no live orders)")
    p.add_argument("--symbols", default="BTC/USDT")
    p.add_argument("--market", default="futures", choices=["spot", "futures"])
    p.add_argument("--exchanges", default="binance")
    p.add_argument("--fund-name", default="FUND")
    p.add_argument("--fund-value", type=float, default=1.0, help="USD value per fund coin (peg)")
    p.add_argument("--starting-fund", type=float, default=10_000.0)
    p.add_argument("--slippage-bps", type=float, default=2.0)
    p.add_argument("--funding-interval", type=float, default=28_800.0, help="Funding accrual interval seconds (default 8h)")
    p.add_argument("--duration", type=float, default=60.0, help="Run seconds (0 = until Ctrl-C)")
    p.add_argument("--db", default="data/fake_fund_ledger.sqlite")
    p.add_argument("--report-only", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.report_only:
        ledger = FakeFundLedger(Path(args.db), args.fund_name, args.fund_value, args.starting_fund, args.slippage_bps)
        print(json.dumps(ledger.report(), indent=2))
        return
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nstopped by user")


if __name__ == "__main__":
    main()
