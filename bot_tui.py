"""Curses dashboard for the simulated bot (in-process engine or ledger file)."""
from __future__ import annotations

import curses
from decimal import Decimal, InvalidOperation
import time
from typing import Any

from bot_ledger import BotLedger


def _money(value: float) -> str:
    return f"${value:,.2f}"


def _safe_add(stdscr, y: int, x: int, text: str, width: int) -> None:
    if y < 0 or y >= _height(stdscr):
        return
    try:
        stdscr.addnstr(y, x, text, max(0, width - x))
    except curses.error:
        pass


def _height(stdscr) -> int:
    return max(0, stdscr.getmaxyx()[0])


def _draw(stdscr, status: dict[str, Any], engine: Any | None, message: str = "") -> None:
    stdscr.erase()
    height, width = stdscr.getmaxyx()
    if engine is not None:
        running = bool(status.get("running")) and engine.iterations < engine.config.bars
        paused = bool(status.get("paused"))
        state = "PAUSED" if paused else ("FINISHED" if engine.iterations >= engine.config.bars else "RUNNING")
    else:
        state = "STOPPED" if status.get("stop_requested") else ("PAUSED" if status.get("paused") else "READY")
    positions = status.get("open_positions", [])
    position_lines = [
        f"  {pos['symbol']:<12} {pos['side']:<5} qty={pos['qty']:>10.6f} "
        f"entry={float(pos['entry_price']):>14.2f} unreal={float(pos['unrealized']):>14.2f}"
        for pos in positions[:6]
    ] or ["  (no open positions)"]
    recent = status.get("fills_recent", [])[:5]
    fill_lines = [
        f"  {row.get('ts', 0):.0f} {row.get('symbol', ''):<12} {row.get('side', ''):<4} "
        f"qty={float(row.get('qty', 0)):>10.6f} price={float(row.get('price', 0)):>14.2f} "
        f"fee={float(row.get('fee', 0)):>10.4f}"
        for row in recent
    ] or ["  (no fills yet)"]
    lines = [
        " SIMULATED CRYPTO BOT — PAPER ONLY",
        f" State: {state} | bars: {status.get('bars_processed', 0)} | fills: {status.get('fills_total', 0)}",
        f" Balance: {_money(float(status.get('cash', 0)))} | Equity: {_money(float(status.get('equity', 0)))} "
        f"| Deposits: {_money(float(status.get('deposited', 0)))}",
        f" Realized: {_money(float(status.get('realized_pnl', 0)))} | Unrealized: {_money(float(status.get('unrealized', 0)))} "
        f"| Fees: {_money(float(status.get('fees', 0)))} | Funding: {_money(float(status.get('funding_net', 0)))}",
        f" Closed trades: {status.get('trades_closed', 0)} | Wins: {status.get('winning_trades', 0)} "
        f"| Losses: {status.get('losing_trades', 0)} | Win rate: {float(status.get('win_rate', 0)):.1%} "
        f"| Max DD: {float(status.get('max_drawdown', 0)):.2%}",
        " Open positions:",
        *position_lines,
        " Recent fills:",
        *fill_lines,
        f" {message}",
        " Controls: q quit | + topup | s stop | p pause/resume",
    ]
    for index, line in enumerate(lines[: max(0, height - 1)]):
        _safe_add(stdscr, index, 0, line, width)
    stdscr.refresh()


def _prompt_amount(stdscr) -> float | None:
    stdscr.timeout(-1)
    curses.echo()
    try:
        stdscr.addstr(0, 0, "Top-up amount (USD): ")
        raw = stdscr.getstr().decode("utf-8", "ignore").strip()
    finally:
        curses.noecho()
        stdscr.timeout(500)
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def run_tui(engine: Any | None = None, db_path: str | None = None) -> None:
    """Run the dashboard; if engine is None, attach to an existing ledger DB."""
    if engine is None and db_path is None:
        raise ValueError("engine or db_path is required")

    def _main(stdscr) -> None:
        curses.curs_set(0)
        stdscr.timeout(500)
        ledger = None if engine is not None else BotLedger(db_path, starting_balance=0)
        message = "q quit | + topup | s stop | p pause/resume"
        try:
            while True:
                try:
                    if engine is not None:
                        status = engine.status()
                    else:
                        status = ledger.status({})
                except Exception as error:
                    status = {"error": str(error)}
                _draw(stdscr, status, engine, message)
                key = stdscr.getch()
                if key in (ord("q"), 27):
                    break
                if key in (ord("+"), ord("t")):
                    amount = _prompt_amount(stdscr)
                    if amount is None:
                        message = "Top-up cancelled or invalid."
                        continue
                    try:
                        if engine is not None:
                            engine.add_balance(amount, note="tui topup")
                        else:
                            ledger.add_balance(amount, note="tui topup")
                        message = f"Top-up ${amount:,.2f} accepted."
                    except Exception as error:
                        message = f"Top-up failed: {error}"
                elif key == ord("s"):
                    if engine is not None:
                        engine.request_stop()
                    else:
                        ledger.set_control("stop_requested", "1")
                    message = "Stop requested; the bot will exit after the current bar."
                elif key == ord("p"):
                    paused = ledger.get_control("paused") == "1" if engine is None else False
                    if engine is not None:
                        # Toggle through the engine's current control state via a temporary read.
                        paused = engine.ledger.get_control("paused") == "1"
                    new_paused = not paused
                    if engine is not None:
                        engine.set_paused(new_paused)
                    else:
                        ledger.set_control("paused", "1" if new_paused else "0")
                    message = f"Paused: {new_paused}"
        finally:
            if ledger is not None:
                ledger.close()

    curses.wrapper(_main)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Simulated bot TUI")
    parser.add_argument("--db", default="data/bot_ledger.sqlite")
    parser.add_argument("--engine", action="store_true", help="run an in-process engine (requires --bars/--max-bars)")
    args = parser.parse_args()
    if args.engine:
        from bot_engine import BotEngine, BotEngineConfig

        engine = BotEngine(BotEngineConfig())
        import threading

        thread = threading.Thread(target=engine.run, kwargs={"max_bars": 200, "interval_s": 0.05}, daemon=True)
        thread.start()
        run_tui(engine=engine)
        thread.join(timeout=2)
    else:
        run_tui(db_path=args.db)
