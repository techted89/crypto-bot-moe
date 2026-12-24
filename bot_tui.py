"""Curses dashboard for the real-data paper bot with component-level status."""
from __future__ import annotations

import curses
from decimal import Decimal, InvalidOperation
import asyncio
import threading
from typing import Any, Callable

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


def _component_lines(status: dict[str, Any]) -> list[str]:
    components = status.get("components") or {}
    if not components:
        return ["  (engine components unavailable — start the bot with `bot_cli.py start`)"]
    order = [
        "data_feed", "ingestion", "strategy_risk", "oms_execution",
        "ledger", "automation", "moe_agent", "controls",
    ]
    lines = [" Components:"]
    for name in order:
        component = components.get(name, {})
        state = component.get("status", "unknown")
        if name == "moe_agent":
            detail = (
                f"mode={component.get('mode')} last={component.get('last_action')} "
                f"conf={float(component.get('last_confidence') or 0):.2f}"
            )
        elif name == "automation":
            detail = (
                f"events={len(component.get('last_events') or [])} "
                f"actions={len(component.get('last_actions') or [])} "
                f"moe={component.get('last_moe_action')}"
            )
        elif name == "oms_execution":
            detail = f"fills={component.get('fills_total')} last_fill={bool(component.get('last_fill'))}"
        elif name == "strategy_risk":
            detail = (
                f"report={component.get('last_report_status')} "
                f"reason={component.get('last_report_reason')} "
                f"equity=${float(component.get('risk_equity_usd') or 0):,.2f}"
            )
        elif name == "data_feed":
            detail = (
                f"{component.get('exchange')}/{component.get('market')} "
                f"{component.get('timeframe')} symbols={len(component.get('symbols') or [])}"
            )
        elif name == "ingestion":
            detail = f"new={component.get('new_candles')}"
        elif name == "ledger":
            detail = (
                f"cash=${float(component.get('cash') or 0):,.2f} "
                f"equity=${float(component.get('equity') or 0):,.2f} "
                f"positions={component.get('positions')}"
            )
        else:
            detail = (
                f"{component.get('status')} paused={component.get('paused')} "
                f"stop={component.get('stop_requested')} bars={component.get('bars_processed')}"
            )
        lines.append(f"  {name:<15} {state:<12} {detail}")
    return lines


def _task_lines(status: dict[str, Any], limit: int = 8) -> list[str]:
    tasks = status.get("tasks") or []
    lines = [" Tasks:"]
    if not tasks:
        lines.append("  (no task data — start the bot or attach to an engine)")
    for task in tasks[:limit]:
        position = task.get("position") or task.get("open_position")
        pos_text = ""
        if position:
            pos_text = f" pos={position.get('side')} qty={float(position.get('qty', 0)):.6f}"
        elif task.get("open_position"):
            pos_text = " pos=open"
        lines.append(
            f"  {task.get('symbol', '?'):<12} bars={task.get('bars', 0):<4} "
            f"report={task.get('last_report_status') or 'waiting'} "
            f"reason={task.get('last_report_reason') or '-'} "
            f"moe={task.get('moe_action') or '-'} fills={task.get('fills_total', 0)} "
            f"trades={task.get('trades_closed', 0)} pnl=${float(task.get('realized_pnl', 0)):,.2f}"
            f"{pos_text}"
        )
    if len(tasks) > limit:
        lines.append(f"  ... {len(tasks) - limit} more task(s)")
    return lines


def _draw(stdscr, status: dict[str, Any], engine: Any | None, message: str = "", *, view: str = "overview") -> None:
    stdscr.erase()
    height, width = stdscr.getmaxyx()
    if engine is not None:
        max_bars = getattr(engine, "max_bars", None)
        paused = bool(status.get("paused"))
        state = "PAUSED" if paused else ("FINISHED" if max_bars is not None and engine.iterations >= max_bars else "RUNNING")
    else:
        state = "STOPPED" if status.get("stop_requested") else ("PAUSED" if status.get("paused") else "READY — press x to start")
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
        *(_task_lines(status) if view == "tasks" else _component_lines(status)),
        f" view: {view} | {message}",
        " Controls: q quit | x start/stop | v view | + topup | s stop | p pause/resume",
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


def run_tui(
    engine: Any | None = None,
    db_path: str | None = None,
    *,
    engine_factory: Callable[[], Any] | None = None,
) -> None:
    """Run the dashboard; optionally start an engine with `x` when attached to a ledger."""
    if engine is None and db_path is None and engine_factory is None:
        raise ValueError("engine, db_path, or engine_factory is required")

    def _main(stdscr) -> None:
        nonlocal engine
        curses.curs_set(0)
        stdscr.timeout(500)
        ledger = None if engine is not None else BotLedger(db_path, starting_balance=0)
        engine_thread: threading.Thread | None = None
        view = "overview"
        message = "q quit | x start/stop | v view | + topup | s stop | p pause/resume"
        try:
            while True:
                try:
                    if engine is not None:
                        status = engine.status()
                    else:
                        status = ledger.status({})
                except Exception as error:
                    status = {"error": str(error)}
                _draw(stdscr, status, engine, message, view=view)
                key = stdscr.getch()
                if key in (ord("q"), 27):
                    break
                elif key == ord("x"):
                    if engine is None and engine_factory is not None:
                        engine = engine_factory()
                        engine.reset_runtime_controls()

                        def _target() -> None:
                            asyncio.run(engine.run(max_bars=None, interval_s=0.2))

                        engine_thread = threading.Thread(target=_target, daemon=True)
                        engine_thread.start()
                        message = "Engine started; press x to request a stop."
                    elif engine is not None:
                        engine.request_stop()
                        message = "Stop requested; the engine will exit after the current iteration."
                    else:
                        message = "No engine factory configured; cannot start."
                elif key in (ord("+"), ord("t")):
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
                elif key == ord("v"):
                    view = "tasks" if view == "overview" else "overview"
                    message = f"View: {view}"
                elif key == ord("c"):
                    feed = (status.get("components") or {}).get("data_feed") or {}
                    task_count = len(status.get("tasks") or [])
                    message = (
                        f"Config: {len(feed.get('symbols') or [])} symbols | "
                        f"{feed.get('exchange')}/{feed.get('market')} "
                        f"{feed.get('timeframe')} | tasks={task_count}"
                    )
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
