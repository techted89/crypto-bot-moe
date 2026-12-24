#!/usr/bin/env python3
"""CLI and optional TUI for the fully simulated paper bot."""
from __future__ import annotations

import argparse
import asyncio
import json
from decimal import Decimal, InvalidOperation
import sys
import threading
from pathlib import Path
from typing import Any

import yaml

from bot_engine import BotEngine, BotEngineConfig
from bot_ledger import BotLedger
from instruments import InstrumentSpec, MarketType
from real_feed import RealExchangeFeed


def _symbols(raw: str | None) -> tuple[str, ...]:
    return tuple(part.strip().upper() for part in (raw or "").split(",") if part.strip())


def _load_runtime_config(args: argparse.Namespace) -> dict[str, Any]:
    path = getattr(args, "config", None)
    if not path:
        return {}
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def _resolve_runtime_args(args: argparse.Namespace) -> dict[str, Any]:
    cfg = _load_runtime_config(args)
    bot_cfg = cfg.get("bot", {}) if isinstance(cfg, dict) else {}
    symbols = _symbols(args.symbols) or _symbols(",".join(bot_cfg.get("symbols") or ["BTC/USDT"]))
    timeframe = args.timeframe or bot_cfg.get("timeframe") or "5m"
    exchange = args.exchange or bot_cfg.get("exchange") or (bot_cfg.get("exchanges") or ["kraken"])[0]
    market = args.market or bot_cfg.get("market") or "spot"
    starting = args.starting_balance or bot_cfg.get("starting_balance") or "10000"
    strategies = (
        args.strategies
        or ([args.strategy] if getattr(args, "strategy", None) else None)
        or cfg.get("strategies")
        or bot_cfg.get("strategies")
        or ["moe-multi"]
    )
    if isinstance(strategies, str):
        strategies = [part.strip() for part in strategies.split(",") if part.strip()]
    strategy_map = cfg.get("strategy_map") or {}
    specs = {}
    for symbol, raw_spec in (cfg.get("instruments") or {}).items():
        if not isinstance(raw_spec, dict):
            continue
        specs[str(symbol).upper()] = InstrumentSpec(
            symbol=str(symbol).upper(),
            market_type=MarketType.LINEAR_PERP if market == "futures" else MarketType.SPOT,
            tick_size=float(raw_spec.get("tick_size", 0.01)),
            lot_size=float(raw_spec.get("lot_size", 0.001)),
            min_notional=float(raw_spec.get("min_notional", 5.0)),
            taker_fee=float(raw_spec.get("taker_fee", 0.0005)),
            maker_fee=float(raw_spec.get("maker_fee", 0.0002)),
            maintenance_margin_rate=float(raw_spec.get("maintenance_margin_rate", 0.005)),
            max_leverage=float(raw_spec.get("max_leverage", 2.0)),
        )
    return {
        "symbols": symbols,
        "timeframe": timeframe,
        "exchange": exchange,
        "market": market,
        "starting_balance": starting,
        "strategies": tuple(strategies),
        "strategy_map": {str(sym): tuple(ids) for sym, ids in strategy_map.items()},
        "specs": specs,
        "cfg": cfg,
    }


def _engine_from_args(args: argparse.Namespace) -> BotEngine:
    resolved = _resolve_runtime_args(args)
    config = BotEngineConfig(
        symbols=resolved["symbols"],
        starting_balance=Decimal(str(resolved["starting_balance"])),
        bars=args.bars,
        timeframe=resolved["timeframe"],
        db_path=Path(args.db),
        runtime_db_path=Path(getattr(args, "runtime_db", "data/bot_runtime.sqlite")),
        funding_interval_seconds=getattr(args, "funding_interval_seconds", 28_800.0),
        max_leverage=args.max_leverage,
        stop_loss_pct=args.stop_loss_pct,
        exchange_id=resolved["exchange"],
        market=resolved["market"],
        strategies=resolved["strategies"],
        strategy_map=resolved["strategy_map"],
        specs=resolved["specs"],
    )
    if getattr(args, "stub_feed", False):
        # Explicit offline smoke-test hook; never the default and never used by the TUI normal path.
        from tests.test_bot_engine import StubExchange, rows_for

        rows = {symbol: rows_for(symbol, 120) for symbol in config.symbols}
        books = {
            symbol: {"bids": [[price - 10.0, 1.0]], "asks": [[price + 10.0, 1.0]]}
            for symbol, price in ((symbol, 100_000.0) for symbol in config.symbols)
        }
        feed = RealExchangeFeed(
            config.symbols,
            exchange_factory=lambda: StubExchange(rows, books),
            timeframe=config.timeframe,
            market=config.market,
            history_limit=max(50, config.bars),
        )
        return BotEngine(config, feed=feed)
    return BotEngine(config)


def _print_status(status: dict[str, Any], *, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(status, default=str, indent=2, sort_keys=True))
        return
    print(f"bars_processed={status.get('bars_processed', 0)} "
          f"fills={status.get('fills_total', 0)} "
          f"trades_closed={status.get('trades_closed', 0)} "
          f"wins={status.get('winning_trades', 0)} losses={status.get('losing_trades', 0)} "
          f"win_rate={status.get('win_rate', 0):.2%} "
          f"cash={float(status.get('cash', 0)):,.2f} "
          f"equity={float(status.get('equity', 0)):,.2f} "
          f"realized={float(status.get('realized_pnl', 0)):,.2f} "
          f"open_positions={status.get('positions_count', 0)}")


async def _run_engine(engine: BotEngine, max_bars: int | None, interval_s: float) -> None:
    try:
        await engine.run(max_bars=max_bars, interval_s=interval_s)
    except Exception as error:
        print(f"engine stopped: {error}", file=sys.stderr)


def cmd_run(args: argparse.Namespace, engine: BotEngine | None = None) -> int:
    engine = engine or _engine_from_args(args)
    max_bars = args.max_bars if args.max_bars and args.max_bars > 0 else None
    if args.tui:
        thread = threading.Thread(
            target=lambda: asyncio.run(_run_engine(engine, max_bars, args.interval)),
            daemon=True,
        )
        thread.start()
        from bot_tui import run_tui

        run_tui(engine=engine)
        engine.request_stop()
        thread.join(timeout=2)
        _print_status(engine.status(), as_json=args.json)
        return 0
    status = asyncio.run(engine.run(max_bars=max_bars, interval_s=args.interval))
    _print_status(status, as_json=args.json)
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    args.tui = not args.no_tui
    engine = _engine_from_args(args)
    engine.reset_runtime_controls()
    return cmd_run(args, engine=engine)


def cmd_tui(args: argparse.Namespace) -> int:
    engine = _engine_from_args(args)
    from bot_tui import run_tui

    run_tui(db_path=args.db, engine_factory=lambda: engine)
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    cfg = _load_runtime_config(args)
    if not cfg:
        print("no config file loaded", file=sys.stderr)
        return 2
    bot = cfg.get("bot", {})
    payload = {
        "symbols": bot.get("symbols") or [],
        "market": bot.get("market"),
        "exchange": bot.get("exchange") or (bot.get("exchanges") or [None])[0],
        "strategies": cfg.get("strategies") or bot.get("strategies") or ["moe-multi"],
        "strategy_map": cfg.get("strategy_map") or {},
        "instruments": cfg.get("instruments") or {},
        "db_path": bot.get("db_path"),
        "starting_balance": bot.get("starting_balance"),
        "timeframe": bot.get("timeframe", "5m"),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    else:
        print(f"symbols: {', '.join(payload['symbols']) or '(none)'}")
        print(f"market: {payload['market']} | exchange: {payload['exchange']}")
        print(f"strategies: {', '.join(payload['strategies'])}")
        if payload["strategy_map"]:
            for symbol, ids in payload["strategy_map"].items():
                print(f"  {symbol}: {', '.join(ids)}")
        print(f"db: {payload['db_path']} | starting balance: {payload['starting_balance']}")
    return 0


def cmd_tasks(args: argparse.Namespace) -> int:
    ledger = BotLedger(args.db, starting_balance=0)
    try:
        status = ledger.status({})
        symbols = ledger.symbols()
        tasks = [ledger.symbol_summary(symbol) for symbol in symbols]
        payload = {**status, "tasks": tasks}
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        else:
            print(f"tasks: {len(tasks)} | equity: ${float(status['equity']):,.2f} | fills: {status['fills_total']}")
            for task in tasks:
                print(
                    f"  {task.get('symbol', ''):<12} fills={task['fills_total']:<3} "
                    f"trades={task['trades_closed']:<3} realized=${task['realized_pnl']:,.2f}"
                )
    finally:
        ledger.close()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    db = Path(args.db)
    if not db.exists():
        print(f"no ledger at {db}", file=sys.stderr)
        return 2
    ledger = BotLedger(db, starting_balance=0)
    try:
        _print_status(ledger.status({}), as_json=args.json)
    finally:
        ledger.close()
    return 0


def cmd_topup(args: argparse.Namespace) -> int:
    try:
        amount = Decimal(str(args.amount))
    except InvalidOperation:
        print("amount must be numeric", file=sys.stderr)
        return 2
    ledger = BotLedger(args.db, starting_balance=0)
    try:
        ledger.add_balance(amount, note=args.note)
        _print_status(ledger.status({}), as_json=args.json)
    finally:
        ledger.close()
    return 0


def _set_control(args: argparse.Namespace, key: str, value: str) -> int:
    ledger = BotLedger(args.db, starting_balance=0)
    try:
        ledger.set_control(key, value)
        print(f"{key}={value}")
    finally:
        ledger.close()
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    return _set_control(args, "stop_requested", "1")


def cmd_pause(args: argparse.Namespace) -> int:
    return _set_control(args, "paused", "1")


def cmd_resume(args: argparse.Namespace) -> int:
    return _set_control(args, "paused", "0")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simulated crypto bot CLI/TUI")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the simulated bot (TUI by default)")
    run.add_argument("--symbols", default=None)
    run.add_argument("--bars", type=int, default=200)
    run.add_argument("--timeframe", default=None, choices=["1m", "5m", "15m", "1h"])
    run.add_argument("--exchange", default=None, choices=["binance", "binance_futures", "bybit", "bybit_futures", "kraken", "okx"])
    run.add_argument("--market", default=None, choices=["spot", "futures"])
    run.add_argument("--starting-balance", default=None)
    run.add_argument("--strategy", default=None, help="single strategy id (overrides config)")
    run.add_argument("--strategies", default=None, help="comma-separated strategy ids")
    run.add_argument("--config", default=None, help="YAML runtime config (symbols, market, strategies)")
    run.add_argument("--funding-interval-seconds", type=float, default=28_800.0)
    run.add_argument("--max-leverage", type=float, default=2.0)
    run.add_argument("--stop-loss-pct", type=float, default=0.02)
    run.add_argument("--stub-feed", action="store_true", help="offline smoke test only; uses a stub exchange, never the default")
    run.add_argument("--db", default="data/bot_ledger.sqlite")
    run.add_argument("--runtime-db", default="data/bot_runtime.sqlite")
    run.add_argument("--max-bars", type=int, default=200, help="0=until stopped")
    run.add_argument("--interval", type=float, default=0.05, help="seconds between simulated bars")
    run.add_argument("--no-tui", action="store_true", help="print a summary instead of the TUI")
    run.add_argument("--json", action="store_true", help="JSON output")
    run.set_defaults(func=cmd_run)

    start = sub.add_parser("start", help="start the bot (TUI by default)")
    start.add_argument("--symbols", default=None)
    start.add_argument("--bars", type=int, default=200)
    start.add_argument("--timeframe", default=None, choices=["1m", "5m", "15m", "1h"])
    start.add_argument("--exchange", default=None, choices=["binance", "binance_futures", "bybit", "bybit_futures", "kraken", "okx"])
    start.add_argument("--market", default=None, choices=["spot", "futures"])
    start.add_argument("--starting-balance", default=None)
    start.add_argument("--strategy", default=None, help="single strategy id (overrides config)")
    start.add_argument("--strategies", default=None, help="comma-separated strategy ids")
    start.add_argument("--config", default=None, help="YAML runtime config (symbols, market, strategies)")
    start.add_argument("--funding-interval-seconds", type=float, default=28_800.0)
    start.add_argument("--max-leverage", type=float, default=2.0)
    start.add_argument("--stop-loss-pct", type=float, default=0.02)
    start.add_argument("--stub-feed", action="store_true")
    start.add_argument("--db", default="data/bot_ledger.sqlite")
    start.add_argument("--runtime-db", default="data/bot_runtime.sqlite")
    start.add_argument("--max-bars", type=int, default=0, help="0=until stopped")
    start.add_argument("--interval", type=float, default=0.5)
    start.add_argument("--no-tui", action="store_true")
    start.add_argument("--json", action="store_true")
    start.set_defaults(func=cmd_start)

    tui = sub.add_parser("tui", help="open the component dashboard and start the engine with x")
    tui.add_argument("--db", default="data/bot_ledger.sqlite")
    tui.add_argument("--symbols", default=None)
    tui.add_argument("--timeframe", default=None, choices=["1m", "5m", "15m", "1h"])
    tui.add_argument("--exchange", default=None, choices=["binance", "binance_futures", "bybit", "bybit_futures", "kraken", "okx"])
    tui.add_argument("--market", default=None, choices=["spot", "futures"])
    tui.add_argument("--starting-balance", default=None)
    tui.add_argument("--strategy", default=None, help="single strategy id (overrides config)")
    tui.add_argument("--strategies", default=None, help="comma-separated strategy ids")
    tui.add_argument("--config", default=None, help="YAML runtime config (symbols, market, strategies)")
    tui.add_argument("--bars", type=int, default=200)
    tui.add_argument("--max-leverage", type=float, default=2.0)
    tui.add_argument("--stop-loss-pct", type=float, default=0.02)
    tui.add_argument("--stub-feed", action="store_true")
    tui.set_defaults(func=cmd_tui)

    status = sub.add_parser("status", help="show ledger/status")
    status.add_argument("--db", default="data/bot_ledger.sqlite")
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=cmd_status)

    config = sub.add_parser("config", help="show/validate runtime configuration")
    config.add_argument("--config", default="config.yaml")
    config.add_argument("--json", action="store_true")
    config.set_defaults(func=cmd_config)

    tasks = sub.add_parser("tasks", help="show per-symbol task status")
    tasks.add_argument("--db", default="data/bot_ledger.sqlite")
    tasks.add_argument("--json", action="store_true")
    tasks.set_defaults(func=cmd_tasks)

    topup = sub.add_parser("topup", help="add simulated balance")
    topup.add_argument("--db", default="data/bot_ledger.sqlite")
    topup.add_argument("--amount", required=True)
    topup.add_argument("--note", default="cli topup")
    topup.add_argument("--json", action="store_true")
    topup.set_defaults(func=cmd_topup)

    stop = sub.add_parser("stop", help="request a clean stop")
    stop.add_argument("--db", default="data/bot_ledger.sqlite")
    stop.set_defaults(func=cmd_stop)

    pause = sub.add_parser("pause", help="pause processing")
    pause.add_argument("--db", default="data/bot_ledger.sqlite")
    pause.set_defaults(func=cmd_pause)

    resume = sub.add_parser("resume", help="resume processing")
    resume.add_argument("--db", default="data/bot_ledger.sqlite")
    resume.set_defaults(func=cmd_resume)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run" and args.no_tui:
        args.tui = False
    elif args.command == "run":
        args.tui = True
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
