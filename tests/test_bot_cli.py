from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "bot_cli.py", *args],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=120,
    )


def test_cli_run_status_topup_and_stop(tmp_path):
    db = tmp_path / "bot.sqlite"
    runtime = tmp_path / "runtime.sqlite"
    started = run_cli(
        "run", "--db", str(db), "--runtime-db", str(runtime),
        "--stub-feed", "--timeframe", "1m", "--max-bars", "60", "--no-tui", "--json",
    )
    assert started.returncode == 0, started.stderr
    payload = json.loads(started.stdout)
    assert payload["bars_processed"] > 0
    assert payload["fills_total"] > 0
    assert payload["equity"] > 0

    status = run_cli("status", "--db", str(db), "--json")
    assert status.returncode == 0, status.stderr
    assert json.loads(status.stdout)["bars_processed"] == payload["bars_processed"]

    topped = run_cli(
        "topup", "--db", str(db), "--amount", "250", "--note", "cli test", "--json",
    )
    assert topped.returncode == 0, topped.stderr
    assert json.loads(topped.stdout)["deposited"] >= 10250

    stopped = run_cli("stop", "--db", str(db))
    assert stopped.returncode == 0
    status_after = run_cli("status", "--db", str(db), "--json")
    assert json.loads(status_after.stdout)["stop_requested"] is True


def test_cli_start_headless_stub(tmp_path):
    result = run_cli(
        "start", "--db", str(tmp_path / "start.sqlite"),
        "--runtime-db", str(tmp_path / "start_runtime.sqlite"),
        "--stub-feed", "--timeframe", "1m", "--max-bars", "10",
        "--no-tui", "--json",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["bars_processed"] > 0
    assert payload["components"]["moe_agent"]["mode"] == "local_deterministic"


def test_cli_multi_symbol_multi_strategy_futures_config(tmp_path):
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(
        "bot:\n"
        "  symbols: [BTC/USDT, ETH/USDT]\n"
        "  market: futures\n"
        "  exchange: binance\n"
        "  starting_balance: 10000\n"
        "strategies: [moe-multi, ema_cross]\n"
        "strategy_map:\n"
        "  BTC/USDT: [moe-multi, ema_cross]\n"
        "  ETH/USDT: [moe-multi]\n"
        "instruments:\n"
        "  BTC/USDT: {tick_size: 0.1, lot_size: 0.001, min_notional: 5}\n",
        encoding="utf-8",
    )
    result = run_cli(
        "run", "--config", str(config_path),
        "--db", str(tmp_path / "multi.sqlite"),
        "--runtime-db", str(tmp_path / "multi_runtime.sqlite"),
        "--stub-feed", "--timeframe", "1m", "--max-bars", "30",
        "--no-tui", "--json",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert len(payload["tasks"]) == 2
    assert payload["fills_total"] > 0
    assert payload["components"]["data_feed"]["market"] == "futures"
    assert len(payload["strategy_reports"]) >= 3


def test_cli_config_and_tasks_commands(tmp_path):
    config_path = tmp_path / "runtime.yaml"
    config_path.write_text(
        "bot:\n"
        "  symbols: [BTC/USDT, ETH/USDT]\n"
        "  market: futures\n"
        "  exchange: binance\n"
        "  starting_balance: 10000\n"
        "strategies: [moe-multi, ema_cross]\n"
        "strategy_map:\n"
        "  BTC/USDT: [moe-multi, ema_cross]\n"
        "  ETH/USDT: [moe-multi]\n",
        encoding="utf-8",
    )
    shown = run_cli("config", "--config", str(config_path), "--json")
    assert shown.returncode == 0, shown.stderr
    config_payload = json.loads(shown.stdout)
    assert config_payload["symbols"] == ["BTC/USDT", "ETH/USDT"]
    assert config_payload["market"] == "futures"
    assert config_payload["strategies"] == ["moe-multi", "ema_cross"]

    db = tmp_path / "tasks.sqlite"
    runtime = tmp_path / "tasks_runtime.sqlite"
    started = run_cli(
        "start", "--config", str(config_path), "--db", str(db),
        "--runtime-db", str(runtime), "--stub-feed", "--timeframe", "1m",
        "--max-bars", "20", "--no-tui", "--json",
    )
    assert started.returncode == 0, started.stderr
    tasks = run_cli("tasks", "--db", str(db), "--json")
    assert tasks.returncode == 0, tasks.stderr
    task_payload = json.loads(tasks.stdout)
    assert len(task_payload["tasks"]) == 2


def test_cli_status_fails_cleanly_without_ledger(tmp_path):
    result = run_cli("status", "--db", str(tmp_path / "missing.sqlite"), "--json")
    assert result.returncode == 2
    assert "no ledger" in result.stderr
