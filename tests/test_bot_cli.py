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


def test_cli_status_fails_cleanly_without_ledger(tmp_path):
    result = run_cli("status", "--db", str(tmp_path / "missing.sqlite"), "--json")
    assert result.returncode == 2
    assert "no ledger" in result.stderr
