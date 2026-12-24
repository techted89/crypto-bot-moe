"""Read-only operational diagnostics; never executes orders or opens writes."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Mapping

from moe_runtime import FreeMoERouter


def open_read_only(path: str | Path) -> sqlite3.Connection:
    """Open a DB URI in read-only mode; nonexistent files fail closed."""
    target = Path(path).resolve()
    if not target.is_file():
        raise FileNotFoundError(str(target))
    if target.suffix not in {".sqlite", ".db", ".sqlite3"}:
        raise ValueError("only SQLite database files are accepted")
    uri = target.as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def router_diagnostics(router: FreeMoERouter) -> dict[str, Any]:
    """Return health and calibration only; provider secrets are never present."""
    return {
        "health": router.health_state(),
        "calibration": router.calibration_state(),
        "mode": "read_only",
    }


def decision_trace(db_path: str | Path, trace_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
    conn = open_read_only(db_path)
    try:
        packet = conn.execute("SELECT payload_json FROM stat_packets WHERE trace_id=?", (trace_id,)).fetchone()
        if packet is None:
            return []
        result = [{"stage": "stat_packet", **json.loads(packet["payload_json"])}]
        result.extend(
            {"stage": row["stage"], **json.loads(row["payload_json"])}
            for row in conn.execute(
                "SELECT stage, payload_json FROM decision_audit WHERE trace_id=? ORDER BY sequence LIMIT ?",
                (trace_id, int(limit)),
            )
        )
        return result
    finally:
        conn.close()


def overfit_report(run_results: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize the train/test degradation and parameter spread supplied by backtests."""
    rows = [dict(row) for row in run_results]
    if not rows:
        return {"runs": 0, "verdict": "insufficient_data"}
    required = {"train_net_usd", "test_net_usd", "parameters"}
    if not all(required <= set(row) for row in rows):
        raise ValueError("run_results require train_net_usd, test_net_usd, and parameters")
    degradation = [float(row["test_net_usd"]) - float(row["train_net_usd"]) for row in rows]
    parameter_spread = float(max(float(row["parameters"]["score"]) for row in rows)
                           - min(float(row["parameters"]["score"]) for row in rows))
    worst = min(degradation)
    return {
        "runs": len(rows),
        "mean_train_usd": sum(float(row["train_net_usd"]) for row in rows) / len(rows),
        "mean_test_usd": sum(float(row["test_net_usd"]) for row in rows) / len(rows),
        "worst_test_minus_train_usd": worst,
        "parameter_score_spread": parameter_spread,
        "verdict": "overfit_risk" if worst < -0.25 * abs(sum(float(row["train_net_usd"]) for row in rows) / len(rows))
        else "acceptable",
        "traceable": True,
    }
