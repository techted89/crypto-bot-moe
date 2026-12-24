"""Durable, deterministic audit and replay storage.

This module never handles exchange credentials or live arming state. All writes
are transactional; packets are uniquely keyed by trace and replay preserves the
exact canonical payload plus a version/hash for reproducibility.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import os
import hmac
import re
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1


def canonical_json(value: Any) -> str:
    """Serialize audit data deterministically without lossy float rounding."""
    def default(item: Any) -> Any:
        if hasattr(item, "isoformat"):
            return item.isoformat()
        if isinstance(item, (set, tuple)):
            return list(item)
        raise TypeError(f"not JSON serializable: {type(item).__name__}")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=default)


class RuntimeStore:
    """SQLite WAL store for versioned StatPackets and immutable decision traces."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    def _migrate(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    version INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS stat_packets (
                    trace_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    candle_ts TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    UNIQUE(symbol, timeframe, candle_ts, payload_sha256)
                );
                CREATE INDEX IF NOT EXISTS stat_packets_replay_idx
                    ON stat_packets(symbol, timeframe, candle_ts);
                CREATE TABLE IF NOT EXISTS decision_audit (
                    trace_id TEXT NOT NULL REFERENCES stat_packets(trace_id),
                    stage TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    PRIMARY KEY(trace_id, stage)
                );
                """
            )
            self.conn.execute("INSERT INTO schema_meta(version) SELECT ? WHERE NOT EXISTS (SELECT 1 FROM schema_meta)", (SCHEMA_VERSION,))
            version = self.conn.execute("SELECT version FROM schema_meta").fetchone()[0]
            if version != SCHEMA_VERSION:
                raise RuntimeError(f"unsupported runtime schema {version}; expected {SCHEMA_VERSION}")

    @property
    def schema_version(self) -> int:
        return int(self.conn.execute("SELECT version FROM schema_meta").fetchone()[0])

    def record_stat_packet(self, trace_id: str, packet: dict[str, Any]) -> bool:
        payload = canonical_json(packet)
        for field in ("schema_version", "symbol", "candle_ts"):
            if field not in packet:
                raise ValueError(f"missing replay field: {field}")
        with self._lock, self.conn:
            cursor = self.conn.execute(
                "INSERT OR IGNORE INTO stat_packets VALUES (?,?,?,?,?,?,?)",
                (
                    trace_id,
                    packet["symbol"],
                    str(packet.get("timeframe", "tick")),
                    str(packet["candle_ts"]),
                    str(packet["schema_version"]),
                    payload,
                    hashlib.sha256(payload.encode("utf-8")).hexdigest(),
                ),
            )
            return cursor.rowcount == 1

    def record_decision(self, trace_id: str, stage: str, payload: dict[str, Any]) -> None:
        if not stage or stage == "stat_packet":
            raise ValueError("invalid audit stage")
        with self._lock, self.conn:
            cursor = self.conn.execute(
                "INSERT INTO decision_audit VALUES (?,?,?,COALESCE((SELECT MAX(sequence)+1 FROM decision_audit WHERE trace_id=?),0))",
                (trace_id, stage, canonical_json(payload), trace_id),
            )
            if cursor.rowcount != 1:
                raise sqlite3.IntegrityError("audit row not written")

    def replay_packets(self, symbol: str, timeframe: str) -> list[tuple[str, dict[str, Any]]]:
        rows = self.conn.execute(
            "SELECT trace_id, payload_json FROM stat_packets WHERE symbol=? AND timeframe=? ORDER BY candle_ts, rowid",
            (symbol, timeframe),
        ).fetchall()
        return [(row["trace_id"], json.loads(row["payload_json"])) for row in rows]

    def audit_trace(self, trace_id: str) -> list[dict[str, Any]]:
        packet = self.conn.execute(
            "SELECT * FROM stat_packets WHERE trace_id=?", (trace_id,)
        ).fetchone()
        if packet is None:
            return []
        result = [{"stage": "stat_packet", **json.loads(packet["payload_json"])}]
        result.extend(
            {"stage": row["stage"], **json.loads(row["payload_json"])}
            for row in self.conn.execute(
                "SELECT stage, payload_json FROM decision_audit WHERE trace_id=? ORDER BY sequence",
                (trace_id,),
            )
        )
        return result

    def checkpoint_backup(self, directory: str | Path, retention: int = 7) -> Path:
        """Checkpoint WAL, make a transactionally consistent backup, rotate it."""
        if retention < 1:
            raise ValueError("retention must be positive")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"runtime-{time.time_ns()}.sqlite"
        with self._lock, self.conn:
            self.conn.execute("PRAGMA wal_checkpoint(FULL)")
            destination = sqlite3.connect(target)
            try:
                self.conn.backup(destination)
                destination.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                destination.close()
        backups = sorted(directory.glob("runtime-*.sqlite"), key=lambda p: p.name, reverse=True)
        for stale in backups[retention:]:
            stale.unlink()
        return target

    def close(self) -> None:
        with self._lock:
            self.conn.close()


class CandidateSeal:
    """SHA-256 sealed candidate diffs, confined to a dedicated directory."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).resolve()

    def write(self, name: str, diff: dict[str, Any]) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name) or name.startswith("."):
            raise ValueError("invalid candidate name")
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{name}.json"
        self._assert_confined(target)
        body = canonical_json(diff)
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        self._atomic_write(target, body)
        self._atomic_write(target.with_suffix(".sha256"), digest + "\n")
        return target

    def verify(self, path: str | Path) -> dict[str, Any]:
        target = Path(path).resolve()
        self._assert_confined(target)
        digest_path = target.with_suffix(".sha256")
        body = target.read_bytes()
        expected = digest_path.read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("invalid candidate digest")
        actual = hashlib.sha256(body).hexdigest()
        if not hmac.compare_digest(actual, expected):
            raise ValueError("candidate digest mismatch")
        return json.loads(body)

    def _assert_confined(self, path: Path) -> None:
        if path.parent != self.directory or path.suffix != ".json" or path.is_symlink():
            raise ValueError("candidate escaped its directory")

    @staticmethod
    def _atomic_write(path: Path, body: str) -> None:
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)


