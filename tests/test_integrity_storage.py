from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from storage import CandidateSeal, RuntimeStore


def test_runtime_store_pragmas_and_versioned_packet_replay(tmp_path):
    db = tmp_path / "runtime.sqlite"
    store = RuntimeStore(db)
    try:
        assert store.conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert store.conn.execute("PRAGMA synchronous").fetchone()[0] == 1
        assert store.conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert store.conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert store.schema_version == 1

        packet = {
            "schema_version": 2,
            "symbol": "BTC/USDT",
            "timeframe": "1m",
            "candle_ts": "2026-01-01T00:00:00Z",
            "bid": 99.0,
            "ask": 101.0,
        }
        assert store.record_stat_packet("trace-1", packet) is True
        assert store.record_stat_packet("trace-1", packet) is False
        assert store.replay_packets("BTC/USDT", "1m") == [("trace-1", packet)]
    finally:
        store.close()


def test_decision_audit_is_ordered_and_immutable(tmp_path):
    store = RuntimeStore(tmp_path / "audit.sqlite")
    try:
        packet = {"schema_version": 2, "symbol": "ETH/USDT", "candle_ts": "2026-01-01T00:00:00Z"}
        store.record_stat_packet("trace-a", packet)
        store.record_decision("trace-a", "risk_gate", {"allowed": True})
        store.record_decision("trace-a", "fill", {"quantity": 2.0})
        assert [row["stage"] for row in store.audit_trace("trace-a")] == ["stat_packet", "risk_gate", "fill"]
        with pytest.raises(sqlite3.IntegrityError):
            store.record_decision("trace-a", "risk_gate", {"allowed": False})
    finally:
        store.close()


def test_candidate_digest_detects_tampering_and_rejects_paths(tmp_path):
    seal = CandidateSeal(tmp_path / "candidates")
    path = seal.write("risk-review", {"risk": {"max_leverage": 1.5}})
    assert path.exists()
    assert seal.verify(path) == {"risk": {"max_leverage": 1.5}}
    path.write_text('{"risk":{"max_leverage":99}}', encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        seal.verify(path)
    with pytest.raises(ValueError, match="candidate name"):
        seal.write("../../LIVE_TRADING.arm", {"live": True})


def test_atomic_checkpoint_backup_rotation(tmp_path):
    db = tmp_path / "data" / "runtime.sqlite"
    store = RuntimeStore(db)
    backups = tmp_path / "backups"
    paths = [store.checkpoint_backup(backups, retention=2) for _ in range(3)]
    store.close()
    cover = RuntimeStore(paths[-1])
    assert cover.schema_version == 1
    cover.close()
    assert len(list(backups.glob("*.sqlite"))) == 2


def test_feed_guard_rejects_stale_skewed_duplicate_and_gap_frames():
    from feed_integrity import FeedGuard

    guard = FeedGuard(stale_ms=500, clock_skew_ms=50)
    clock = 1_000_000
    assert guard.inspect("b", "BTC", 10, clock, clock).accepted
    assert not guard.inspect("b", "BTC", 11, clock - 100, clock).accepted  # skew
    assert not guard.inspect("b", "BTC", 11, clock - 501, clock).accepted  # stale
    assert not guard.inspect("b", "BTC", 10, clock, clock).accepted  # replay
    gap = guard.inspect("b", "BTC", 12, clock, clock)
    assert not gap.accepted and gap.needs_resync
    assert guard.resync("b", "BTC", 12).accepted


def test_feed_health_halts_entries_after_disconnect():
    from feed_integrity import feed_entry_permitted

    assert feed_entry_permitted(last_update=10.0, now=10.1, disconnect_limit_s=1.0)
    assert not feed_entry_permitted(last_update=8.0, now=10.0, disconnect_limit_s=1.0)
    assert not feed_entry_permitted(last_update=0.0, now=10.0, disconnect_limit_s=1.0)
