"""WebSocket freshness and ordering checks, independent of exchange clients."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeedStatus:
    accepted: bool
    reason: str = "ok"
    needs_resync: bool = False


class FeedGuard:
    """Per-stream sequence and timestamp guard. Milliseconds are Unix UTC."""

    def __init__(self, stale_ms: int = 2_000, clock_skew_ms: int = 1_000) -> None:
        if stale_ms <= 0 or clock_skew_ms < 0:
            raise ValueError("invalid feed guard limits")
        self.stale_ms = stale_ms
        self.clock_skew_ms = clock_skew_ms
        self._last_sequence: dict[tuple[str, str], int] = {}
        self._last_event_ts: dict[tuple[str, str], int] = {}

    def inspect(self, exchange: str, symbol: str, sequence: int, event_ts_ms: int, now_ms: int) -> FeedStatus:
        key = exchange, symbol
        age = now_ms - event_ts_ms
        if abs(age) > self.clock_skew_ms:
            return FeedStatus(False, "clock_skew")
        if age > self.stale_ms:
            return FeedStatus(False, "stale_tick")
        previous = self._last_sequence.get(key)
        if previous is not None and sequence != previous + 1:
            return FeedStatus(False, "sequence_gap", True)
        if event_ts_ms <= self._last_event_ts.get(key, -1):
            return FeedStatus(False, "duplicate_or_out_of_order_timestamp")
        self._last_sequence[key] = sequence
        self._last_event_ts[key] = event_ts_ms
        return FeedStatus(True)

    def resync(self, exchange: str, symbol: str, sequence: int) -> FeedStatus:
        """Accept a fresh REST snapshot and reset only sequence ordering.

        The next delta timestamp still must be newer than the last valid frame.
        """
        self._last_sequence[(exchange, symbol)] = sequence
        return FeedStatus(True, "resynced")


def feed_entry_permitted(last_update: float, now: float, disconnect_limit_s: float) -> bool:
    """False until a valid first tick and after prolonged feed loss."""
    return last_update > 0 and 0 <= now - last_update <= disconnect_limit_s
