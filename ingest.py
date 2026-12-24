"""Strict market-tick normalization and sequence-gap handling."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation


@dataclass(frozen=True)
class MarketTick:
    venue: str
    symbol: str
    ts_exchange_ms: int
    ts_recv_ms: int
    bid: Decimal
    ask: Decimal
    last: Decimal
    volume_24h: Decimal


def _decimal(value: object, field_name: str) -> Decimal:
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric") from exc
    if not result.is_finite():
        raise ValueError(f"{field_name} must be finite")
    return result


def normalize_tick(
    venue: str,
    symbol: str,
    ts_exchange_ms: int,
    ts_recv_ms: int,
    bid: object,
    ask: object,
    last: object,
    volume_24h: object,
) -> MarketTick:
    """Convert raw tick fields to Decimal and reject unusable books."""
    if not venue or not symbol:
        raise ValueError("venue and symbol are required")
    if ts_recv_ms < ts_exchange_ms:
        raise ValueError("receive timestamp precedes exchange timestamp")
    bid_d = _decimal(bid, "bid")
    ask_d = _decimal(ask, "ask")
    last_d = _decimal(last, "last")
    volume = _decimal(volume_24h, "volume_24h")
    if bid_d <= 0 or ask_d <= 0 or last_d <= 0:
        raise ValueError("bid, ask, and last prices must be positive")
    if ask_d < bid_d:
        raise ValueError("crossed book: ask must be >= bid")
    if volume < 0:
        raise ValueError("volume_24h must be non-negative")
    return MarketTick(venue, symbol, ts_exchange_ms, ts_recv_ms, bid_d, ask_d, last_d, volume)


def sequence_gap(previous_sequence: int, sequence: int) -> bool:
    """True for duplicates, regressions, and missing sequence numbers."""
    if sequence <= previous_sequence:
        return True
    return sequence > previous_sequence + 1
