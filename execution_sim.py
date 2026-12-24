"""Pure, deterministic execution primitives for backtests (no exchange integration)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import math
import random
from typing import Literal


Side = Literal["BUY", "SELL"]


@dataclass(frozen=True)
class BookLevel:
    price: float
    size: float

    def __post_init__(self) -> None:
        if self.price <= 0 or self.size < 0:
            raise ValueError("book prices must be positive and sizes non-negative")

    @property
    def quantity(self) -> float:
        return self.size


@dataclass(frozen=True)
class L2Book:
    bids: tuple[BookLevel, ...]
    asks: tuple[BookLevel, ...]
    timestamp: object | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bids", tuple(self.bids))
        object.__setattr__(self, "asks", tuple(self.asks))


@dataclass(frozen=True)
class Fill:
    price: float
    quantity: float
    fee: float
    liquidity: Literal["maker", "taker"] = "taker"


@dataclass(frozen=True)
class ExecutionResult:
    side: str
    requested_quantity: float
    quantity: float
    notional: float
    average_price: float
    fee: float
    status: str
    fills: tuple[Fill, ...] = ()

    @property
    def filled_quantity(self) -> float:
        return self.quantity

    @property
    def vwap(self) -> float:
        """Gross-of-fee VWAP plus per-unit execution cost (rebates lower VWAP for sells)."""
        if not self.quantity:
            return 0.0
        sign = 1.0 if self.side == "BUY" else -1.0
        return self.average_price + sign * self.fee / self.quantity

    @property
    def remaining_quantity(self) -> float:
        return self.requested_quantity - self.quantity


def walk_l2_book(book: L2Book, side: Side, quantity: float, *,
                 max_slippage: float | None = None, maker_fee: float = 0.0,
                 taker_fee: float = 0.0) -> ExecutionResult:
    """Walk displayed L2 levels without mutation or fills beyond available size.

    Slippage is relative to the untouched best price. Negative rates are rebates.
    """
    side = side.upper()
    if side not in ("BUY", "SELL") or quantity <= 0:
        return ExecutionResult(side, quantity, 0, 0, 0, 0, "invalid_order")
    levels = book.asks if side == "BUY" else book.bids
    remaining, notional, fees = quantity, 0.0, 0.0
    fills: list[Fill] = []
    reference = levels[0].price if levels else 0.0
    stopped_by_slippage = False
    for level in levels:
        if remaining <= 1e-15:
            break
        if reference and max_slippage is not None:
            move = (level.price - reference) / reference
            if (side == "BUY" and move > max_slippage) or (side == "SELL" and -move > max_slippage):
                stopped_by_slippage = True
                break
        filled = min(remaining, level.size)
        if filled <= 0:
            continue
        value = filled * level.price
        notional += value
        fee = value * taker_fee  # market orders are always aggressive/taker
        fees += fee
        fills.append(Fill(level.price, filled, fee, "taker"))
        remaining -= filled
    filled = quantity - remaining
    status = "filled" if remaining <= 1e-12 and filled > 0 else "insufficient_depth"
    return ExecutionResult(side, quantity, filled, notional,
                           notional / filled if filled else 0.0, fees, status, tuple(fills))


simulate_market_order = walk_l2_book
book_walk = walk_l2_book


@dataclass
class LatencyModel:
    """Lognormal latency with caller-owned RNG; median_ms is the lognormal median."""
    median_ms: float = 100.0
    sigma: float = 0.25
    rng: object = field(default_factory=random.Random)

    def sample_seconds(self) -> float:
        if self.median_ms < 0 or self.sigma < 0:
            raise ValueError("latency parameters must be non-negative")
        return self.rng.lognormvariate(math.log(self.median_ms / 1000.0), self.sigma)

    def delay(self) -> float:
        return self.sample_seconds()


@dataclass(frozen=True)
class DelayedBook:
    available_at: datetime
    latency_seconds: float


def delayed_book_match(book: L2Book, latency_seconds: float, callback,
                       *, now: datetime | None = None) -> DelayedBook:
    """Deliver an unchanged book to callback and return its due timestamp.

    This synchronous helper never sleeps. A replay engine should call it when its
    simulated clock reaches the order decision; it may enqueue the returned due time
    when modelling a full delayed event queue.
    """
    if latency_seconds < 0:
        raise ValueError("latency_seconds must be non-negative")
    callback(book)
    return DelayedBook((now or datetime.now(timezone.utc)) + timedelta(seconds=latency_seconds),
                       latency_seconds)


@dataclass(frozen=True)
class LimitOrder:
    side: Side
    price: float
    quantity: float


def simulate_limit_fill(book: L2Book, order: LimitOrder, *, trades_ahead: float = 0.0,
                        available_level_volume: float | None = None,
                        tick_size: float = 0.0, maker_fee: float = 0.0,
                        taker_fee: float = 0.0) -> ExecutionResult:
    """Replay queue-aware limit fills against a trade-through or available touch volume.

    Best-price touch alone does nothing. Crossing levels flush one tick at a time;
    explicit available_level_volume then fills the final touched level after queue.
    """
    side = order.side.upper()
    if side not in ("BUY", "SELL") or order.quantity <= 0 or order.price <= 0:
        return ExecutionResult(side, order.quantity, 0, 0, 0, 0, "invalid_order")
    levels = book.asks if side == "BUY" else book.bids

    def crosses(price: float) -> bool:
        return price < order.price if side == "BUY" else price > order.price

    remaining, notional, fees = order.quantity, 0.0, 0.0
    fills: list[Fill] = []
    crossed = False
    for level in levels:
        if remaining <= 1e-15:
            break
        if crosses(level.price):
            crossed = True
            filled = min(remaining, level.size)
        elif level.price == order.price and crossed:
            # Liquidity revealed by a through trade may clear the touched level.
            filled = min(remaining, max(0.0, level.size - trades_ahead))
        else:
            break
        if filled:
            value = filled * level.price
            fee = value * maker_fee
            fills.append(Fill(level.price, filled, fee, "maker"))
            notional, fees, remaining = notional + value, fees + fee, remaining - filled
    if remaining > 1e-15 and available_level_volume is not None and levels:
        touched = next((level for level in levels if level.price == order.price), None)
        if touched is not None:
            filled = min(remaining, max(0.0, available_level_volume - trades_ahead), touched.size)
            if filled:
                value = filled * order.price
                fee = value * maker_fee
                fills.append(Fill(order.price, filled, fee, "maker"))
                notional, fees, remaining = notional + value, fees + fee, remaining - filled
    quantity = order.quantity - remaining
    status = "filled" if remaining <= 1e-12 else ("partial" if quantity else "queued")
    return ExecutionResult(side, order.quantity, quantity, notional,
                           notional / quantity if quantity else 0.0, fees, status, tuple(fills))


@dataclass(frozen=True)
class FundingSettlement:
    symbol: str
    timestamp: datetime
    cashflow: float
    signed_notional: float
    status: str


class FundingLedger:
    """Exactly-once funding at explicit UTC boundaries; no pro-rata off-slot accrual."""

    def __init__(self, settlement_hours: tuple[int, ...] = (0, 8, 16)):
        self.settlement_hours = tuple(settlement_hours)
        self._settled: set[tuple[str, datetime]] = set()

    @staticmethod
    def _utc(timestamp: datetime) -> datetime:
        if timestamp.tzinfo is None:
            return timestamp.replace(tzinfo=timezone.utc)
        return timestamp.astimezone(timezone.utc)

    def is_settlement_time(self, timestamp: datetime) -> bool:
        timestamp = self._utc(timestamp)
        return (timestamp.hour in self.settlement_hours and timestamp.minute == 0
                and timestamp.second == 0 and timestamp.microsecond == 0)

    def settle(self, symbol: str, signed_quantity: float, mark_price: float,
               funding_rate: float, timestamp: datetime) -> FundingSettlement:
        timestamp = self._utc(timestamp)
        key = (symbol, timestamp)
        signed_notional = signed_quantity * mark_price
        if not self.is_settlement_time(timestamp):
            return FundingSettlement(symbol, timestamp, 0.0, signed_notional, "off_schedule")
        if key in self._settled:
            return FundingSettlement(symbol, timestamp, 0.0, signed_notional, "duplicate")
        self._settled.add(key)
        # Positive funding: longs pay and shorts receive; negative funding reverses it.
        return FundingSettlement(symbol, timestamp, -signed_notional * funding_rate,
                                 signed_notional, "settled")

    @property
    def settled_timestamps(self) -> frozenset[tuple[str, datetime]]:
        return frozenset(self._settled)


def settle_funding(symbol: str, signed_quantity: float, mark_price: float,
                   funding_rate: float, timestamp: datetime,
                   settlement_hours=(0, 8, 16)) -> FundingSettlement:
    """Stateless settlement helper; use FundingLedger when replaying repeated bars."""
    return FundingLedger(settlement_hours).settle(symbol, signed_quantity, mark_price,
                                                 funding_rate, timestamp)


def accrue_interval_rate(principal: float, annual_rate: float, *,
                         elapsed_seconds: float, interval_seconds: float = 3600,
                         periods_per_year: float | None = None) -> float:
    """Simple borrow/margin interest for complete elapsed intervals only."""
    if interval_seconds <= 0 or elapsed_seconds < 0:
        raise ValueError("invalid accrual interval")
    periods_per_year = periods_per_year or (365.0 * 24 * 3600 / interval_seconds)
    intervals = int(elapsed_seconds // interval_seconds)
    return principal * annual_rate * intervals / periods_per_year


@dataclass(frozen=True)
class LinearPerpPosition:
    signed_quantity: float
    entry_price: float
    initial_margin: float


@dataclass(frozen=True)
class MarginSafety:
    mark_pnl: float
    last_pnl: float
    equity: float
    maintenance_margin: float
    margin_ratio: float
    safe: bool
    status: str


def margin_safety(position: LinearPerpPosition, mark_price: float, last_price: float,
                  maintenance_margin_rate: float = 0.005,
                  wallet_balance: float = 0.0) -> MarginSafety:
    """Linear-perp status: liquidate on marked equity, while retaining last-price PnL."""
    mark_pnl = position.signed_quantity * (mark_price - position.entry_price)
    last_pnl = position.signed_quantity * (last_price - position.entry_price)
    equity = max(0.0, position.initial_margin + wallet_balance + mark_pnl)
    maintenance = abs(position.signed_quantity) * mark_price * maintenance_margin_rate
    denominator = position.initial_margin + wallet_balance + mark_pnl
    ratio = equity / maintenance if maintenance > 0 else float("inf")
    safe = denominator > maintenance
    return MarginSafety(mark_pnl, last_pnl, equity, maintenance, ratio,
                        safe, "safe" if safe else "liquidation")
