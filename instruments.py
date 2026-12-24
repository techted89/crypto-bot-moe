"""Exchange-independent instrument metadata and deterministic precision handling."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR
from enum import Enum
from threading import RLock
import time


class MarketType(str, Enum):
    SPOT = "spot"
    LINEAR_PERP = "linear_perp"
    INVERSE_PERP = "inverse_perp"


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    market_type: MarketType | str = MarketType.SPOT
    contract_size: float = 1.0
    tick_size: float = 0.00000001
    lot_size: float = 0.00000001
    min_notional: float = 0.0
    maker_fee: float = 0.0
    taker_fee: float = 0.0
    maintenance_margin_rate: float = 0.005
    maintenance_margin_tiers: tuple[tuple[float, float], ...] | None = None
    quote_volume: float = 0.0
    spread_bps: float = float("inf")
    liquidity: float = 0.0
    age_days: float = 0.0
    max_leverage: float = 0.0
    funding_interval_hours: float = 8.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "market_type", MarketType(self.market_type))
        if not self.symbol or self.contract_size <= 0:
            raise ValueError("symbol and positive contract_size are required")
        if self.tick_size <= 0 or self.lot_size <= 0 or self.min_notional < 0:
            raise ValueError("invalid instrument precision or notional")
        if self.maintenance_margin_rate < 0:
            raise ValueError("maintenance_margin_rate must be non-negative")

    @classmethod
    def from_ccxt_market(cls, market: dict) -> "InstrumentSpec":
        """Build a spec from an already-loaded CCXT market (no network calls)."""
        if market.get("type") == "swap" or market.get("swap"):
            kind = MarketType.INVERSE_PERP if market.get("inverse") else MarketType.LINEAR_PERP
        else:
            kind = MarketType.SPOT
        precision = market.get("precision") or {}
        limits = market.get("limits") or {}
        tick = precision.get("price") or 0.00000001
        lot = precision.get("amount") or (limits.get("amount") or {}).get("min") or 0.00000001
        # CCXT occasionally expresses precision as decimal digits rather than a step.
        if isinstance(tick, int) and tick >= 0:
            tick = 10.0 ** (-tick)
        if isinstance(lot, int) and lot >= 0:
            lot = 10.0 ** (-lot)
        tiers = market.get("maintenance_margin_tiers")
        return cls(
            symbol=market["symbol"], market_type=kind,
            contract_size=market.get("contractSize") or 1.0,
            tick_size=float(tick), lot_size=float(lot),
            min_notional=float((limits.get("cost") or {}).get("min") or 0),
            maker_fee=float(market.get("maker") or 0),
            taker_fee=float(market.get("taker") or 0),
            maintenance_margin_tiers=tuple(tuple(x) for x in tiers) if tiers else None,
            quote_volume=float(market.get("quoteVolume") or 0),
            spread_bps=float(market.get("spread_bps", float("inf"))),
            liquidity=float(market.get("liquidity") or 0),
            age_days=float(market.get("age_days") or 0),
            max_leverage=float((limits.get("leverage") or {}).get("max") or 0),
            funding_interval_hours=float(market.get("funding_interval_hours") or 8),
        )

    @property
    def tick(self) -> float:
        return self.tick_size

    @property
    def lot(self) -> float:
        return self.lot_size

    def quantize_quantity(self, quantity: float) -> float:
        """Round base-asset quantity down; never manufacture an extra unit."""
        step = Decimal(str(self.lot_size))
        value = (Decimal(str(quantity)) / step).to_integral_value(rounding=ROUND_DOWN) * step
        return float(value)

    def quantize_price(self, price: float, side: str | None = None) -> float:
        """Round to nearest tick, or conservatively down/up for sell/buy."""
        step = Decimal(str(self.tick_size))
        scaled = Decimal(str(price)) / step
        normalized = side.lower() if side is not None else None
        rounding = {"buy": ROUND_CEILING, "sell": ROUND_FLOOR}.get(normalized)
        if side is not None and rounding is None:
            raise ValueError("side must be buy or sell")
        ticks = scaled.to_integral_value(rounding=rounding) if rounding else round(scaled)
        return float(ticks * step)

    def validate_order(self, price: float, quantity: float) -> str | None:
        """Return a machine-readable rejection reason, or None when valid."""
        if price <= 0 or quantity <= 0:
            return "invalid_size"
        if price * quantity * self.contract_size < self.min_notional:
            return "below_min_notional"
        if self.quantize_quantity(quantity) != quantity:
            return "invalid_lot"
        quantized = self.quantize_price(price)
        if abs(quantized - price) > self.tick_size * 1e-8:
            return "invalid_tick"
        return None


def rank_universe(instruments, *, min_quote_volume: float = 0.0,
                  max_spread_bps: float = float("inf"), min_liquidity: float = 0.0,
                  min_age_days: float = 0.0, blacklist=()) -> list[InstrumentSpec]:
    """Filter a tactical universe, ranking survivors by quote volume descending."""
    blocked = set(blacklist)
    selected = [s for s in instruments
                if s.symbol not in blocked and s.quote_volume >= min_quote_volume
                and s.spread_bps <= max_spread_bps and s.liquidity >= min_liquidity
                and s.age_days >= min_age_days]
    return sorted(selected, key=lambda s: (-s.quote_volume, -s.liquidity, s.symbol))


class InstrumentRegistry:
    """Thread-safe daily snapshot; refresh failure retains the last good snapshot."""

    def __init__(self, loader, *, ttl_seconds: float = 86_400.0, clock=time.time):
        self.loader = loader
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        self._snapshot: dict[str, InstrumentSpec] = {}
        self._expires = float("-inf")
        self._lock = RLock()
        self.last_error: Exception | None = None

    def _ensure(self) -> None:
        if self.clock() >= self._expires:
            self.refresh()

    def refresh(self, instruments=None) -> list[InstrumentSpec]:
        with self._lock:
            self._expires = float("-inf")  # concurrent readers retry until good data lands
            try:
                loaded = self.loader() if instruments is None else instruments
                if isinstance(loaded, dict):
                    loaded = loaded.values()
                snapshot = {item.symbol: item for item in loaded}
                if not snapshot:
                    raise ValueError("refusing to cache an empty instrument universe")
                self._snapshot = snapshot
                self._expires = self.clock() + self.ttl_seconds
                self.last_error = None
            except Exception as exc:
                self.last_error = exc
                if not self._snapshot:
                    raise
                self._expires = self.clock() + 60.0  # stale, but prevent hammering
            return list(self._snapshot.values())

    def list(self) -> list[InstrumentSpec]:
        with self._lock:
            self._ensure()
            return list(self._snapshot.values())

    def get(self, symbol: str) -> InstrumentSpec:
        with self._lock:
            self._ensure()
            return self._snapshot[symbol]

    def universe(self, **filters) -> list[InstrumentSpec]:
        return rank_universe(self.list(), **filters)
