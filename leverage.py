"""Paper-only leverage, maintenance-margin, and liquidation simulation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class MaintenanceTier:
    """Notional bracket and maintenance-margin rate for a linear instrument."""

    lower_notional_usd: float
    maintenance_margin_rate: float

    def __post_init__(self) -> None:
        if self.lower_notional_usd < 0:
            raise ValueError("tier lower notional must be non-negative")
        if not 0 <= self.maintenance_margin_rate < 1:
            raise ValueError("maintenance margin rate must be in [0, 1)")


@dataclass(frozen=True)
class LiquidationStatus:
    symbol: str
    signed_quantity: float
    entry_price: float
    margin_balance: float
    mark_price: float
    liquidation_price: float
    maintenance_margin: float
    equity: float
    margin_ratio: float
    distance_pct: float
    safe: bool
    status: str


def maintenance_rate_for(notional_usd: float, tiers: Sequence[MaintenanceTier]) -> float:
    """Return the MMR for the highest bracket whose lower bound is reachable."""
    if not tiers:
        return 0.005
    if notional_usd < 0:
        raise ValueError("notional must be non-negative")
    eligible = [tier for tier in tiers if tier.lower_notional_usd <= notional_usd]
    if not eligible:
        eligible = [min(tiers, key=lambda tier: tier.lower_notional_usd)]
    return max(eligible, key=lambda tier: tier.lower_notional_usd).maintenance_margin_rate


def liquidation_price(
    *,
    signed_quantity: float,
    entry_price: float,
    margin_balance: float,
    mark_price: float,
    maintenance_tiers: Sequence[MaintenanceTier] = (),
) -> float:
    """Solve the isolated-margin liquidation price for a linear perpetual.

    Long: equity = W + q(P_liq - P). Short: equity = W - q(P_liq - P).
    Tiered MMR is selected from the mark-price notional.
    """
    if signed_quantity == 0 or entry_price <= 0 or margin_balance <= 0 or mark_price <= 0:
        raise ValueError("position, prices, and margin must be positive/valid")
    notional = abs(signed_quantity) * mark_price
    mmr = maintenance_rate_for(notional, maintenance_tiers)
    if signed_quantity > 0:
        return (signed_quantity * entry_price - margin_balance) / (
            signed_quantity * (1.0 - mmr)
        )
    quantity = -signed_quantity
    return (margin_balance / quantity + entry_price) / (1.0 + mmr)


def liquidation_status(
    *,
    symbol: str,
    signed_quantity: float,
    entry_price: float,
    margin_balance: float,
    mark_price: float,
    maintenance_tiers: Sequence[MaintenanceTier] = (),
    safety_buffer_pct: float = 5.0,
) -> LiquidationStatus:
    """Evaluate isolated-margin liquidation distance and buffer at a mark price."""
    if safety_buffer_pct < 0:
        raise ValueError("safety_buffer_pct must be non-negative")
    if signed_quantity == 0:
        raise ValueError("signed_quantity must be non-zero")
    liq = liquidation_price(
        signed_quantity=signed_quantity,
        entry_price=entry_price,
        margin_balance=margin_balance,
        mark_price=mark_price,
        maintenance_tiers=maintenance_tiers,
    )
    notional = abs(signed_quantity) * mark_price
    mmr = maintenance_rate_for(notional, maintenance_tiers)
    maintenance = notional * mmr
    equity = margin_balance + signed_quantity * (mark_price - entry_price)
    ratio = equity / maintenance if maintenance > 0 else float("inf")
    distance = abs(mark_price - liq) / mark_price * 100.0
    if equity <= maintenance:
        status = "liquidation"
    elif (signed_quantity > 0 and mark_price <= liq) or (
        signed_quantity < 0 and mark_price >= liq
    ):
        status = "liquidation"
    elif distance < safety_buffer_pct:
        status = "near_liquidation"
    else:
        status = "safe"
    return LiquidationStatus(
        symbol=symbol,
        signed_quantity=signed_quantity,
        entry_price=entry_price,
        margin_balance=margin_balance,
        mark_price=mark_price,
        liquidation_price=liq,
        maintenance_margin=maintenance,
        equity=equity,
        margin_ratio=ratio,
        distance_pct=distance,
        safe=status == "safe",
        status=status,
    )


class LiquidationMonitor:
    """Track isolated linear positions and evaluate them against mark prices."""

    def __init__(self, maintenance_tiers: Sequence[MaintenanceTier] = (),
                 safety_buffer_pct: float = 5.0) -> None:
        self.maintenance_tiers = tuple(maintenance_tiers)
        self.safety_buffer_pct = safety_buffer_pct
        self._positions: dict[str, dict[str, float]] = {}

    def register(
        self,
        symbol: str,
        *,
        signed_quantity: float,
        entry_price: float,
        margin_balance: float,
    ) -> None:
        if symbol in self._positions:
            raise ValueError(f"position already registered: {symbol}")
        if signed_quantity == 0 or entry_price <= 0 or margin_balance <= 0:
            raise ValueError("invalid liquidation position")
        self._positions[symbol] = {
            "signed_quantity": signed_quantity,
            "entry_price": entry_price,
            "margin_balance": margin_balance,
        }

    def mark(self, symbol: str, mark_price: float) -> LiquidationStatus:
        try:
            position = self._positions[symbol]
        except KeyError as exc:
            raise KeyError(f"unregistered symbol: {symbol}") from exc
        return liquidation_status(
            symbol=symbol,
            mark_price=mark_price,
            maintenance_tiers=self.maintenance_tiers,
            safety_buffer_pct=self.safety_buffer_pct,
            **position,
        )

    def statuses(self, marks: Mapping[str, float]) -> dict[str, LiquidationStatus]:
        return {symbol: self.mark(symbol, mark_price) for symbol, mark_price in marks.items()}

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(self._positions)

    def close(self, symbol: str) -> None:
        self._positions.pop(symbol, None)
