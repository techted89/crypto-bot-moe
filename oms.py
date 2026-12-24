"""Deterministic order state machine with an append-only in-memory ledger."""
from __future__ import annotations

from enum import Enum
import math
from typing import Literal

from pydantic import Field

from contracts import FinitePositive, StrictModel


class OrderStatus(str, Enum):
    """Supported lifecycle states; terminal states never accept more fills."""

    CREATED = "CREATED"
    RISK_CHECKED = "RISK_CHECKED"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    CANCELED = "CANCELED"
    EXPIRED = "EXPIRED"


class Order(StrictModel):
    """An immutable order snapshot; updates create a new ledger entry."""

    client_order_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    side: Literal["BUY", "SELL"]
    quantity: FinitePositive
    filled_quantity: float = Field(ge=0, allow_inf_nan=False)
    status: OrderStatus
    created_at_ms: int = Field(ge=0)
    updated_at_ms: int = Field(ge=0)


class OrderManagementSystem:
    """Own orders and expose only immutable snapshots to callers."""

    _LEGAL_TRANSITIONS = {
        OrderStatus.CREATED: {OrderStatus.RISK_CHECKED, OrderStatus.REJECTED, OrderStatus.CANCELED, OrderStatus.EXPIRED},
        OrderStatus.RISK_CHECKED: {OrderStatus.SUBMITTED, OrderStatus.REJECTED, OrderStatus.CANCELED, OrderStatus.EXPIRED},
        OrderStatus.SUBMITTED: {OrderStatus.PARTIALLY_FILLED, OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.EXPIRED},
        OrderStatus.PARTIALLY_FILLED: {OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.EXPIRED},
    }
    def __init__(self) -> None:
        self._orders: dict[str, Order] = {}
        self._ledger: list[Order] = []
        self._fills: dict[str, tuple[str, float]] = {}

    @property
    def ledger(self) -> tuple[Order, ...]:
        """Return every order-version snapshot in deterministic append order."""
        return tuple(self._ledger)

    def create_order(
        self,
        *,
        client_order_id: str,
        symbol: str,
        side: Literal["BUY", "SELL"],
        quantity: float,
        now_ms: int,
    ) -> Order:
        """Create and persist a new order; client ids may never be reused."""
        if client_order_id in self._orders:
            raise ValueError(f"duplicate client_order_id: {client_order_id}")
        order = Order(
            client_order_id=client_order_id,
            symbol=symbol,
            side=side,
            quantity=quantity,
            filled_quantity=0.0,
            status=OrderStatus.CREATED,
            created_at_ms=now_ms,
            updated_at_ms=now_ms,
        )
        self._orders[client_order_id] = order
        self._ledger.append(order)
        return order

    def transition(self, client_order_id: str, new_status: OrderStatus, *, now_ms: int) -> Order:
        """Transition one order if the edge is legal, appending its new copy."""
        order = self._orders[client_order_id]
        if new_status not in self._LEGAL_TRANSITIONS.get(order.status, set()):
            raise ValueError(f"illegal transition: {order.status.value} -> {new_status.value}")
        if new_status is OrderStatus.FILLED and order.filled_quantity != order.quantity:
            raise ValueError("FILLED requires filled_quantity == quantity")
        if new_status is OrderStatus.PARTIALLY_FILLED and not 0 < order.filled_quantity < order.quantity:
            raise ValueError("PARTIALLY_FILLED requires a nonzero partial fill")
        updated = order.model_copy(update={"status": new_status, "updated_at_ms": now_ms})
        self._orders[client_order_id] = updated
        self._ledger.append(updated)
        return updated

    def get_order(self, client_order_id: str) -> Order:
        """Return the latest immutable order copy."""
        return self._orders[client_order_id]

    def record_fill(
        self, client_order_id: str, *, fill_id: str, quantity: float, now_ms: int
    ) -> Order:
        """Apply a unique positive fill and return a new partial/final snapshot.

        Retrying an identical exchange ``fill_id`` is a no-op. A reused id with
        different order/quantity data, an overfill, or a new terminal fill fails.
        """
        if fill_id in self._fills:
            if self._fills[fill_id] != (client_order_id, quantity):
                raise ValueError("conflicting retry for fill_id")
            return self._orders[client_order_id]
        order = self._orders[client_order_id]
        if order.status in {OrderStatus.FILLED, OrderStatus.REJECTED, OrderStatus.CANCELED, OrderStatus.EXPIRED}:
            raise ValueError("cannot fill a terminal order")
        if order.status not in {OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED}:
            raise ValueError("order must be SUBMITTED before fills")
        if not math.isfinite(quantity) or quantity <= 0:
            raise ValueError("fill quantity must be finite and positive")
        filled = order.filled_quantity + quantity
        if filled > order.quantity:
            raise ValueError("fill exceeds remaining order quantity")
        status = OrderStatus.FILLED if filled == order.quantity else OrderStatus.PARTIALLY_FILLED
        updated = order.model_copy(
            update={"filled_quantity": filled, "status": status, "updated_at_ms": now_ms}
        )
        self._fills[fill_id] = (client_order_id, quantity)
        self._orders[client_order_id] = updated
        self._ledger.append(updated)
        return updated
