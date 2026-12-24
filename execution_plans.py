"""Paper execution simulation for typed Decimal order plans."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from execution_sim import L2Book, LimitOrder, simulate_limit_fill, walk_l2_book
from orders import TradePlan


Side = Literal["BUY", "SELL"]


@dataclass(frozen=True)
class PlanExecution:
    status: str
    filled_quantity: Decimal
    average_price: Decimal | None
    fee: Decimal
    reason: str = ""


def _decimal(value: float | Decimal) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _result(status: str, filled_quantity: Decimal, notional: Decimal,
            fee: Decimal, reason: str = "") -> PlanExecution:
    average = None if filled_quantity <= 0 else notional / filled_quantity
    return PlanExecution(status, filled_quantity, average, fee, reason)


def _side(side: str) -> Side:
    normalized = side.upper()
    if normalized not in {"BUY", "SELL"}:
        raise ValueError("side must be BUY or SELL")
    return normalized  # type: ignore[return-value]


def _levels(book: L2Book, side: Side):
    return book.asks if side == "BUY" else book.bids


def _would_cross(book: L2Book, side: Side, price: float) -> bool:
    return any(
        (side == "BUY" and level.price <= price) or (side == "SELL" and level.price >= price)
        for level in _levels(book, side)
    )


def _available_at(book: L2Book, side: Side, price: float) -> float:
    for level in _levels(book, side):
        if level.price == price:
            return level.size
    return 0.0


def _execute_limit(
    plan: TradePlan,
    book: L2Book,
    *,
    trades_ahead: float,
    available_level_volume: float | None,
    maker_fee: float,
    taker_fee: float,
) -> tuple[str, float, float, float, str]:
    if plan.price is None:
        return "invalid_order", 0.0, 0.0, 0.0, "limit price required"
    side = _side(plan.side)
    limit = float(plan.price)
    result = simulate_limit_fill(
        book,
        LimitOrder(side, limit, float(plan.quantity)),  # type: ignore[arg-type]
        trades_ahead=trades_ahead,
        available_level_volume=available_level_volume,
        maker_fee=maker_fee,
        taker_fee=taker_fee,
    )
    status = {"filled": "filled", "partial": "partial", "queued": "queued"}.get(
        result.status, result.status
    )
    return status, result.quantity, result.notional, result.fee, ""


def simulate_plan(
    plan: TradePlan,
    book: L2Book,
    *,
    trades_ahead: float = 0.0,
    available_level_volume: float | None = None,
    maker_fee: float = 0.0,
    taker_fee: float = 0.0,
    mark_price: float | None = None,
    max_slippage: float | None = None,
) -> PlanExecution:
    """Simulate a limit/market/post-only/IOC/FOK/stop-limit plan against an L2 book.

    Orders are paper-only; this never contacts an exchange.
    """
    if plan.quantity <= 0:
        return _result("invalid_order", Decimal("0"), Decimal("0"), Decimal("0"),
                       "quantity must be positive")

    side = _side(plan.side)
    if plan.order_type == "market":
        if plan.price is not None:
            return _result("invalid_order", Decimal("0"), Decimal("0"), Decimal("0"),
                           "market orders must not carry a price")
        fill = walk_l2_book(
            book, side, float(plan.quantity),
            max_slippage=max_slippage, taker_fee=taker_fee,
        )
        return _result(fill.status, _decimal(fill.quantity), _decimal(fill.notional),
                       _decimal(fill.fee), "")

    if plan.order_type == "stop_limit":
        if plan.stop_loss is None:
            return _result("invalid_order", Decimal("0"), Decimal("0"), Decimal("0"),
                           "stop_limit requires a stop")
        trigger = float(plan.stop_loss)
        mark = mark_price if mark_price is not None else (
            (book.bids[0].price + book.asks[0].price) / 2
            if book.bids and book.asks else 0.0
        )
        triggered = mark <= trigger if side == "BUY" else mark >= trigger
        if not triggered:
            return _result("not_triggered", Decimal("0"), Decimal("0"), Decimal("0"),
                           f"mark {mark:.8f} did not reach stop {trigger:.8f}")
        return _simulate_as_limit(plan, book, trades_ahead=trades_ahead,
                                  available_level_volume=available_level_volume,
                                  maker_fee=maker_fee, taker_fee=taker_fee)

    if plan.order_type in {"limit", "post_only"}:
        if plan.order_type == "post_only" and plan.price is not None:
            if _would_cross(book, side, float(plan.price)):
                return _result("rejected_post_only", Decimal("0"), Decimal("0"),
                               Decimal("0"), "post-only order would cross")
        return _simulate_as_limit(plan, book, trades_ahead=trades_ahead,
                                  available_level_volume=available_level_volume,
                                  maker_fee=maker_fee, taker_fee=taker_fee)

    if plan.order_type in {"ioc", "fok"}:
        if plan.price is None:
            return _result("invalid_order", Decimal("0"), Decimal("0"), Decimal("0"),
                           "IOC/FOK requires a limit price")
        available = _available_at(book, side, float(plan.price))
        status, quantity, notional, fee, reason = _execute_limit(
            plan, book, trades_ahead=trades_ahead,
            available_level_volume=available,
            maker_fee=maker_fee, taker_fee=taker_fee,
        )
        if plan.order_type == "fok" and status != "filled":
            return _result("fok_rejected", Decimal("0"), Decimal("0"), Decimal("0"),
                           "book could not fill the full order")
        if plan.order_type == "ioc":
            if status == "filled":
                return _result("filled", _decimal(quantity), _decimal(notional),
                               _decimal(fee), reason)
            if status == "partial":
                return _result("ioc_partial", _decimal(quantity), _decimal(notional),
                               _decimal(fee), reason)
            return _result("ioc_rejected", Decimal("0"), Decimal("0"), Decimal("0"),
                           "no liquidity at limit")
        return _result(status, _decimal(quantity), _decimal(notional),
                       _decimal(fee), reason)

    return _result("invalid_order", Decimal("0"), Decimal("0"), Decimal("0"),
                   "unsupported order type")


def _simulate_as_limit(
    plan: TradePlan,
    book: L2Book,
    *,
    trades_ahead: float,
    available_level_volume: float | None,
    maker_fee: float,
    taker_fee: float,
) -> PlanExecution:
    status, quantity, notional, fee, reason = _execute_limit(
        plan, book, trades_ahead=trades_ahead,
        available_level_volume=available_level_volume,
        maker_fee=maker_fee, taker_fee=taker_fee,
    )
    return _result(status, _decimal(quantity), _decimal(notional), _decimal(fee), reason)
