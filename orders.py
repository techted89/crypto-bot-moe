"""Decimal-typed execution plans and deterministic client order ids."""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
import hashlib
import json
from typing import Literal

from instruments import InstrumentSpec


OrderSide = Literal["buy", "sell"]
OrderType = Literal["limit", "market", "post_only", "stop_limit", "ioc", "fok"]


def deterministic_client_order_id(
    *,
    strategy_id: str,
    signal_bucket: str,
    symbol: str,
    side: OrderSide,
    leg: str = "",
) -> str:
    payload = {
        "strategy_id": strategy_id,
        "signal_bucket": signal_bucket,
        "symbol": symbol,
        "side": side,
        "leg": leg,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _decimal(value: object, field_name: str) -> Decimal:
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric") from exc
    if not result.is_finite():
        raise ValueError(f"{field_name} must be finite")
    return result


@dataclass(frozen=True)
class TradePlan:
    """Immutable execution plan using Decimal for price/quantity risk values."""

    strategy_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: Decimal
    price: Decimal | None
    stop_loss: Decimal | None = None
    take_profit: Decimal | None = None
    reduce_only: bool = False
    client_order_id: str = ""
    signal_bucket: str = "default"
    leg: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "quantity", _decimal(self.quantity, "quantity"))
        object.__setattr__(self, "price", None if self.price is None else _decimal(self.price, "price"))
        object.__setattr__(self, "stop_loss", None if self.stop_loss is None else _decimal(self.stop_loss, "stop_loss"))
        object.__setattr__(self, "take_profit", None if self.take_profit is None else _decimal(self.take_profit, "take_profit"))


def make_trade_plan(
    *,
    strategy_id: str,
    signal_bucket: str,
    symbol: str,
    side: OrderSide,
    order_type: OrderType,
    quantity: Decimal | str,
    price: Decimal | str | None = None,
    stop_loss: Decimal | str | None = None,
    take_profit: Decimal | str | None = None,
    reduce_only: bool = False,
    leg: str = "",
) -> TradePlan:
    client_order_id = deterministic_client_order_id(
        strategy_id=strategy_id,
        signal_bucket=signal_bucket,
        symbol=symbol,
        side=side,
        leg=leg,
    )
    return TradePlan(
        strategy_id=strategy_id,
        symbol=symbol,
        side=side,
        order_type=order_type,
        quantity=quantity,
        price=price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        reduce_only=reduce_only,
        client_order_id=client_order_id,
        signal_bucket=signal_bucket,
        leg=leg,
    )


def validate_trade_plan(plan: TradePlan) -> list[str]:
    """Return rejection reasons; an empty list means the plan is executable."""
    errors: list[str] = []
    if not plan.strategy_id or not plan.symbol:
        errors.append("strategy_id and symbol are required")
    if plan.side not in {"buy", "sell"}:
        errors.append("side must be buy or sell")
    if plan.order_type not in {"limit", "market", "post_only", "stop_limit", "ioc", "fok"}:
        errors.append("unsupported order_type")
    if not plan.client_order_id:
        errors.append("client_order_id is required")
    if plan.quantity <= 0:
        errors.append("quantity must be positive")
    if plan.order_type in {"limit", "post_only", "stop_limit", "ioc", "fok"}:
        if plan.price is None or plan.price <= 0:
            errors.append(f"{plan.order_type} requires a positive price")
    elif plan.order_type == "market" and plan.price is not None:
        errors.append("market orders must not carry a limit price")

    for label, value in (("stop_loss", plan.stop_loss), ("take_profit", plan.take_profit)):
        if value is not None and value <= 0:
            errors.append(f"{label} must be positive")

    if plan.price is not None and plan.price > 0:
        if plan.side == "buy":
            if plan.stop_loss is not None and plan.stop_loss >= plan.price:
                errors.append("buy stop_loss must be below entry")
            if plan.take_profit is not None and plan.take_profit <= plan.price:
                errors.append("buy take_profit must be above entry")
        else:
            if plan.stop_loss is not None and plan.stop_loss <= plan.price:
                errors.append("sell stop_loss must be above entry")
            if plan.take_profit is not None and plan.take_profit >= plan.price:
                errors.append("sell take_profit must be below entry")
    return errors


def quantize_plan(plan: TradePlan, spec: InstrumentSpec) -> TradePlan:
    """Round quantity down to lot size and prices to tick size before validation."""
    quantity = Decimal(str(spec.quantize_quantity(float(plan.quantity))))
    if quantity <= 0:
        raise ValueError("quantity rounds to zero at instrument lot size")
    price = None if plan.price is None else Decimal(
        str(spec.quantize_price(float(plan.price), side=plan.side))
    )
    stop_loss = None if plan.stop_loss is None else Decimal(
        str(spec.quantize_price(float(plan.stop_loss)))
    )
    take_profit = None if plan.take_profit is None else Decimal(
        str(spec.quantize_price(float(plan.take_profit)))
    )
    if price is not None and price <= 0:
        raise ValueError("price rounds to non-positive at instrument tick size")
    if price is not None:
        reason = spec.validate_order(float(price), float(quantity))
        if reason is not None:
            raise ValueError(f"minimum notional/instrument rule not met: {reason}")
    return replace(
        plan,
        quantity=quantity,
        price=price,
        stop_loss=stop_loss,
        take_profit=take_profit,
    )


def validate_or_raise(plan: TradePlan) -> TradePlan:
    errors = validate_trade_plan(plan)
    if errors:
        raise ValueError("; ".join(errors))
    return plan
