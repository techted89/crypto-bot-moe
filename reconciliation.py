"""Deterministic local-vs-exchange position reconciliation."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal, Mapping


ReconciliationStatus = Literal["reconciled", "mismatch", "local_only", "exchange_only"]


@dataclass(frozen=True)
class PositionReconciliation:
    symbol: str
    local_quantity: Decimal
    exchange_quantity: Decimal
    difference: Decimal
    status: ReconciliationStatus


def _decimal(value: object, field_name: str) -> Decimal:
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric") from exc
    if not result.is_finite():
        raise ValueError(f"{field_name} must be finite")
    return result


def reconcile_positions(
    local: Mapping[str, Decimal | str],
    exchange: Mapping[str, Decimal | str],
    *,
    tolerance: Decimal | str = "0",
) -> list[PositionReconciliation]:
    """Compare local and exchange positions by symbol.

    Missing sides are treated as zero. A difference within ``tolerance`` is
    reconciled; otherwise it is a mismatch. Output is symbol-sorted.
    """
    tol = _decimal(tolerance, "tolerance")
    if tol < 0:
        raise ValueError("tolerance must be non-negative")
    symbols = sorted(set(local) | set(exchange))
    rows: list[PositionReconciliation] = []
    for symbol in symbols:
        local_qty = _decimal(local.get(symbol, "0"), f"local {symbol}")
        exchange_qty = _decimal(exchange.get(symbol, "0"), f"exchange {symbol}")
        difference = local_qty - exchange_qty
        if symbol not in local:
            status = "exchange_only"
        elif symbol not in exchange:
            status = "local_only"
        elif abs(difference) <= tol:
            status = "reconciled"
        else:
            status = "mismatch"
        rows.append(PositionReconciliation(symbol, local_qty, exchange_qty, difference, status))
    return rows
