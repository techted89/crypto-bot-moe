"""End-to-end paper pipeline: strategy -> risk -> OMS -> L2 fill -> audit trail."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
from typing import Any

import pandas as pd

from contracts import TradeIntent, make_client_order_id
from execution_sim import L2Book, BookLevel, walk_l2_book
from instruments import InstrumentSpec
from leverage import LiquidationMonitor
from oms import OrderManagementSystem, OrderStatus
from risk import PortfolioRiskGate, sized_quantity
from storage import RuntimeStore
from strategies import StrategyContext, build_context, generate_intent


@dataclass(frozen=True)
class Candle:
    symbol: str
    timeframe: str
    candle_ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]
    atr: float = 1.0
    funding_z: float = 0.0
    oi_change: float = 0.0
    htf_adx: float = 0.0
    htf_ema_fast: float | None = None
    htf_ema_slow: float | None = None


@dataclass
class PipelineReport:
    status: str
    reason: str
    intent: dict[str, Any] | None = None
    order_id: str | None = None
    filled_quantity: float = 0.0
    average_price: float = 0.0
    fee: float = 0.0
    trace_id: str | None = None


def _book_levels(levels: tuple[object, ...]) -> tuple[BookLevel, ...]:
    """Accept either BookLevel objects or plain (price, size) pairs."""
    normalized: list[BookLevel] = []
    for level in levels:
        if isinstance(level, BookLevel):
            normalized.append(level)
        else:
            price, size = level
            normalized.append(BookLevel(price=float(price), size=float(size)))
    return tuple(normalized)


def _spread_bps(bids: tuple[BookLevel, ...], asks: tuple[BookLevel, ...]) -> float:
    bid = bids[0].price
    ask = asks[0].price
    return (ask - bid) / ((bid + ask) / 2) * 10_000


def execute_candles(
    candles: list[Candle],
    *,
    risk_gate: PortfolioRiskGate,
    oms: OrderManagementSystem,
    store: RuntimeStore,
    spec: InstrumentSpec,
    liquidation_monitor: LiquidationMonitor | None = None,
    strategy_id: str = "moe-multi",
) -> PipelineReport:
    """Consume one completed candle at a time; latest actionable candle executes."""
    if len(candles) < 30:
        return PipelineReport("hold", "insufficient_history")
    frame = pd.DataFrame({
        "timestamp": [candle.candle_ts for candle in candles],
        "symbol": [candle.symbol for candle in candles],
        "timeframe": [candle.timeframe for candle in candles],
        "open": [candle.open for candle in candles],
        "high": [candle.high for candle in candles],
        "low": [candle.low for candle in candles],
        "close": [candle.close for candle in candles],
        "volume": [candle.volume for candle in candles],
    })
    latest = candles[-1]
    if latest.close <= 0 or latest.atr <= 0:
        return PipelineReport("hold", "invalid_latest_candle")
    if not latest.bids or not latest.asks:
        return PipelineReport("hold", "empty_book")
    if liquidation_monitor is not None:
        try:
            marked = liquidation_monitor.mark(latest.symbol, latest.close)
        except KeyError:
            marked = None
        if marked is not None and marked.status != "safe":
            return PipelineReport("liquidation_risk", marked.status)
    context = build_context(
        frame,
        htf_ema_fast=[latest.htf_ema_fast] * 3 if latest.htf_ema_fast is not None else None,
        htf_ema_slow=[latest.htf_ema_slow] * 3 if latest.htf_ema_slow is not None else None,
        htf_close=[latest.close] * 3,
        htf_adx=latest.htf_adx,
        funding_z=latest.funding_z,
        oi_change=latest.oi_change,
        adx_period=14,
    )
    raw = generate_intent(context, strategy_id=strategy_id)
    if raw["action"] == "HOLD":
        return PipelineReport("hold", raw["reason"], intent=raw)
    price = latest.close
    quantity = sized_quantity(
        price,
        latest.atr,
        risk_gate.equity_usd,
        spec,
        volatility_target_pct=1.0,
        max_leverage=risk_gate.config.max_leverage,
    )
    if quantity <= 0:
        return PipelineReport("rejected", "below_min_notional", intent=raw)
    # Convert the strategy output to the strict contract before risk can inspect it.
    payload = {
        "schema_version": "1.0",
        "symbol": latest.symbol,
        "strategy_id": strategy_id,
        "candle_ts": latest.candle_ts,
        "action": raw["action"],
        "confidence": float(raw["confidence"]),
        "max_risk_bps": float(raw["max_risk_bps"]),
        "rationale_hash": raw["rationale_hash"],
        "ttl_ms": int(raw["ttl_ms"]),
        "idempotency_key": raw["idempotency_key"],
        "quantity": quantity,
    }
    intent = TradeIntent(**payload)
    cid = make_client_order_id(
        symbol=latest.symbol, strategy_id=intent.strategy_id, candle_ts=latest.candle_ts,
        side=intent.action if intent.action in {"BUY", "SELL"} else "BUY", quantity=quantity,
    )
    try:
        existing = oms.get_order(cid)
        return PipelineReport("duplicate", "idempotent_replay", intent=payload, order_id=cid,
                             filled_quantity=existing.filled_quantity)
    except KeyError:
        pass
    decision = risk_gate.check_intent(
        intent,
        price=price,
        notional_usd=quantity * price,
        spread_bps=_spread_bps(_book_levels(latest.bids), _book_levels(latest.asks)),
        bar_index=len(candles) - 1,
    )
    if not decision.allowed:
        return PipelineReport("blocked", decision.reason, intent=payload)
    try:
        oms.create_order(client_order_id=cid, symbol=latest.symbol, side=intent.action,
                         quantity=quantity, now_ms=int(latest.candle_ts.timestamp() * 1000))
    except ValueError as error:
        if "duplicate" not in str(error):
            return PipelineReport("error", str(error), intent=payload)
        existing = oms.get_order(cid)
        return PipelineReport("duplicate", "idempotent_replay", intent=payload, order_id=cid,
                             filled_quantity=existing.filled_quantity)
    oms.transition(cid, OrderStatus.RISK_CHECKED, now_ms=int(latest.candle_ts.timestamp() * 1000))
    oms.transition(cid, OrderStatus.SUBMITTED, now_ms=int(latest.candle_ts.timestamp() * 1000) + 1)
    book = L2Book(
        bids=_book_levels(latest.bids),
        asks=_book_levels(latest.asks),
    )
    fill = walk_l2_book(book, intent.action, quantity, taker_fee=spec.taker_fee)
    if fill.quantity > 0:
        oms.record_fill(cid, fill_id=f"{cid}:{fill.quantity:.12f}", quantity=fill.quantity,
                        now_ms=int(latest.candle_ts.timestamp() * 1000) + 2)
    trace_id = hashlib.sha256(cid.encode()).hexdigest()
    store.record_stat_packet(trace_id, {
        "schema_version": "2.0",
        "symbol": latest.symbol,
        "candle_ts": latest.candle_ts.isoformat(),
        "timeframe": latest.timeframe,
        "sequence": len(candles),
        "bid": _book_levels(latest.bids)[0].price,
        "ask": _book_levels(latest.asks)[0].price,
        "atr": latest.atr,
        "ema_fast": context.ema_fast,
        "ema_slow": context.ema_slow,
        "funding": latest.funding_z,
        "regime": "strategy",
        "features": {},
    })
    store.record_decision(trace_id, "intent", {**payload, "risk_decision": decision.reason})
    store.record_decision(trace_id, "fill", {
        "order_id": cid,
        "status": fill.status,
        "quantity": fill.quantity,
        "average_price": fill.average_price,
        "fee": fill.fee,
    })
    if fill.quantity > 0:
        risk_gate.register_position(latest.symbol, intent.action, len(candles) - 1, fill.quantity * price)
        if liquidation_monitor is not None and latest.symbol not in liquidation_monitor.symbols:
            liquidation_margin = fill.notional / risk_gate.config.max_leverage
            liquidation_monitor.register(
                latest.symbol,
                signed_quantity=fill.quantity if intent.action == "BUY" else -fill.quantity,
                entry_price=fill.average_price,
                margin_balance=liquidation_margin,
            )
    return PipelineReport(
        fill.status,
        "filled" if fill.status == "filled" else "partial_or_insufficient_depth",
        intent=payload,
        order_id=cid,
        filled_quantity=fill.quantity,
        average_price=fill.average_price,
        fee=fill.fee,
        trace_id=trace_id,
    )
