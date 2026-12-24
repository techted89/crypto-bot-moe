"""Paper-only market-event workflows, trigger policy, and simulated order actions."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from contracts import TradeIntent
from execution_sim import L2Book, walk_l2_book
from instruments import InstrumentSpec
from leverage import LiquidationStatus
from risk import PortfolioRiskGate, volatility_target_notional


Action = Literal["SIMULATE_ORDER", "ALERT", "REDUCE"]
Side = Literal["BUY", "SELL"]


@dataclass(frozen=True)
class MarketObservation:
    symbol: str
    candle_ts: datetime
    bar_index: int
    price: float
    previous_price: float
    atr: float
    ema_fast: float
    ema_slow: float
    rsi: float
    funding_z: float
    oi_change: float
    spread_bps: float
    book_imbalance: float
    equity_usd: float
    liquidation_status: LiquidationStatus | None = None


@dataclass(frozen=True)
class MarketAnalysis:
    price_change_pct: float
    atr_pct: float
    trend: str
    rsi_signal: str
    funding_signal: str
    oi_signal: str
    obi_signal: str
    liquidation_risk: bool
    summary: str


@dataclass(frozen=True)
class AutomationPolicy:
    price_change_pct: float = 0.005
    volatility_pct: float = 0.02
    funding_z: float = 2.0
    spread_bps: float = 50.0
    liquidation_buffer_pct: float = 5.0
    cooldown_bars: int = 3
    max_events_per_cycle: int = 5


@dataclass(frozen=True)
class AutomationEvent:
    name: str
    priority: int
    severity: str
    message: str
    suggested_action: Action
    side: Side | None
    analysis: MarketAnalysis
    dedupe_key: str


@dataclass(frozen=True)
class SimulatedOrder:
    event_name: str
    action: str
    risk_allowed: bool
    risk_reason: str
    quantity: float
    average_price: float
    fee: float
    notional: float
    status: str
    order_id: str
    side: Side | None = None


@dataclass
class AutomationCycle:
    analysis: MarketAnalysis
    events: tuple[AutomationEvent, ...] = ()
    actions: tuple[SimulatedOrder, ...] = ()


def _digest(*parts: object) -> str:
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True, default=str).encode()
    ).hexdigest()


def analyze_observation(observation: MarketObservation) -> MarketAnalysis:
    price_change = (
        (observation.price / observation.previous_price - 1.0) * 10_000.0
        if observation.previous_price > 0
        else 0.0
    )
    atr_pct = observation.atr / observation.price * 100.0 if observation.price > 0 else 0.0
    trend = "up" if observation.ema_fast >= observation.ema_slow else "down"

    if observation.rsi >= 70:
        rsi_signal = "overbought"
    elif observation.rsi <= 30:
        rsi_signal = "oversold"
    else:
        rsi_signal = "neutral"

    if observation.funding_z >= 2:
        funding_signal = "crowded_long"
    elif observation.funding_z <= -2:
        funding_signal = "crowded_short"
    else:
        funding_signal = "neutral"

    if price_change > 0 and observation.oi_change < 0:
        oi_signal = "weak_long_breakout"
    elif price_change < 0 and observation.oi_change > 0:
        oi_signal = "weak_short_breakout"
    elif price_change > 0 and observation.oi_change > 0:
        oi_signal = "confirmed_long_breakout"
    elif price_change < 0 and observation.oi_change < 0:
        oi_signal = "confirmed_short_breakout"
    else:
        oi_signal = "neutral"

    if observation.book_imbalance >= 0.6:
        obi_signal = "bid_heavy"
    elif observation.book_imbalance <= 0.4:
        obi_signal = "ask_heavy"
    else:
        obi_signal = "balanced"

    liquidation_risk = bool(
        observation.liquidation_status is not None
        and observation.liquidation_status.status != "safe"
    )
    summary = (
        f"{observation.symbol} {trend} trend; {atr_pct:.2f}% ATR; "
        f"RSI {observation.rsi:.1f}; funding z {observation.funding_z:.2f}; "
        f"OI {observation.oi_change:+.4f}; OBI {observation.book_imbalance:.2f}"
    )
    if liquidation_risk:
        summary += "; liquidation proximity"
    return MarketAnalysis(
        price_change_pct=price_change,
        atr_pct=atr_pct,
        trend=trend,
        rsi_signal=rsi_signal,
        funding_signal=funding_signal,
        oi_signal=oi_signal,
        obi_signal=obi_signal,
        liquidation_risk=liquidation_risk,
        summary=summary,
    )


def evaluate_events(
    observation: MarketObservation,
    analysis: MarketAnalysis,
    policy: AutomationPolicy,
    last_event_bar: dict[str, int] | None = None,
) -> list[AutomationEvent]:
    """Return priority-ordered events, respecting a per-symbol cooldown."""
    last = last_event_bar or {}
    events: list[AutomationEvent] = []

    def emit(name: str, priority: int, severity: str, message: str,
             action: Action, side: Side | None) -> None:
        key = f"{observation.symbol}:{name}"
        previous = last.get(key)
        if previous is not None and observation.bar_index - previous < policy.cooldown_bars:
            return
        events.append(AutomationEvent(
            name=name,
            priority=priority,
            severity=severity,
            message=message,
            suggested_action=action,
            side=side,
            analysis=analysis,
            dedupe_key=key,
        ))

    if analysis.liquidation_risk:
        status = observation.liquidation_status
        distance = status.distance_pct if status else 0.0
        emit("liquidation_near", 1, "urgent",
             f"liquidation proximity at {distance:.2f}% from mark",
             "REDUCE", None)

    if observation.spread_bps >= policy.spread_bps:
        emit("spread_blowout", 2, "warning",
             f"spread {observation.spread_bps:.1f} bps exceeds cap",
             "ALERT", None)

    if analysis.oi_signal.startswith("weak_"):
        emit("oi_divergence", 3, "warning",
             f"OI divergence: {analysis.oi_signal}",
             "ALERT", None)

    if abs(observation.funding_z) >= policy.funding_z:
        side = "SELL" if observation.funding_z > 0 else "BUY"
        emit("funding_extreme", 4, "warning",
             f"funding z {observation.funding_z:+.2f}",
             "SIMULATE_ORDER", side)

    if abs(analysis.price_change_pct) >= policy.price_change_pct * 10_000.0:
        if (analysis.trend == "up" and analysis.price_change_pct > 0) or (
            analysis.trend == "down" and analysis.price_change_pct < 0
        ):
            side = "BUY" if analysis.price_change_pct > 0 else "SELL"
            emit("price_breakout", 5, "info",
                 f"price {analysis.price_change_pct:+.1f} bps with {analysis.trend} trend",
                 "SIMULATE_ORDER", side)

    if observation.rsi >= 70 or observation.rsi <= 30:
        side = "SELL" if observation.rsi >= 70 else "BUY"
        emit("rsi_extreme", 6, "info",
             f"RSI {observation.rsi:.1f} is {analysis.rsi_signal}",
             "SIMULATE_ORDER", side)

    if analysis.atr_pct >= policy.volatility_pct * 100.0:
        side = "BUY" if analysis.price_change_pct > 0 else "SELL"
        emit("volatility_spike", 7, "info",
             f"ATR {analysis.atr_pct:.2f}% exceeds volatility trigger",
             "SIMULATE_ORDER", side)

    events.sort(key=lambda event: (event.priority, event.dedupe_key))
    return events[:policy.max_events_per_cycle]


class AutomationRunner:
    """Analyze events, gate them, and simulate paper fills without live orders."""

    def __init__(self, policy: AutomationPolicy, spec: InstrumentSpec,
                 risk_gate: PortfolioRiskGate) -> None:
        self.policy = policy
        self.spec = spec
        self.risk_gate = risk_gate
        self.last_event_bar: dict[str, int] = {}

    def run(self, observation: MarketObservation, book: L2Book,
            moe_action: str | None = None) -> AutomationCycle:
        analysis = analyze_observation(observation)
        events = evaluate_events(observation, analysis, self.policy, self.last_event_bar)
        for event in events:
            self.last_event_bar[event.dedupe_key] = observation.bar_index
        actions = tuple(
            self._simulate(event, observation, book, moe_action=moe_action)
            for event in events
        )
        return AutomationCycle(analysis=analysis, events=tuple(events), actions=actions)

    def _simulate(self, event: AutomationEvent, observation: MarketObservation,
                 book: L2Book, moe_action: str | None = None) -> SimulatedOrder:
        order_id = _digest(observation.symbol, event.name, observation.bar_index)
        if moe_action in {"BUY", "SELL"} and event.side in {"BUY", "SELL"}:
            if event.side != moe_action:
                return SimulatedOrder(
                    event_name=event.name,
                    action=event.suggested_action,
                    risk_allowed=False,
                    risk_reason="moe_disagreement",
                    quantity=0.0,
                    average_price=0.0,
                    fee=0.0,
                    notional=0.0,
                    status="blocked",
                    order_id=order_id,
                    side=event.side,
                )
        if event.suggested_action != "SIMULATE_ORDER" or event.side not in {"BUY", "SELL"}:
            return SimulatedOrder(
                event_name=event.name,
                action=event.suggested_action,
                risk_allowed=False,
                risk_reason="alert_only",
                quantity=0.0,
                average_price=0.0,
                fee=0.0,
                notional=0.0,
                status="alert_only",
                order_id=order_id,
                side=event.side,
            )

        notional = volatility_target_notional(
            observation.price,
            observation.atr,
            observation.equity_usd,
            max_leverage=self.risk_gate.config.max_leverage,
        )
        quantity = self.spec.quantize_quantity(notional / observation.price)
        if quantity <= 0:
            return SimulatedOrder(event.name, "SIMULATE_ORDER", False, "below_min_notional",
                                  0.0, 0.0, 0.0, 0.0, "blocked", order_id)
        price = self.spec.quantize_price(observation.price, side=event.side)
        if self.spec.validate_order(price, quantity) is not None:
            return SimulatedOrder(event.name, "SIMULATE_ORDER", False, "invalid_instrument",
                                  quantity, price, 0.0, quantity * price, "blocked", order_id)

        intent = TradeIntent(
            schema_version="1.0",
            symbol=observation.symbol,
            strategy_id="automation",
            candle_ts=observation.candle_ts,
            action=event.side,
            confidence=0.80,
            max_risk_bps=50.0,
            rationale_hash=_digest(event.name, observation.symbol, observation.bar_index,
                                   price, quantity),
            ttl_ms=60_000,
            idempotency_key=(
                f"automation:{observation.symbol}:{event.name}:{observation.bar_index}"
            ),
            quantity=quantity,
        )
        decision = self.risk_gate.check_intent(
            intent,
            price=price,
            notional_usd=quantity * price,
            spread_bps=observation.spread_bps,
            bar_index=observation.bar_index,
        )
        if not decision.allowed:
            return SimulatedOrder(
                event.name, "SIMULATE_ORDER", False, decision.reason, quantity, price, 0.0,
                quantity * price, "blocked", order_id,
            )

        fill = walk_l2_book(book, event.side, quantity, taker_fee=self.spec.taker_fee)
        return SimulatedOrder(
            event_name=event.name,
            action="SIMULATE_ORDER",
            risk_allowed=True,
            risk_reason="ok",
            quantity=fill.quantity,
            average_price=fill.average_price,
            fee=fill.fee,
            notional=fill.notional,
            status=fill.status,
            order_id=_digest(observation.symbol, event.name, observation.bar_index,
                             event.side, quantity),
            side=event.side,
        )
