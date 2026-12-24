from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from contracts import TradeIntent

Side = Literal["BUY", "SELL"]


@dataclass(frozen=True)
class RiskConfig:
    max_spread_bps: float = 25.0
    risk_per_trade_pct: float = 0.5
    max_leverage: float = 2.0
    max_gross_exposure_usd: float = 50_000.0
    max_net_exposure_usd: float = 25_000.0
    max_concurrent_positions: int = 3
    max_daily_loss_usd: float = 500.0
    max_drawdown_pct: float = 10.0
    max_consecutive_losses: int = 5
    min_hold_bars: int = 3
    post_stop_cooldown_bars: int = 3
    reversal_confidence: float = 0.70
    confidence_floor: float = 0.55
    correlation_limit: float = 0.70


@dataclass
class _Position:
    side: Side
    entry_bar: int
    stopped: bool = False


@dataclass
class RiskDecision:
    allowed: bool
    reason: str = "ok"
    remaining_gross_usd: float = 0.0
    effective_margin_ratio: float = 1.0


class PortfolioRiskGate:
    """Pre-trade state machine and portfolio exposure limits.

    Calls must provide a monotonic clock/bar sequence. This class is intentionally
    deterministic and has no network or exchange dependency.
    """

    def __init__(self, config: RiskConfig, initial_equity_usd: float = 10_000.0) -> None:
        if initial_equity_usd <= 0:
            raise ValueError("initial equity must be positive")
        self.config = config
        self.equity_usd = float(initial_equity_usd)
        self.peak_equity_usd = float(initial_equity_usd)
        self.realized_usd = 0.0
        self.daily_realized_usd = 0.0
        self.consecutive_losses = 0
        self.halted = False
        self.halt_reason: str | None = None
        self.positions: dict[str, _Position] = {}
        self.last_stop_bar: dict[str, int] = {}
        self.position_notional: dict[str, float] = {}

    @classmethod
    def from_settings(cls, risk, *, initial_equity_usd: float = 10_000.0) -> "PortfolioRiskGate":
        return cls(
            RiskConfig(
                max_spread_bps=risk.max_spread_bps,
                risk_per_trade_pct=risk.risk_per_trade_pct,
                max_leverage=risk.max_leverage,
                max_gross_exposure_usd=risk.max_gross_exposure_usd,
                max_net_exposure_usd=risk.max_net_exposure_usd,
                max_concurrent_positions=risk.max_concurrent_positions,
                max_daily_loss_usd=risk.max_daily_loss_usd,
                max_drawdown_pct=risk.max_drawdown_pct,
                max_consecutive_losses=risk.max_consecutive_losses,
                min_hold_bars=risk.min_hold_bars,
                post_stop_cooldown_bars=risk.post_stop_cooldown_bars,
                reversal_confidence=risk.reversal_confidence,
                confidence_floor=risk.confidence_floor,
            ),
            initial_equity_usd,
        )

    def _trip(self, reason: str) -> None:
        if not self.halted:
            self.halted = True
            self.halt_reason = reason

    def update_pnl(self, realized_usd: float, *, day_key: str = "day") -> None:
        self.realized_usd += realized_usd
        self.daily_realized_usd += realized_usd
        if realized_usd < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
        if self.daily_realized_usd <= -self.config.max_daily_loss_usd:
            self._trip("max_daily_loss")
        if self.equity_usd <= self.peak_equity_usd * (1 - self.config.max_drawdown_pct / 100):
            self._trip("max_drawdown")
        if self.consecutive_losses >= self.config.max_consecutive_losses:
            self._trip("max_consecutive_losses")

    def mark_equity(self, equity_usd: float, *, realized_usd: float = 0.0) -> None:
        self.equity_usd = max(0.0, float(equity_usd))
        self.peak_equity_usd = max(self.peak_equity_usd, self.equity_usd)
        self.update_pnl(realized_usd)

    def reset_day(self, day_key: str | None = None) -> None:
        """Reset daily accounting only; circuit-breaker state remains for the session."""
        self.daily_realized_usd = 0.0

    def gross_exposure(self) -> float:
        return sum(abs(value) for value in self.position_notional.values())

    # Position sizing is kept separately from exposure bookkeeping so callers
    # decide whether a notional is quote or base units.

    def register_position(self, symbol: str, side: Side, entry_bar: int, notional_usd: float) -> None:
        self.positions[symbol] = _Position(side=side, entry_bar=entry_bar)
        self.position_notional[symbol] = max(0.0, float(notional_usd))

    def close_position(self, symbol: str, *, bar_index: int, stop_out: bool = False) -> None:
        self.positions.pop(symbol, None)
        self.position_notional.pop(symbol, None)
        if stop_out:
            self.last_stop_bar[symbol] = bar_index

    def open_position_count(self) -> int:
        return len(self.positions)

    def net_exposure(self) -> float:
        total = 0.0
        for symbol, position in self.positions.items():
            notional = self.position_notional.get(symbol, 0.0)
            total += notional if position.side == "BUY" else -notional
        return total

    def check_intent(
        self,
        intent: TradeIntent | None = None,
        *,
        symbol: str | None = None,
        action: str | None = None,
        confidence: float | None = None,
        price: float | None = None,
        notional_usd: float | None = None,
        spread_bps: float | None = None,
        now_s: float | None = None,
        bar_index: int | None = None,
        reduce_only: bool = False,
        feed_fresh: bool = True,
    ) -> RiskDecision:
        """Evaluate a strict intent or a scalar intent before any order submit."""
        if intent is not None:
            symbol = intent.symbol
            action = intent.action
            confidence = intent.confidence
            # max_risk_bps is converted by callers into a notional in the fill path;
            # accepting an explicit quantity makes the gate independent of strategy risk.
            intent_quantity = getattr(intent, "quantity", None)
            if intent_quantity is not None and price is not None and notional_usd is None:
                notional_usd = float(intent_quantity) * price
        if symbol is None or action is None or confidence is None:
            raise ValueError("symbol, action, and confidence are required")
        if confidence < self.config.confidence_floor:
            return RiskDecision(False, "confidence_below_floor")
        if action in {"HOLD"}:
            return RiskDecision(True, "hold")
        if action not in {"BUY", "SELL", "TRIM", "REDUCE", "CLOSE"}:
            return RiskDecision(False, "unknown_action")
        if not feed_fresh:
            return RiskDecision(False, "feed_stale")
        if spread_bps is None:
            return RiskDecision(False, "invalid_spread")
        if spread_bps > self.config.max_spread_bps:
            return RiskDecision(False, "spread_exceeds_cap")
        if self.halted:
            if not reduce_only:
                return RiskDecision(False, self.halt_reason or "halted")
        if action in {"BUY", "SELL"}:
            if price is None or price <= 0:
                return RiskDecision(False, "invalid_price")
            if notional_usd is None:
                return RiskDecision(False, "notional_required")
            if notional_usd <= 0:
                return RiskDecision(False, "notional_required")
            position = self.positions.get(symbol)
            current_side = position.side if position else None
            if current_side is not None and current_side != action:
                if bar_index is None or bar_index - position.entry_bar < self.config.min_hold_bars:
                    return RiskDecision(False, "min_hold")
                if confidence < self.config.reversal_confidence:
                    return RiskDecision(False, "reversal_confidence")
                if bar_index <= self.last_stop_bar.get(symbol, -10**9) + self.config.post_stop_cooldown_bars:
                    return RiskDecision(False, "post_stop_cooldown")
            if bar_index is not None:
                if bar_index <= self.last_stop_bar.get(symbol, -10**9) + self.config.post_stop_cooldown_bars:
                    return RiskDecision(False, "post_stop_cooldown")
                if position is not None and position.side == action:
                    # Re-entry before the minimum hold is still a new position.
                    if bar_index - position.entry_bar < self.config.min_hold_bars:
                        return RiskDecision(False, "min_hold")
            if self.open_position_count() >= self.config.max_concurrent_positions and position is None:
                return RiskDecision(False, "max_concurrent_positions")
            new_gross = self.gross_exposure() + notional_usd
            if new_gross > self.config.max_gross_exposure_usd:
                return RiskDecision(False, "max_gross_exposure")
            new_net = self.net_exposure() + (notional_usd if action == "BUY" else -notional_usd)
            if abs(new_net) > self.config.max_net_exposure_usd:
                return RiskDecision(False, "max_net_exposure")
            if notional_usd > self.equity_usd * self.config.max_leverage:
                return RiskDecision(False, "max_leverage")
            if (self.gross_exposure() + notional_usd) > self.equity_usd * self.config.max_leverage:
                return RiskDecision(False, "max_leverage")
        else:
            # TRIM/REDUCE/CLOSE are reduce-only when the gate allows them.
            if self.positions.get(symbol) is None:
                return RiskDecision(False, "no_position")
        return RiskDecision(True, "ok", self.gross_exposure(), 1.0)


def volatility_target_notional(
    price: float,
    atr: float,
    equity_usd: float,
    *,
    volatility_target_pct: float = 1.0,
    max_leverage: float = 2.0,
) -> float:
    """Quote notional whose expected 1-bar return equals the volatility target.

    ATR/price is one-bar volatility. Zero/negative ATR means no risk-sized size.
    """
    if price <= 0 or atr <= 0 or equity_usd <= 0:
        raise ValueError("price, atr, and equity must be positive")
    if volatility_target_pct <= 0 or max_leverage <= 0:
        raise ValueError("volatility target and max leverage must be positive")
    target_return = volatility_target_pct / 100.0
    bar_volatility = atr / price
    notional = equity_usd * target_return / bar_volatility
    return min(notional, equity_usd * max_leverage)


def sized_quantity(
    price: float,
    atr: float,
    equity_usd: float,
    spec,
    *,
    volatility_target_pct: float = 1.0,
    max_leverage: float = 2.0,
) -> float:
    """Volatility-target size, with a minimum-notional fallback.

    Small accounts can produce a volatility-target quantity below the exchange
    minimum. Raise the size to the instrument minimum when the account can
    fund it; otherwise return zero so the pipeline rejects cleanly instead of
    repeatedly reporting below_min_notional.
    """
    if price <= 0 or atr <= 0 or equity_usd <= 0:
        return 0.0
    from instruments import InstrumentSpec, MarketType

    if not isinstance(spec, InstrumentSpec):
        raise TypeError("spec must be an InstrumentSpec")
    min_notional = spec.min_notional / spec.contract_size
    cap = equity_usd * max_leverage
    if spec.market_type == MarketType.SPOT:
        # Spot is cash-backed; never let a leverage setting create a short/negative cash balance.
        cap = equity_usd
    if min_notional > cap:
        return 0.0
    notional = volatility_target_notional(
        price, atr, equity_usd,
        volatility_target_pct=volatility_target_pct,
        max_leverage=max_leverage,
    )
    if notional < min_notional:
        notional = min_notional
    quantity = spec.quantize_quantity(notional / price)
    if spec.quantize_price(price) * quantity * spec.contract_size < spec.min_notional:
        raw_min = spec.min_notional / (price * spec.contract_size)
        quantity = math.ceil(raw_min / spec.lot_size) * spec.lot_size
        quantity = spec.quantize_quantity(quantity)
    if quantity <= 0:
        return 0.0
    if spec.quantize_price(price) * quantity * spec.contract_size < spec.min_notional:
        return 0.0
    return quantity


def correlation_adjusted_exposure(
    candidate_notional: float,
    active_exposures: dict[str, float],
    correlation_to_candidate: dict[str, float],
    *,
    limit: float = 0.70,
) -> float:
    """Cap a new correlated cluster instead of treating symbols as independent."""
    if candidate_notional <= 0:
        return 0.0
    weighted = sum(
        abs(exposure) * max(0.0, abs(correlation_to_candidate.get(symbol, 0.0)))
        for symbol, exposure in active_exposures.items()
    )
    budget = limit * max(candidate_notional, sum(abs(value) for value in active_exposures.values()))
    if weighted >= budget:
        return 0.0
    return min(candidate_notional, candidate_notional * (1.0 - weighted / budget))
