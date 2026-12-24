"""Deterministic local mixture-of-experts agent for paper bot decisions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from automation import MarketAnalysis, MarketObservation


@dataclass(frozen=True)
class MoEDecision:
    action: str
    confidence: float
    experts: dict[str, float]
    rationale: str


class MoEAgent:
    """Weighted local experts; no network call and no fake provider data."""

    def __init__(self, confidence_floor: float = 0.55) -> None:
        self.confidence_floor = confidence_floor
        self.last: MoEDecision | None = None

    def decide(self, observation: MarketObservation, analysis: MarketAnalysis) -> MoEDecision:
        experts: dict[str, float] = {}
        # Trend
        experts["trend"] = 1.0 if observation.ema_fast >= observation.ema_slow else -1.0
        # RSI mean-reversion edges
        if observation.rsi <= 30:
            experts["rsi"] = 1.0
        elif observation.rsi >= 70:
            experts["rsi"] = -1.0
        else:
            experts["rsi"] = 0.0
        # Funding crowdedness: positive z favors shorts, negative favors longs
        if observation.funding_z >= 2:
            experts["funding"] = -1.0
        elif observation.funding_z <= -2:
            experts["funding"] = 1.0
        else:
            experts["funding"] = 0.0
        # Order-flow / book imbalance
        experts["obi"] = (
            1.0 if observation.book_imbalance >= 0.6
            else -1.0 if observation.book_imbalance <= 0.4
            else 0.0
        )
        # OI confirmation
        if analysis.oi_signal == "confirmed_long_breakout":
            experts["oi"] = 1.0
        elif analysis.oi_signal == "confirmed_short_breakout":
            experts["oi"] = -1.0
        elif analysis.oi_signal.startswith("weak_"):
            experts["oi"] = -1.0 if observation.price > observation.previous_price else 1.0
        else:
            experts["oi"] = 0.0

        weights = {"trend": 1.0, "rsi": 1.0, "funding": 1.0, "obi": 1.0, "oi": 1.0}
        score = sum(weights[name] * value for name, value in experts.items())
        total_weight = sum(weights.values())
        raw = score / total_weight
        # Mild scaling; HOLD below the floor prevents low-information noise.
        confidence = max(0.0, min(1.0, abs(raw)))
        action = "HOLD"
        if confidence >= self.confidence_floor:
            action = "BUY" if raw > 0 else "SELL"
        decision = MoEDecision(
            action=action,
            confidence=round(confidence, 6),
            experts={key: round(value, 6) for key, value in experts.items()},
            rationale=(
                f"weighted local experts raw={raw:+.2f}; "
                f"trend={experts['trend']:+.0f} rsi={experts['rsi']:+.0f} "
                f"funding={experts['funding']:+.0f} obi={experts['obi']:+.0f} "
                f"oi={experts['oi']:+.0f}"
            ),
        )
        self.last = decision
        return decision

    def status(self) -> dict[str, Any]:
        return {
            "mode": "local_deterministic",
            "status": "ready" if self.last is not None else "warming_up",
            "provider": "local",
            "confidence_floor": self.confidence_floor,
            "last_action": self.last.action if self.last else None,
            "last_confidence": self.last.confidence if self.last else 0.0,
            "last_rationale": self.last.rationale if self.last else None,
            "experts": self.last.experts if self.last else {},
        }


def moe_status_from_decision(decision: MoEDecision | None) -> dict[str, Any]:
    if decision is None:
        return {"mode": "local_deterministic", "status": "warming_up", "last_action": None}
    return {
        "mode": "local_deterministic",
        "status": "ready",
        "provider": "local",
        "last_action": decision.action,
        "last_confidence": decision.confidence,
        "last_rationale": decision.rationale,
        "experts": decision.experts,
    }
