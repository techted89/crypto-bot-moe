"""Strict, versioned contracts shared by market-data and execution components."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


FiniteNonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
FinitePositive = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class StrictModel(BaseModel):
    """Frozen schema that rejects unknown fields and implicit input coercion."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class StatPacketV2(StrictModel):
    """A validated market snapshot with explicit candle ordering metadata."""

    schema_version: Literal["2.0"]
    symbol: str = Field(min_length=1)
    candle_ts: datetime
    timeframe: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    bid: FinitePositive
    ask: FinitePositive
    atr: FiniteNonNegative
    ema_fast: FinitePositive
    ema_slow: FinitePositive
    funding: float = Field(allow_inf_nan=False)
    regime: str = Field(min_length=1)
    features: dict[str, float]

    @field_validator("features")
    @classmethod
    def validate_features(cls, features: dict[str, float]) -> dict[str, float]:
        if any(not math.isfinite(value) for value in features.values()):
            raise ValueError("features must contain only finite numbers")
        return features

    @model_validator(mode="after")
    def validate_market(self) -> "StatPacketV2":
        if self.candle_ts.tzinfo is None or self.candle_ts.utcoffset() != timezone.utc.utcoffset(None):
            raise ValueError("candle_ts must be an explicit UTC datetime")
        if self.ask < self.bid:
            raise ValueError("crossed book: ask must be >= bid")
        return self

    @property
    def mid(self) -> float:
        """Return the bid/ask midpoint."""
        return (self.bid + self.ask) / 2.0

    @property
    def spread_bps(self) -> float:
        """Return quoted spread in basis points of midpoint."""
        return (self.ask - self.bid) / self.mid * 10_000.0


TradeAction = Literal["BUY", "SELL", "HOLD", "TRIM", "REDUCE", "CLOSE"]


class TradeIntent(StrictModel):
    """A bounded, short-lived strategy decision safe to pass to the OMS."""

    schema_version: Literal["1.0"]
    symbol: str = Field(min_length=1)
    strategy_id: str = Field(min_length=1)
    candle_ts: datetime
    action: TradeAction
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    max_risk_bps: FinitePositive
    rationale_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    ttl_ms: int = Field(gt=0)
    idempotency_key: str = Field(min_length=1)
    quantity: FinitePositive | None = None

    @model_validator(mode="after")
    def validate_candle(self) -> "TradeIntent":
        if self.candle_ts.tzinfo is None or self.candle_ts.utcoffset() != timezone.utc.utcoffset(None):
            raise ValueError("candle_ts must be an explicit UTC datetime")
        return self


def make_client_order_id(
    *,
    symbol: str,
    strategy_id: str,
    candle_ts: datetime,
    side: Literal["BUY", "SELL"],
    quantity: float | None = None,
) -> str:
    """Hash order identity into a stable SHA-256 id, without random state.

    ``quantity`` distinguishes resized retries; omitting it is distinct from
    every numeric quantity. ``candle_ts`` must use an explicit UTC offset.
    """
    if candle_ts.tzinfo is None or candle_ts.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("candle_ts must be an explicit UTC datetime")
    if quantity is not None and (not math.isfinite(quantity) or quantity <= 0):
        raise ValueError("quantity must be finite and positive when supplied")
    payload = {
        "symbol": symbol,
        "strategy_id": strategy_id,
        "candle_ts": candle_ts.isoformat(),
        "side": side,
        "quantity": quantity,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
