"""Fail-fast validation of non-secret runtime configuration."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BotSettings(StrictModel):
    mode: Literal["paper", "testnet", "live"] = "paper"
    symbols: list[str] = Field(min_length=1)
    exchanges: list[str] = Field(min_length=1)
    market: Literal["spot", "futures"] = "spot"
    db_path: str
    duration_seconds: float = Field(ge=0)

    @field_validator("symbols")
    @classmethod
    def symbols_are_normalized(cls, values: list[str]) -> list[str]:
        if any(not value.strip() or "/" not in value for value in values):
            raise ValueError("symbols must be non-empty exchange pairs")
        return [value.upper() for value in values]

    @field_validator("exchanges")
    @classmethod
    def exchanges_are_normalized(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("exchanges must not be empty")
        return [value.lower() for value in values]


class FundSettings(StrictModel):
    name: str = Field(min_length=1)
    value_usd: PositiveFloat
    starting_fund: PositiveFloat
    slippage_bps: float = Field(ge=0)
    funding_interval_seconds: float = Field(gt=0)


class RiskSettings(StrictModel):
    max_spread_bps: PositiveFloat = 25.0
    daily_loss_factor: PositiveFloat = 4.0
    risk_per_trade_pct: PositiveFloat = 0.5
    max_leverage: PositiveFloat = 2.0
    decision_cooldown_seconds: float = Field(ge=0, default=30.0)
    spread_rel_spike: PositiveFloat = 0.5
    atr_spike_mult: PositiveFloat = 2.0
    ema_flip_pct: PositiveFloat = 0.05
    confidence_floor: float = Field(ge=0.55, le=1.0, default=0.55)
    min_hold_bars: int = Field(ge=0, default=3)
    post_stop_cooldown_bars: int = Field(ge=0, default=3)
    reversal_confidence: float = Field(ge=0, le=1, default=0.70)
    max_gross_exposure_usd: PositiveFloat = 50_000.0
    max_net_exposure_usd: PositiveFloat = 25_000.0
    max_concurrent_positions: int = Field(ge=1, default=3)
    max_daily_loss_usd: PositiveFloat = 500.0
    max_drawdown_pct: float = Field(gt=0, le=100, default=10.0)
    max_consecutive_losses: int = Field(ge=1, default=5)
    feed_disconnect_seconds: PositiveFloat = 5.0
    volatility_target_pct: PositiveFloat = 1.0


class MoeSettings(StrictModel):
    provider_order: list[str] = Field(min_length=1)
    timeout_seconds: PositiveFloat
    cooldown_seconds: PositiveFloat
    temperature: float = Field(ge=0, le=2)
    parallel_workers: int = Field(ge=2, le=8, default=2)
    hedge_delay_ms: int = Field(ge=0, le=3_000, default=350)
    max_external_concurrency: int = Field(ge=1, default=4)
    volatility_atr_pct: PositiveFloat = 2.0
    calibration_weight_floor: PositiveFloat = 0.1


class AppConfig(StrictModel):
    """Non-secret config. API keys and human live confirmation are forbidden."""

    bot: BotSettings
    fund: FundSettings
    risk: RiskSettings = Field(default_factory=RiskSettings)
    indicators: dict[str, object] = Field(default_factory=dict)
    moe: MoeSettings
    ws: dict[str, str]
    rest: dict[str, str]

    @model_validator(mode="after")
    def validate_reversal_and_bars(self):
        if self.risk.reversal_confidence < self.risk.confidence_floor:
            raise ValueError("reversal_confidence must meet confidence_floor")
        return self


def load_config(path: str | Path) -> AppConfig:
    """Load YAML then validate every operational field at startup."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    return AppConfig.model_validate(raw)
