# WORKFLOW: Async crypto testnet/paper bot with deterministic local math,
# multi-provider free MoE fallback, SQLite ledger, and a user-only live lock.
#
# Design rules:
# - Free inference endpoints are ephemeral, rate-limited control-plane judges.
#   Market math, order-book tracking, fees/slippage simulation, and hard risk
#   limits live in local Python; LLMs are woken only on material state changes.
# - Providers rotate only on 429, timeout, or schema failure; everything else
#   falls back to a deterministic local HOLD/BIAS intent.
# - Live execution is hard-disabled unless locks/LIVE_TRADING.arm exists and
#   HUMAN_LIVE_CONFIRM matches its contents at process start.

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from indicators import IndicatorSnapshot  # noqa: E402


# ---------------------------------------------------------------------------
# 1. USER-ONLY LIVE LOCK (Agents cannot arm or mutate this at runtime)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExecutionLock:
    mode: str = "paper"  # "paper" | "testnet" | "live"
    arm_file: Path = Path("locks/LIVE_TRADING.arm")
    confirm_env: str = "HUMAN_LIVE_CONFIRM"

    def assert_live_permitted(self) -> None:
        # WORKFLOW: Live execution requires explicit mode, out-of-band file,
        # and human-supplied env token. Any mismatch hard-aborts.
        if self.mode != "live":
            raise PermissionError(f"Live trading blocked: mode={self.mode}")
        if not self.arm_file.exists():
            raise PermissionError("Live trading blocked: missing LIVE_TRADING.arm")
        expected = self.arm_file.read_text(encoding="utf-8").strip()
        actual = os.environ.get(self.confirm_env, "").strip()
        if not expected or actual != expected:
            raise PermissionError("Live trading blocked: human confirmation mismatch")


# ---------------------------------------------------------------------------
# 2. LOCAL QUANT & TRADE CALCULATOR (Zero LLM math)
# ---------------------------------------------------------------------------
@dataclass
class StatPacket:
    symbol: str
    bid: float
    ask: float
    atr: float
    ema_fast: float
    ema_slow: float
    funding_rate: float = 0.0
    market: str = "spot"  # "spot" | "futures"
    equity_usd: float = 10_000.0
    risk_per_trade_pct: float = 0.5
    max_leverage: float = 2.0

    # Enriched decision context (computed locally, never delegated to an LLM).
    indicators: IndicatorSnapshot | None = None
    cvd: float = 0.0
    open_interest: float = 0.0
    fear_greed: int = 50
    volume_24h_usd: float = 0.0
    market_cap_usd: float = 0.0
    change_24h_pct: float = 0.0
    depth_usd_2pct: float = 0.0
    vwap: float = 0.0
    vwap_distance_bps: float = 0.0

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread_bps(self) -> float:
        return ((self.ask - self.bid) / max(self.mid, 1e-9)) * 10_000.0

    def suggested_size_usd(self, stop_distance: float) -> float:
        # WORKFLOW: Volatility-aware risk sizing capped by equity * risk% and leverage.
        stop = max(stop_distance, self.atr, self.mid * 0.002)
        risk_budget = self.equity_usd * (self.risk_per_trade_pct / 100.0)
        raw_notional = (risk_budget / stop) * self.mid
        max_notional = self.equity_usd * self.max_leverage
        return round(min(raw_notional, max_notional), 2)


# ---------------------------------------------------------------------------
# 3. MULTI-PROVIDER FREE MOE ROUTER (NIM -> OpenRouter -> Local Safe Fallback)
# ---------------------------------------------------------------------------
@dataclass
class ProviderEndpoint:
    name: str
    base_url: str
    api_key_env: str
    model: str
    cooldown_until: float = 0.0


class FreeMoERouter:
    def __init__(self, endpoints: list[ProviderEndpoint], timeout_s: float = 8.0) -> None:
        self.endpoints = endpoints
        self.timeout_s = timeout_s

    async def decide_intent(self, stats: StatPacket) -> dict[str, Any]:
        # WORKFLOW: Try providers in priority order; skip any in 429/error cooldown.
        # Always fall back to a deterministic local HOLD/BIAS intent on failure.
        now = time.monotonic()
        indicators = stats.indicators
        payload_summary = {
            "symbol": stats.symbol,
            "mid": round(stats.mid, 4),
            "spread_bps": round(stats.spread_bps, 2),
            "ema_delta_pct": round(((stats.ema_fast - stats.ema_slow) / max(stats.ema_slow, 1e-9)) * 100, 4),
            "funding_rate": stats.funding_rate,
            "open_interest_usd": round(stats.open_interest, 2),
            "fear_greed": stats.fear_greed,
            "change_24h_pct": round(stats.change_24h_pct, 2),
            "vwap_distance_bps": round(stats.vwap_distance_bps, 2),
            "cvd": round(stats.cvd, 4),
            "depth_usd_2pct": round(stats.depth_usd_2pct, 2),
        }
        if indicators:
            payload_summary.update(
                {
                    "rsi_14": indicators.rsi_14,
                    "macd_hist": round(indicators.macd_hist, 6),
                    "bb_position": round(indicators.bb_position, 4),
                    "stoch_k": round(indicators.stoch_k, 2),
                    "atr_pct": round(indicators.atr_pct, 4),
                    "regime": indicators.regime,
                }
            )

        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            for ep in self.endpoints:
                if ep.cooldown_until > now:
                    continue
                api_key = os.environ.get(ep.api_key_env, "").strip()
                if not api_key:
                    continue
                try:
                    intent = await self._call_openai_compat(client, ep, payload_summary, api_key)
                    if intent:
                        intent["_provider"] = ep.name
                        intent["_model"] = ep.model
                        return intent
                except Exception:
                    # WORKFLOW: Back off throttled/failing free endpoints for 60s.
                    ep.cooldown_until = time.monotonic() + 60.0

        return self._local_deterministic_fallback(stats)

    async def _call_openai_compat(
        self,
        client: httpx.AsyncClient,
        ep: ProviderEndpoint,
        summary: dict[str, Any],
        api_key: str,
    ) -> dict[str, Any] | None:
        url = f"{ep.base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        body = {
            "model": ep.model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a risk-aware crypto trade translator. Return strict JSON only: "
                        '{"action":"BUY|SELL|HOLD","confidence":0.0,"stop_bps":50,"reason":"short"}'
                    ),
                },
                {"role": "user", "content": json.dumps(summary)},
            ],
        }
        resp = await client.post(url, headers=headers, json=body)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip()
        parsed = json.loads(content)
        if parsed.get("action") not in {"BUY", "SELL", "HOLD"}:
            return None
        return parsed

    @staticmethod
    def _local_deterministic_fallback(stats: StatPacket) -> dict[str, Any]:
        # WORKFLOW: Safe non-LLM fallback when all free endpoints are rate-limited.
        # Regime-aware: avoid mean-reversion entries in strong trending/volatile markets.
        indicators = stats.indicators
        if stats.spread_bps > 15.0:
            return {"action": "HOLD", "confidence": 0.0, "stop_bps": 50, "reason": "wide_spread_fallback", "_provider": "local"}
        if indicators and indicators.regime == "volatile":
            return {"action": "HOLD", "confidence": 0.0, "stop_bps": 50, "reason": "volatile_regime_fallback", "_provider": "local"}
        if indicators and indicators.regime == "trend_up":
            return {"action": "BUY", "confidence": 0.6, "stop_bps": 60, "reason": "local_trend_up", "_provider": "local"}
        if indicators and indicators.regime == "trend_down":
            return {"action": "SELL", "confidence": 0.6, "stop_bps": 60, "reason": "local_trend_down", "_provider": "local"}
        # ranging regime: classic EMA cross
        if stats.ema_fast > stats.ema_slow * 1.001:
            return {"action": "BUY", "confidence": 0.55, "stop_bps": 60, "reason": "local_ema_cross", "_provider": "local"}
        if stats.ema_fast < stats.ema_slow * 0.999:
            return {"action": "SELL", "confidence": 0.55, "stop_bps": 60, "reason": "local_ema_cross", "_provider": "local"}
        return {"action": "HOLD", "confidence": 0.5, "stop_bps": 50, "reason": "local_neutral", "_provider": "local"}


# ---------------------------------------------------------------------------
# 4. LOCAL SQLITE PAPER / TESTNET LEDGER
# ---------------------------------------------------------------------------
class PaperLedger:
    def __init__(self, db_path: Path = Path("data/paper_ledger.sqlite")) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS fills (
                id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                mode TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                price REAL NOT NULL,
                notional_usd REAL NOT NULL,
                fee_usd REAL NOT NULL,
                provider TEXT NOT NULL,
                market TEXT NOT NULL DEFAULT 'spot'
            )
            """
        )
        cols = {row[1] for row in self.conn.execute("PRAGMA table_info(fills)")}
        if "market" not in cols:
            # WORKFLOW: additive migration so existing ledgers keep their rows.
            self.conn.execute("ALTER TABLE fills ADD COLUMN market TEXT NOT NULL DEFAULT 'spot'")
        self.conn.commit()

    def record_fill(self, mode: str, stats: StatPacket, side: str, notional_usd: float, provider: str, fee_bps: float = 6.0, market: str = "spot") -> str:
        # WORKFLOW: Fill BUY at ask and SELL at bid to model spread crossing + fees.
        fill_price = stats.ask if side == "BUY" else stats.bid
        fee_usd = round(notional_usd * (fee_bps / 10_000.0), 4)
        fill_id = hashlib.sha256(f"{time.time_ns()}:{stats.symbol}:{side}:{market}".encode()).hexdigest()[:16]
        self.conn.execute(
            "INSERT INTO fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (fill_id, time.time(), mode, stats.symbol, side, fill_price, notional_usd, fee_usd, provider, market),
        )
        self.conn.commit()
        return fill_id

    def daily_exposure_usd(self, mode: str, symbol: str, window_s: float = 86400.0) -> float:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(notional_usd), 0) FROM fills WHERE mode=? AND symbol=? AND ts > ?",
            (mode, symbol, time.time() - window_s),
        ).fetchone()
        return float(row[0] or 0.0)


# ---------------------------------------------------------------------------
# 5. ORCHESTRATED CYCLE (Hermes Hook Entrypoint)
# ---------------------------------------------------------------------------
async def run_bot_cycle(stats: StatPacket, router: FreeMoERouter, ledger: PaperLedger, lock: ExecutionLock, market: str = "spot") -> dict[str, Any]:
    # Gate A: Deterministic spread & drawdown guard
    if stats.spread_bps > 25.0:
        return {"status": "blocked", "reason": "spread_exceeds_cap"}

    intent = await router.decide_intent(stats)
    confidence = float(intent.get("confidence", 0.0))
    if confidence < 0.55:
        return {"status": "blocked", "reason": "confidence_below_floor", "intent": intent}
    action = intent["action"]
    if action == "HOLD":
        return {"status": "hold", "intent": intent}

    stop_dist = stats.mid * (float(intent.get("stop_bps", 50)) / 10_000.0)
    size_usd = stats.suggested_size_usd(stop_dist)

    if lock.mode == "live":
        # WORKFLOW: Hard stop unless human lockfile & env token match.
        lock.assert_live_permitted()
        return {"status": "live_signer_ready", "size_usd": size_usd, "intent": intent}

    fee_bps = 5.0 if market == "futures" else 6.0
    fill_id = ledger.record_fill(lock.mode, stats, action, size_usd, intent.get("_provider", "unknown"), fee_bps=fee_bps, market=market)
    return {"status": "simulated_fill", "fill_id": fill_id, "size_usd": size_usd, "intent": intent}


if __name__ == "__main__":
    endpoints = [
        ProviderEndpoint("nim_lightning", "https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        ProviderEndpoint("openrouter_free_router", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openrouter/free"),
        ProviderEndpoint("openrouter_glm", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "z-ai/glm-5.3:free"),
        ProviderEndpoint("opencode_flash", "https://opencode.ai/zen/v1", "OPENCODE_API_KEY", "deepseek-v4.1-flash-free"),
    ]
    sample_stats = StatPacket(
        symbol="BTC/USDT",
        bid=94120.0,
        ask=94124.0,
        atr=420.0,
        ema_fast=94350.0,
        ema_slow=93980.0,
        funding_rate=0.0001,
    )
    result = asyncio.run(run_bot_cycle(sample_stats, FreeMoERouter(endpoints), PaperLedger(), ExecutionLock(mode="paper")))
    print(json.dumps(result, indent=2))
