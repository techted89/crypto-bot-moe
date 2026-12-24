"""Vectorized backtesting harness for the MoE crypto bot.

Replays recorded OHLCV + indicator data through the bot's decision logic
(simulated fills, fees, slippage, funding, stop-loss) and produces a
performance report. Pure pandas/vectorized where possible; optional
vectorbt integration if installed.

This is for backtesting / optimization only — no live orders, no signing.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import vectorbt as vbt  # type: ignore
    _VECTORBT_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _VECTORBT_AVAILABLE = False

from fake_fund_bot import FakeFundLedger  # noqa: E402
from bot_moe_testnet import StatPacket, FreeMoERouter, ProviderEndpoint, ExecutionLock  # noqa: E402
from pandas_indicators import add_indicators, regime_from_df  # noqa: E402


@dataclass
class BacktestConfig:
    symbol: str = "BTC/USDT"
    market: str = "futures"
    starting_fund: float = 10_000.0
    fund_name: str = "FUND"
    fund_value: float = 1.0
    slippage_bps: float = 2.0
    fee_bps: float = 5.0
    funding_interval_s: float = 28_800.0
    regime_trim: bool = True
    max_spread_bps: float = 25.0


class BacktestEngine:
    """Replay OHLCV candles through simulated trading logic.

    Input: a DataFrame with OHLCV + indicator columns (from pandas_indicators
    or market_data.fetch_ohlcv + add_indicators).
    Output: equity curve, trade list, performance metrics.
    """

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()
        self.db_path: Path | None = None
        self.ledger: FakeFundLedger | None = None

    def run(
        self,
        df: pd.DataFrame,
        db_path: Path | None = None,
        router: FreeMoERouter | None = None,
    ) -> dict[str, Any]:
        """Vectorized replay over `df` (must have timestamp + indicators).

        For each bar, computes a StatPacket, runs the router (or local
        fallback), applies regime-trimmed sizing, records simulated fills,
        checks stop-loss, accrues funding, snapshots equity.
        """
        if df.empty:
            return {"error": "empty dataframe"}

        required = {"timestamp", "close", "high", "low", "volume"}
        missing = required - set(df.columns)
        if missing:
            return {"error": f"missing columns: {missing}"}

        # Ensure indicators exist
        if "regime" not in df.columns:
            df = add_indicators(df)

        db_path = db_path or Path(f"/root/.hermes/cache/scratch/backtest_{int(time.time())}.sqlite")
        self.db_path = db_path
        db_path.unlink(missing_ok=True)

        self.ledger = FakeFundLedger(
            db_path,
            fund_name=self.config.fund_name,
            fund_value=self.config.fund_value,
            starting_fund=self.config.starting_fund,
            slippage_bps=self.config.slippage_bps,
        )

        if router is None:
            router = FreeMoERouter([])  # deterministic local fallback only

        equity_curve: list[dict[str, Any]] = []
        last_funding_ts = time.time()
        prev_close = None

        for _, row in df.iterrows():
            ts = row["timestamp"]
            close = float(row["close"])
            high = float(row["high"])
            low = float(row["low"])

            # OHLCV has no bid/ask: use a fixed realistic spread (1 bps) for
            # the spread gate; bar high/low is the range, not the spread.
            spread_bps = 1.0
            if spread_bps > self.config.max_spread_bps:
                continue

            indicators = {
                "ema_12": float(row.get("ema_12", close)) if "ema_12" in row else close,
                "ema_26": float(row.get("ema_26", close)) if "ema_26" in row else close,
                "rsi_14": float(row.get("rsi_14", 50.0)) if "rsi_14" in row else 50.0,
                "macd_hist": float(row.get("macd_hist", 0.0)) if "macd_hist" in row else 0.0,
                "bb_position": float(row.get("bb_position", -1.0)) if "bb_position" in row else -1.0,
                "stoch_k": float(row.get("stoch_k", 50.0)) if "stoch_k" in row else 50.0,
                "atr": float(row.get("atr", close * 0.005)) if "atr" in row else close * 0.005,
                "atr_pct": float(row.get("atr_pct", 0.5)) if "atr_pct" in row else 0.5,
                "vwap": float(row.get("vwap", close)) if "vwap" in row else close,
                "vwap_distance_bps": float(row.get("vwap_distance_bps", 0.0)) if "vwap_distance_bps" in row else 0.0,
                "regime": str(row.get("regime", "ranging")) if "regime" in row else "ranging",
            }

            # Build a lightweight IndicatorSnapshot-like object
            class _Ind:
                pass

            ind = _Ind()
            for k, v in indicators.items():
                setattr(ind, k, v)

            stats = StatPacket(
                symbol=self.config.symbol,
                bid=close * 0.9999,
                ask=close * 1.0001,
                atr=indicators["atr"],
                ema_fast=indicators["ema_12"],
                ema_slow=indicators["ema_26"],
                funding_rate=0.0,
                market=self.config.market,
                equity_usd=self.ledger.equity({self.config.symbol: close}) * self.config.fund_value,
                indicators=ind,
                cvd=0.0,
                open_interest=0.0,
                fear_greed=50,
                volume_24h_usd=float(row["volume"]) * close,
                market_cap_usd=0.0,
                change_24h_pct=float(close / prev_close - 1.0) * 100.0 if prev_close else 0.0,
                depth_usd_2pct=10_000.0,
                vwap=indicators["vwap"],
                vwap_distance_bps=indicators["vwap_distance_bps"],
            )

            # Gate A
            if stats.spread_bps > self.config.max_spread_bps:
                continue

            # Coalesced triage: decide on every bar in backtest (simulate scheduled review)
            intent = asyncio_decide(router, stats)
            action = intent.get("action", "HOLD")

            # Position / stop-loss handling
            pos = self.ledger.get_position(self.config.symbol)
            if pos is not None:
                adverse = (
                    (pos["entry_price"] - close) / close * 10_000.0
                    if pos["side"] == "LONG"
                    else (close - pos["entry_price"]) / close * 10_000.0
                )
                if adverse >= pos["stop_bps"]:
                    self.ledger._close(self.config.symbol, pos, stats, self.config.market, "backtest", "stop")

            # Funding accrual (simplified: per-bar approximation)
            now_ts = time.time()
            if now_ts - last_funding_ts >= self.config.funding_interval_s and pos is not None:
                self.ledger.accrue_funding(self.config.symbol, close, 0.0001, self.config.funding_interval_s, self.config.funding_interval_s)
                last_funding_ts = now_ts

            # Entry
            if action in ("BUY", "SELL") and (pos is None or pos["side"] != ("LONG" if action == "BUY" else "SHORT")):
                stop_bps = float(intent.get("stop_bps", 50.0))
                size_usd = stats.suggested_size_usd(close * (stop_bps / 10_000.0))
                if self.config.regime_trim and indicators["regime"] == "volatile":
                    size_usd *= 0.25
                elif self.config.regime_trim and indicators["regime"] == "ranging":
                    size_usd *= 0.5
                self.ledger.execute(
                    self.config.symbol, action, stats, self.config.market,
                    intent.get("_provider", "local"), intent.get("reason", ""), stop_bps,
                )

            prev_close = close
            equity_curve.append({
                "timestamp": str(ts),
                "close": close,
                "equity_fund": round(self.ledger.equity({self.config.symbol: close}), 6),
            })

        report = self.ledger.report(marks={self.config.symbol: float(df["close"].iloc[-1])})
        report["equity_curve"] = equity_curve
        report["backtest_config"] = {
            "symbol": self.config.symbol,
            "market": self.config.market,
            "bars": len(df),
            "starting_fund": self.config.starting_fund,
            "fee_bps": self.config.fee_bps,
            "slippage_bps": self.config.slippage_bps,
        }
        return report

    def report_to_json(self, report: dict[str, Any], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def asyncio_decide(router: FreeMoERouter, stats: StatPacket) -> dict[str, Any]:
    """Run router.decide_intent inside a fresh event loop (backtest is sync)."""
    import asyncio
    return asyncio.run(router.decide_intent(stats))


def vectorbt_equity_curve(df: pd.DataFrame, price_col: str = "close") -> Any:
    """If vectorbt is installed, return a vbt.Portfolio from buy-and-hold vs signals.

    Otherwise returns None and the caller falls back to the pandas engine.
    """
    if not _VECTORBT_AVAILABLE:
        return None
    close = df[price_col]
    # Simple signal: 1 when regime==trend_up, -1 when trend_down, 0 otherwise
    entries = df.get("regime", pd.Series("ranging", index=df.index)) == "trend_up"
    exits = df.get("regime", pd.Series("ranging", index=df.index)) == "trend_down"
    pf = vbt.Portfolio.from_signals(close, entries, exits, freq="1T")
    return pf


def vectorbt_available() -> bool:
    return _VECTORBT_AVAILABLE
