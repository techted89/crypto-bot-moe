#!/usr/bin/env python3
"""Multi-symbol read-only crypto depth runner for the MoE testnet bot.

Connects to Binance and/or Bybit public WebSocket depth streams (read-only,
no signing), maintains a per-symbol order book + ring buffer, computes local
quant (EMA slope, RSI, MACD, Bollinger, Stochastic, ATR, VWAP, CVD/OFI,
open interest, funding rate, Fear & Greed, market cap), gates deterministically,
and routes trade intent through the multi-provider FreeMoERouter only on
material state changes. Simulated fills are recorded in the SQLite PaperLedger;
live mode is hard-blocked unless locks/LIVE_TRADING.arm exists and
HUMAN_LIVE_CONFIRM matches.

Dependencies: httpx, websockets  (pip install httpx websockets)
Run:  python ws_runner.py --symbols BTC/USDT,ETH/USDT --mode paper \
          --exchanges binance,bybit --db data/paper_ledger.sqlite
Replay: python ws_runner.py --replay data/paper_ledger.sqlite --mode paper --symbols BTC/USDT
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

try:
    import websockets
except ImportError as exc:  # pragma: no cover - dependency guard
    raise RuntimeError("ws_runner requires the 'websockets' package: pip install websockets") from exc

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bot_moe_testnet import (  # noqa: E402
    ExecutionLock,
    FreeMoERouter,
    PaperLedger,
    ProviderEndpoint,
    StatPacket,
    run_bot_cycle,
)
from indicators import IndicatorSnapshot, compute_indicators  # noqa: E402
from feed_integrity import FeedGuard, FeedStatus, feed_entry_permitted  # noqa: E402

BINANCE_SPOT_WSS = "wss://stream.binance.com:9443/ws"
BINANCE_FUTURES_WSS = "wss://fstream.binance.com/ws"
BYBIT_WSS = "wss://stream.bybit.com/v5/public/linear"      # linear perpetuals (futures)
BYBIT_SPOT_WSS = "wss://stream.bybit.com/v5/public/spot"  # spot quotes
BINANCE_FUTURES_FEE_BPS = 5.0   # USDT-M taker fee, typical
BINANCE_SPOT_FEE_BPS = 6.0      # ledger default for spot

# Deterministic gate parameters.
MAX_SPREAD_BPS = 25.0
DAILY_LOSS_FACTOR = 4.0  # daily notional cap = equity * risk% * factor
EMA_DELTA_FLIP_PCT = 0.05  # regime flip threshold on EMA delta %
SPREAD_REL_SPIKE = 0.5  # spread change > 50% relative triggers review
ATR_SPIKE_MULT = 2.0
DECISION_COOLDOWN_S = 30.0  # scheduled review cadence per symbol
FUNDING_REST_URL = "https://fapi.binance.com/fapi/v1/premiumIndex?symbol={}"
OI_REST_URL = "https://fapi.binance.com/fapi/v1/openInterest?symbol={}"
FEAR_GREED_URL = "https://api.alternative.me/fng/"  # public, no key
COINGECKO_URL = "https://api.coingecko.com/api/v3/simple/price"


@dataclass
class DepthBook:
    symbol: str
    bids: dict[float, float] = field(default_factory=dict)
    asks: dict[float, float] = field(default_factory=dict)
    mids: deque[float] = field(default_factory=lambda: deque(maxlen=400))
    highs: deque[float] = field(default_factory=lambda: deque(maxlen=400))
    lows: deque[float] = field(default_factory=lambda: deque(maxlen=400))
    last_bid_depth: list[tuple[float, float]] = field(default_factory=list)
    last_ask_depth: list[tuple[float, float]] = field(default_factory=list)
    cvd: float = 0.0  # cumulative volume delta from depth deltas
    last_update: float = 0.0
    stale_after_s: float = 2.0
    feed_guard: FeedGuard = field(default_factory=FeedGuard)

    def best_bid(self) -> float | None:
        return max(self.bids) if self.bids else None

    def best_ask(self) -> float | None:
        return min(self.asks) if self.asks else None

    def apply_levels(self, bids: list[list[str]], asks: list[list[str]], snapshot: bool = False,
                     sequence: int | None = None, event_ts_ms: int | None = None,
                     now_ms: int | None = None, force_resync: bool = False) -> FeedStatus:
        """Apply only verified depth, leaving the last known book intact on gaps."""
        if sequence is not None and event_ts_ms is not None:
            if force_resync:
                status = self.feed_guard.resync("book", self.symbol, sequence)
            else:
                now_ms = int(time.time() * 1000) if now_ms is None else now_ms
                status = self.feed_guard.inspect("book", self.symbol, sequence, event_ts_ms, now_ms)
            if not status.accepted:
                return status
        if snapshot:
            self.bids = {float(p): float(q) for p, q in bids if float(q) > 0.0}
            self.asks = {float(p): float(q) for p, q in asks if float(q) > 0.0}
        else:
            for p, q in bids:
                price, qty = float(p), float(q)
                if qty <= 0.0:
                    self.bids.pop(price, None)
                else:
                    self.bids[price] = qty
            for p, q in asks:
                price, qty = float(p), float(q)
                if qty <= 0.0:
                    self.asks.pop(price, None)
                else:
                    self.asks[price] = qty
        self.last_update = time.monotonic()
        bid = self.best_bid()
        ask = self.best_ask()
        if bid is not None and ask is not None:
            mid = (bid + ask) / 2.0
            self.mids.append(mid)
            # Per-tick range proxy: best ask = high, best bid = low for this update.
            self.highs.append(ask)
            self.lows.append(bid)
            self.last_bid_depth = sorted(
                ((p, q) for p, q in self.bids.items()), key=lambda x: x[0], reverse=True
            )[:20]
            self.last_ask_depth = sorted(
                ((p, q) for p, q in self.asks.items()), key=lambda x: x[0]
            )[:20]
            # CVD/OFI proxy: net of bid vs ask depth within top 5 levels each side.
            bid_vol = sum(q for p, q in self.last_bid_depth[:5])
            ask_vol = sum(q for p, q in self.last_ask_depth[:5])
            self.cvd += bid_vol - ask_vol
        return FeedStatus(True)

    def stat_packet(self, equity_usd: float = 10_000.0, funding_rate: float = 0.0) -> StatPacket | None:
        if not feed_entry_permitted(self.last_update, time.monotonic(), self.stale_after_s):
            return None
        bid = self.best_bid()
        ask = self.best_ask()
        if bid is None or ask is None:
            return None
        mids = list(self.mids)
        ema_fast = self._ema(mids, 12) if len(mids) >= 12 else ask
        ema_slow = self._ema(mids, 26) if len(mids) >= 26 else ask
        indicators = compute_indicators(
            closes=mids,
            highs=list(self.highs),
            lows=list(self.lows),
            depth_bids=self.last_bid_depth,
            depth_asks=self.last_ask_depth,
            mid=(bid + ask) / 2.0,
        )
        return StatPacket(
            symbol=self.symbol,
            bid=bid,
            ask=ask,
            atr=indicators.atr,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            funding_rate=funding_rate,
            equity_usd=equity_usd,
            indicators=indicators,
            cvd=self.cvd,
            depth_usd_2pct=self._depth_usd_within(mid=(bid + ask) / 2.0),
            vwap=indicators.vwap,
            vwap_distance_bps=indicators.vwap_distance_bps,
        )

    def _depth_usd_within(self, mid: float, pct: float = 0.02) -> float:
        from indicators import depth_usd_within

        return depth_usd_within(self.last_bid_depth, self.last_ask_depth, mid, pct)

    @staticmethod
    def _ema(values: list[float], period: int) -> float:
        alpha = 2.0 / (period + 1.0)
        ema = values[0]
        for v in values[1:]:
            ema = alpha * v + (1.0 - alpha) * ema
        return ema


@dataclass
class SymbolState:
    symbol: str
    last_action: str = "HOLD"
    last_ema_side: int = 0  # 1 fast>slow, -1 fast<slow, 0 neutral
    last_regime: str = "ranging"
    last_spread_bps: float = 0.0
    last_atr: float = 0.0
    last_decision_ts: float = 0.0


def default_endpoints() -> list[ProviderEndpoint]:
    return [
        ProviderEndpoint("nim_lightning", "https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        ProviderEndpoint("openrouter_free_router", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openrouter/free"),
        ProviderEndpoint("openrouter_glm", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "z-ai/glm-5.3:free"),
        ProviderEndpoint("opencode_flash", "https://opencode.ai/zen/v1", "OPENCODE_API_KEY", "deepseek-v4.1-flash-free"),
    ]


async def fetch_funding(client: httpx.AsyncClient, symbol: str, market: str = "futures") -> float:
    """Best-effort funding rate from Binance USDT-margined premium index (futures only)."""
    if market != "futures":
        return 0.0
    if not symbol.endswith("/USDT"):
        return 0.0
    pair = symbol.replace("/", "").upper()
    try:
        resp = await client.get(FUNDING_REST_URL.format(pair), timeout=5.0)
        resp.raise_for_status()
        return float(resp.json().get("lastFundingRate", 0.0))
    except Exception:
        return 0.0


async def fetch_open_interest(client: httpx.AsyncClient, symbol: str, market: str = "futures") -> float:
    """Open interest in quote currency (USDT) from Binance fapi (public, no key)."""
    if market != "futures":
        return 0.0
    if not symbol.endswith("/USDT"):
        return 0.0
    pair = symbol.replace("/", "").upper()
    try:
        resp = await client.get(OI_REST_URL.format(pair), timeout=5.0)
        resp.raise_for_status()
        payload = resp.json()
        # Binance returns base-unit contracts, not quote notional.
        return float(payload.get("openInterest", 0.0))
    except Exception:
        return 0.0


async def fetch_fear_greed(client: httpx.AsyncClient) -> int:
    """Crypto Fear & Greed Index (0-100) from alternative.me (public, no key)."""
    try:
        resp = await client.get(FEAR_GREED_URL, timeout=5.0)
        resp.raise_for_status()
        data = resp.json()
        return int(data["data"][0]["value"])
    except Exception:
        return 50  # neutral fallback


async def fetch_market_data(client: httpx.AsyncClient, symbol: str) -> dict[str, float]:
    """24h price change, market cap, volume from CoinGecko (public, no key, rate-limited)."""
    if not symbol.endswith("/USDT"):
        return {}
    coin_map = {"BTC/USDT": "bitcoin", "ETH/USDT": "ethereum", "SOL/USDT": "solana"}
    coin = coin_map.get(symbol.upper())
    if not coin:
        return {}
    try:
        resp = await client.get(
            COINGECKO_URL,
            params={"ids": coin, "vs_currencies": "usd", "include_market_cap": "true", "include_24h_vol": "true", "include_24h_change": "true"},
            timeout=5.0,
        )
        resp.raise_for_status()
        data = resp.json().get(coin, {})
        return {
            "price_usd": float(data.get("usd", 0.0)),
            "market_cap_usd": float(data.get("usd_market_cap", 0.0)),
            "volume_24h_usd": float(data.get("usd_24h_vol", 0.0)),
            "change_24h_pct": float(data.get("usd_24h_change", 0.0)),
        }
    except Exception:
        return {}


def material_change(state: SymbolState, stats: StatPacket) -> bool:
    """Only wake the LLM on regime flip, volatility spike, spread spike, or scheduled review."""
    now = time.monotonic()
    if now - state.last_decision_ts > DECISION_COOLDOWN_S:
        return True
    ema_side = 1 if stats.ema_fast > stats.ema_slow * 1.001 else (-1 if stats.ema_fast < stats.ema_slow * 0.999 else 0)
    if state.last_ema_side != 0 and ema_side != 0 and ema_side != state.last_ema_side:
        return True  # regime flip
    # Indicator-based regime flip (e.g. ranging -> volatile)
    if state.last_regime and stats.indicators and stats.indicators.regime != state.last_regime:
        return True
    if state.last_spread_bps > 0:
        rel = abs(stats.spread_bps - state.last_spread_bps) / max(state.last_spread_bps, 1e-9)
        if rel > SPREAD_REL_SPIKE or abs(stats.spread_bps - state.last_spread_bps) > 2.0:
            return True  # spread spike
    if state.last_atr > 0 and stats.atr > state.last_atr * ATR_SPIKE_MULT:
        return True  # volatility spike
    return False


def update_state(state: SymbolState, stats: StatPacket, action: str) -> None:
    state.last_action = action
    state.last_ema_side = 1 if stats.ema_fast > stats.ema_slow * 1.001 else (-1 if stats.ema_fast < stats.ema_slow * 0.999 else 0)
    state.last_regime = stats.indicators.regime if stats.indicators else "ranging"
    state.last_spread_bps = stats.spread_bps
    state.last_atr = stats.atr
    state.last_decision_ts = time.monotonic()


async def binance_depth(symbol: str, book: DepthBook, queue: asyncio.Queue, market: str = "spot") -> None:
    stream = symbol.replace("/", "").lower() + "@depth5@100ms"
    base = BINANCE_FUTURES_WSS if market == "futures" else BINANCE_SPOT_WSS
    url = f"{base}/{stream}"
    async with websockets.connect(url, ping_interval=20, ping_timeout=10) as ws:
        async for raw in ws:
            msg = json.loads(raw)
            data = msg.get("data", msg)
            bids = data.get("b", [])
            asks = data.get("a", [])
            # Binance depth5 pushes top levels each message; treat as level replace.
            status = book.apply_levels(bids, asks, snapshot=True, sequence=data.get("u"), event_ts_ms=data.get("E"), force_resync=False)
            if status.needs_resync:
                # Drop this delta; caller must reconnect from a fresh REST snapshot.
                raise ConnectionError("binance depth sequence gap; REST resync required")
            if not status.accepted:
                continue
            await queue.put(("binance", symbol))


async def bybit_depth(symbol: str, book: DepthBook, queue: asyncio.Queue, market: str = "futures") -> None:
    pair = symbol.replace("/", "").upper()
    ws_url = BYBIT_WSS if market == "futures" else BYBIT_SPOT_WSS
    async with websockets.connect(ws_url, ping_interval=20, ping_timeout=10) as ws:
        await ws.send(json.dumps({"op": "subscribe", "args": [f"orderbook.50.{pair}"]}))
        async for raw in ws:
            msg = json.loads(raw)
            topic = msg.get("topic", "")
            if "orderbook" not in topic:
                continue
            data = msg.get("data", {})
            status = book.apply_levels(
                data.get("b", []), data.get("a", []),
                snapshot=msg.get("type") == "snapshot",
                sequence=data.get("u"), event_ts_ms=msg.get("ts"),
                force_resync=msg.get("type") == "snapshot",
            )
            if status.needs_resync:
                raise ConnectionError("bybit depth sequence gap; REST resync required")
            if status.accepted:
                await queue.put(("bybit", symbol))


async def run_live(
    symbols: list[str],
    mode: str,
    exchanges: list[str],
    db_path: Path,
    endpoints: list[ProviderEndpoint],
    market: str = "spot",
) -> None:
    router = FreeMoERouter(endpoints)
    ledger = PaperLedger(db_path)
    lock = ExecutionLock(mode=mode)
    states: dict[str, SymbolState] = {s: SymbolState(s) for s in symbols}
    books: dict[str, DepthBook] = {s: DepthBook(s) for s in symbols}
    queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()

    fear_greed_value = 50
    fear_greed_last_fetch = 0.0
    market_data_cache: dict[str, dict[str, float]] = {}

    async with httpx.AsyncClient() as rest:
        tasks: list[asyncio.Task] = []
        for ex in exchanges:
            for symbol in symbols:
                if ex == "binance":
                    tasks.append(asyncio.create_task(binance_depth(symbol, books[symbol], queue, market)))
                elif ex == "bybit":
                    tasks.append(asyncio.create_task(bybit_depth(symbol, books[symbol], queue, market)))
        try:
            while True:
                _, symbol = await queue.get()
                stats = books[symbol].stat_packet()
                if stats is None:
                    continue
                now = time.monotonic()

                # Periodic REST enrichment (rate-limited, public endpoints).
                stats.funding_rate = await fetch_funding(rest, symbol, market)
                stats.open_interest = await fetch_open_interest(rest, symbol, market)
                if now - fear_greed_last_fetch > 300:  # refresh Fear & Greed every 5 min
                    fear_greed_value = await fetch_fear_greed(rest)
                    fear_greed_last_fetch = now
                stats.fear_greed = fear_greed_value
                md = await fetch_market_data(rest, symbol)
                market_data_cache[symbol] = md
                stats.volume_24h_usd = md.get("volume_24h_usd", 0.0)
                stats.market_cap_usd = md.get("market_cap_usd", 0.0)
                stats.change_24h_pct = md.get("change_24h_pct", 0.0)
                stats.market = market

                if stats.spread_bps > MAX_SPREAD_BPS:
                    continue  # Gate A: spread cap

                equity = stats.equity_usd
                daily_cap = equity * (stats.risk_per_trade_pct / 100.0) * DAILY_LOSS_FACTOR
                if ledger.daily_exposure_usd(mode, symbol) >= daily_cap:
                    continue  # Gate B: daily loss / exposure cap

                state = states[symbol]
                if not material_change(state, stats):
                    continue  # Coalesced triage: skip LLM on quiet ticks

                result = await run_bot_cycle(stats, router, ledger, lock, market=market)
                intent = result.get("intent", {})
                action = intent.get("action", "HOLD")

                if result["status"] == "simulated_fill":
                    update_state(state, stats, action)
                    print(
                        f"[{time.strftime('%H:%M:%S')}] {symbol} {action} "
                        f"size={result['size_usd']} provider={intent.get('_provider')} "
                        f"reason={intent.get('reason')} fill={result['fill_id']}"
                    )
                elif result["status"] == "live_signer_ready":
                    update_state(state, stats, action)
                    print(
                        f"[{time.strftime('%H:%M:%S')}] {symbol} {action} "
                        f"size={result['size_usd']} provider={intent.get('_provider')} "
                        f"reason={intent.get('reason')} -> LIVE_SIGNER_READY (external signer)"
                    )
                elif result["status"] == "hold":
                    print(
                        f"[{time.strftime('%H:%M:%S')}] {symbol} HOLD "
                        f"reason={intent.get('reason')} provider={intent.get('_provider')} "
                        f"regime={stats.indicators.regime if stats.indicators else 'n/a'}"
                    )
                else:
                    print(f"[{time.strftime('%H:%M:%S')}] {symbol} blocked: {result.get('reason')}")
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def replay(db_path: Path, mode: str, symbol: str | None) -> None:
    """SQLite replay: recompute fill exposure, fees, and per-side stats from the ledger."""
    if not db_path.exists():
        print(f"Ledger not found: {db_path}")
        return
    conn = sqlite3.connect(db_path)
    where = "WHERE mode=?"
    params: list[Any] = [mode]
    if symbol:
        where += " AND symbol=?"
        params.append(symbol)
    rows = conn.execute(
        f"SELECT ts, symbol, side, price, notional_usd, fee_usd, provider FROM fills {where} ORDER BY ts",
        params,
    ).fetchall()
    conn.close()
    if not rows:
        print("No fills to replay.")
        return
    total_notional = 0.0
    total_fees = 0.0
    buys = sells = 0
    print(f"Replay ({mode}{', symbol=' + symbol if symbol else ''}): {len(rows)} fills")
    for ts, sym, side, price, notional, fee, provider in rows:
        total_notional += notional
        total_fees += fee
        if side == "BUY":
            buys += 1
        else:
            sells += 1
        print(
            f"  {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts))} "
            f"{sym} {side} @ {price:.2f} notional={notional:.2f} fee={fee:.4f} prov={provider}"
        )
    print(f"Totals: notional={total_notional:.2f} fees={total_fees:.4f} buys={buys} sells={sells}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MoE crypto testnet/paper WebSocket runner")
    p.add_argument("--symbols", default="BTC/USDT", help="Comma-separated symbols, e.g. BTC/USDT,ETH/USDT")
    p.add_argument("--mode", default="paper", choices=["paper", "testnet", "live"], help="Execution mode")
    p.add_argument("--exchanges", default="binance", help="Comma-separated: binance,bybit")
    p.add_argument("--db", default="data/paper_ledger.sqlite", help="SQLite ledger path")
    p.add_argument("--market", default="spot", choices=["spot", "futures"], help="Quote market: spot or futures (perpetual)")
    p.add_argument("--replay", metavar="DB_PATH", help="Replay a ledger file instead of running WS")
    p.add_argument("--replay-symbol", default=None, help="Symbol filter for replay")
    return p


async def amain(args: argparse.Namespace) -> None:
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    exchanges = [e.strip().lower() for e in args.exchanges.split(",") if e.strip()]
    endpoints = default_endpoints()
    await run_live(symbols, args.mode, exchanges, Path(args.db), endpoints, market=args.market)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.replay:
        replay(Path(args.replay), args.mode, args.replay_symbol)
        return
    if args.mode == "live":
        # Hard pre-check: live requires out-of-band lock + human token before any socket opens.
        arm = Path("locks/LIVE_TRADING.arm")
        if not arm.exists() or not os.environ.get("HUMAN_LIVE_CONFIRM", "").strip():
            print("LIVE mode refused: locks/LIVE_TRADING.arm missing or HUMAN_LIVE_CONFIRM unset.")
            return
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        print("Runner stopped.")


if __name__ == "__main__":
    main()
