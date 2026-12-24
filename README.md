# crypto-bot-moe

Async crypto testnet/paper bot with deterministic local math, a multi-provider free Mixture-of-Experts (MoE) inference fallback fabric, SQLite paper ledger, and user-only live-trading arming. Packaged as a Hermes plugin exposing read-only tools only — no live-arming tool is ever in the agent's tool surface.

## Design rules

- Free inference endpoints are **ephemeral, rate-limited control-plane judges**, never the execution loop. Market math, order-book tracking, fees/slippage simulation, and hard risk limits live in local Python.
- LLMs wake only on material state changes (regime flip, volatility spike, spread spike, scheduled review) — never every tick — to stay inside free RPM caps.
- Fallback cascade: **NIM → OpenRouter (`:free` / ordered model list) → OpenCode/Z.ai → deterministic local HOLD/BIAS fallback**. Rotate providers only on 429, timeout, or schema validation failure; back off a failing endpoint ~60s.
- Dual gate: (1) deterministic gate — spread ceiling, daily notional cap; (2) decider gate — structured pass/fail TradeIntent alignment with the local `StatPacket`.
- Fill BUY at ask and SELL at bid to model spread crossing, plus taker/maker fees.
- Live execution is hard-disabled unless `locks/LIVE_TRADING.arm` exists **and** `HUMAN_LIVE_CONFIRM` matches its contents at process start. The agent cannot create, mutate, or read either.

## File tree

```
crypto-bot/
├── bot_moe_testnet.py      # starter package: ExecutionLock, StatPacket, FreeMoERouter,
│                           # PaperLedger, run_bot_cycle
├── ws_runner.py            # multi-symbol read-only WebSocket runner + SQLite replay
├── fake_fund_bot.py        # fully simulated bot: mainnet data + fake fund coin ledger
├── indicators.py           # pure-Python technical indicators + regime classifier
├── market_data.py          # CCXT + pandas market data layer (OHLCV, ticker, OI, funding)
├── pandas_indicators.py    # pandas-ta indicator wrapper (pure-Python fallback)
├── backtest.py             # vectorized backtest engine + optional vectorbt
├── contracts.py            # strict StatPacketV2 / TradeIntent / deterministic order IDs
├── oms.py                  # order lifecycle state machine + fill idempotency
├── risk.py                 # portfolio limits, cooldown/hysteresis, vol targeting
├── execution_sim.py        # L2 walking, queue/limit fills, funding, margin
├── instruments.py          # CCXT metadata, tick/lot quantization, universe registry
├── sizing.py               # fractional Kelly, fee/edge gate, liquidation-distance buffer
├── regime.py               # trend/mean-revert/high-vol/illiquid classifier
├── orders.py               # Decimal TradePlan schema and deterministic client IDs
├── execution_plans.py      # paper simulation for limit/market/post-only/IOC/FOK/stop-limit
├── reconciliation.py       # local-vs-exchange position reconciliation
├── ingest.py               # Decimal MarketTick normalization and sequence gaps
├── real_feed.py              # public CCXT exchange data: OHLCV, L2 book, ticker, funding, OI
├── bot_ledger.py           # SQLite balance, positions, round-trip trades, funding
├── bot_engine.py           # real exchange ingestion -> pipeline -> ledger -> automation
├── bot_cli.py              # CLI: run/status/topup/stop/pause/resume
├── bot_tui.py              # curses dashboard with live status and controls
├── automation.py           # event triggers, cooldown/dedupe, analysis, paper order simulation
├── leverage.py             # tiered maintenance margin and isolated liquidation engine
├── strategies.py           # pure MTF/mean-reversion/squeeze/funding/pairs/TWAP logic
├── features.py             # MTF alignment, funding z, OI/basis/OBI/CVD, ADX
├── validation.py           # purged walk-forward/k-fold and Monte Carlo bootstrap
├── moe_runtime.py          # hedged, calibrated MoE router with HTTP reuse
├── observability.py        # JSON logs, metrics, circuit breakers
├── diagnostics.py          # read-only audit/calibration/overfit reports
├── moe_sidecar.py          # optional localhost inference sidecar
├── moe_daemon.py           # persistent localhost MoE router daemon
├── storage.py              # WAL audit store, packet replay, sealed candidates
├── feed_integrity.py       # sequence-gap, stale-tick, clock-skew guards
├── config_runtime.py       # fail-fast Pydantic configuration
├── runtime_pipeline.py     # strategy→risk→OMS→L2→audit paper pipeline
├── config.yaml             # non-secret configuration
├── data/                   # created at runtime: paper_ledger.sqlite, fake_fund_ledger.sqlite
├── locks/                  # create LIVE_TRADING.arm here only for live mode (human-owned)
├── config/candidates/      # bot_reconfig_propose writes diffs here for human review
├── deploy/                 # systemd unit and deployment notes
├── .github/workflows/      # pinned-dependency CI
└── README.md
```

Hermes plugin (installed separately under `/root/.hermes/plugins/crypto-bot-moe/`):

```
plugin.yaml                 # tool/hook metadata (read-only tools only)
__init__.py                 # register(ctx): imports bot package, registers tools
.hermes-catalog.json        # catalog metadata
```

## Requirements

- Python 3.10+
- `httpx` (MoE router HTTP client)
- `websockets` (Binance/Bybit read-only depth streams)
- `pandas` + `ccxt` (market data layer, `market_data.py`)
- `pandas-ta` (optional — vectorized indicators; falls back to pure Python if unavailable)
- `vectorbt` (optional — backtesting portfolio analytics)

Install:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install httpx websockets pandas ccxt
# Optional (pandas-ta needs numba/scipy; may fail to build on some hosts):
pip install pandas-ta vectorbt   # or skip; pure-Python fallback is used
```

Install from `config.yaml` values by editing the file (non-secret params only).
Never commit API keys or `HUMAN_LIVE_CONFIRM` to `config.yaml` — use environment variables.

## Module overview

| Module | Purpose |
|---|---|
| `bot_moe_testnet.py` | ExecutionLock, StatPacket, FreeMoERouter, PaperLedger, run_bot_cycle |
| `ws_runner.py` | Read-only WebSocket runner + live/paper/testnet modes + SQLite replay |
| `fake_fund_bot.py` | Fully simulated automated bot: mainnet data + fake fund coin ledger + report |
| `indicators.py` | Pure-Python EMA/RSI/MACD/Bollinger/Stochastic/ATR/VWAP + regime classifier |
| `market_data.py` | CCXT + pandas: OHLCV, ticker, order book, open interest, funding rate |
| `pandas_indicators.py` | pandas-ta wrapper with pure-Python fallback |
| `backtest.py` | Vectorized backtest engine + optional vectorbt portfolio analytics |
| `config.yaml` | Non-secret configuration (modes, risk, symbols, endpoints) |

## Market data setup (CCXT + pandas)

`market_data.py` gives a read-only market data layer with no signing:

```python
from market_data import MarketData, MarketDataConfig

cfg = MarketDataConfig(exchange="binance", market="futures", symbols=["BTC/USDT"])
md = MarketData(cfg)
df = await md.fetch_ohlcv("BTC/USDT", timeframe="1m", limit=500)
tk = await md.fetch_ticker("BTC/USDT")
oi = await md.fetch_open_interest("BTC/USDT")
fr = await md.fetch_funding_rate("BTC/USDT")
summary = md.ohlcv_summary("BTC/USDT", "1m")
await md.close()
```

Public endpoints only — no API key required for market data. Keys are optional and only raise rate limits. The Hermes agent never sees exchange secrets.

## Pandas-ta indicators

`pandas_indicators.add_indicators(df)` appends EMA/RSI/MACD/Bollinger/Stochastic/ATR/VWAP + regime to an OHLCV DataFrame. Uses pandas-ta when installed, otherwise falls back to the pure-Python `indicators.py` implementations. `pti.snapshot_from_ohlcv(df, symbol)` produces a StatPacket-compatible dict for the MoE router.

## Backtesting

`backtest.py` replays OHLCV + indicator data through the bot's decision logic (simulated fills, fees, depth-aware slippage, funding, stop-loss) and emits a full ledger report:

```python
from backtest import BacktestEngine, BacktestConfig
import pandas_indicators as pti

df = pti.add_indicators(ohlcv_df)
engine = BacktestEngine(BacktestConfig(symbol="BTC/USDT", market="futures"))
report = engine.run(df)
print(json.dumps({k: report[k] for k in ("trades_closed","win_rate","realized_pnl_fund","max_drawdown","current_equity_fund")}, indent=2))
```

If `vectorbt` is installed, `backtest.vectorbt_equity_curve(df)` produces a `vbt.Portfolio` for buy-and-hold vs. regime-signal comparison.

## Optimization suggestions & additional capabilities

### Predictive power (improve market-fluctuation forecasting)
1. **Multi-timeframe confluence** — compute indicators on 1m, 5m, 15m, 1h and only trade when all agree (e.g. EMA12>EMA26 on all four). Reduces false breakouts.
2. **Funding-rate extremes as contrarian signal** — heavily positive funding (>0.01%) = overleveraged longs, bias toward SELL/hedge; negative = bias toward BUY.
3. **Open-interest divergence** — price up + OI flat/falling = weak breakout (fakeout risk); price up + OI rising = conviction.
4. **Fear & Greed contrarian** — extreme greed (>80) trim long exposure; extreme fear (<20) trim short exposure / look for mean reversion.
5. **VWAP deviation** — mean-revert toward VWAP when price stretches >2% away in ranging regimes.

### Granularity & realism
1. **Order-book microstructure** — CVD/OFI from depth deltas, slippage scaled by order-size-vs-depth (already in `fake_fund_bot.py`), depth-within-±2% liquidity gauge.
2. **Partial fills & maker/taker split** — simulate maker rebates for limit orders, taker fees for market orders.
3. **Funding-timestamp-exact accrual** — accrue funding at the actual 8h funding timestamps rather than elapsed-time approximation.
4. **Stale-book / sequence-gap detection** — skip cycles if depth updates are older than N seconds or WebSocket sequence jumps.
5. **Portfolio-level risk** — aggregate exposure, correlation caps, max concurrent positions, correlation-adjusted position sizing.

### Execution & automation workflow
1. **JSON intent schema validation + confidence threshold** — reject MoE intents that fail schema or confidence < 0.55 before acting.
2. **Config-driven parameters** (`config.yaml`) instead of hardcoded values; env overrides for secrets only.
3. **Persisted positions/equity across restarts** — SQLite already persists; add graceful resume on restart.
4. **Circuit breakers / kill switch** — halt on max daily loss, consecutive losses, or disconnected feed > N seconds.
5. **Backtest/replay from recorded StatPackets** — save every decision to SQLite, replay through `backtest.py` for parameter optimization (grid search on risk%, stop_bps, regime trim).
6. **Monitoring & alerting** — heartbeat, drawdown alerts, fill notifications (logs + optional webhook).

### Agent outsourcing (what agents CAN and CANNOT do)
Agents (via Hermes plugin) may:
- Run `bot_cycle_tick` for a read-only simulation tick (requires a stats dict).
- Run `bot_fund_report` for the final ledger calculation.
- Propose reconfigs via `bot_reconfig_propose` → `config/candidates/` (human applies).
- Research/backtest strategy parameters, write reports, audit the ledger.

Agents must NOT:
- Access exchange API keys or `HUMAN_LIVE_CONFIRM`.
- Create/mutate `locks/LIVE_TRADING.arm` or place live orders (no such tool exists).
- Modify `config.yaml` values that affect live execution directly (use candidates + human review).

## Environment setup

Copy a shell environment file and fill in the keys you have. Absent keys simply skip that provider; the deterministic local fallback always engages.

```bash
# Required by nothing — all optional. Unset keys => provider skipped.
export NVIDIA_API_KEY="nvapi-..."            # integrate.api.nvidia.com/v1
export OPENROUTER_API_KEY="sk-or-..."        # openrouter.ai/api/v1 (:free models)
export OPENCODE_API_KEY="oc-..."             # opencode.ai/zen/v1 (promo/free catalog)

# Live arming — human-supplied only, never committed:
export HUMAN_LIVE_CONFIRM="<contents of locks/LIVE_TRADING.arm>"
```

Recommended provider pinning (Dec 2026 free landscape):

| Provider | Base URL | Env key | Default model | Role |
|---|---|---|---|---|
| NVIDIA NIM | `https://integrate.api.nvidia.com/v1` | `NVIDIA_API_KEY` | `nvidia/nemotron-3.5-lightning-30b-a3b` | Primary router / policy gate |
| OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | `openrouter/free` | Secondary cloud fallback |
| OpenRouter (GLM) | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | `z-ai/glm-5.3:free` | Tertiary reasoning |
| OpenCode | `https://opencode.ai/zen/v1` | `OPENCODE_API_KEY` | `deepseek-v4.1-flash-free` | Fast agentic fallback |

`openrouter/free` and `:free` model IDs rotate and expire. Run a startup probe against `/models` before pinning; expired IDs hit 429 and are cooldown-backed off for 60s automatically.

Nous Research / unorouter / acree: no verified always-on public free endpoint confirmed. Keep as disabled slots — do not hardcode a base URL or key.

## Quick start (paper mode, no network keys required)

Compile-check:

```bash
python3 -m py_compile bot_moe_testnet.py ws_runner.py
```

Smoke test with no API keys set (verifies remote endpoints are skipped and the deterministic local fallback engages):

```bash
unset NVIDIA_API_KEY OPENROUTER_API_KEY OPENCODE_API_KEY
python3 bot_moe_testnet.py
```

Expected output: a `simulated_fill` with `_provider: "local"` and a row written to `data/paper_ledger.sqlite`.

## Install

```bash
./setup.sh --test
```

The script checks Python 3.10+, creates `.venv`, installs `requirements.txt`, creates `data/`, verifies imports, and optionally runs the test suite. Manual equivalent:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
mkdir -p data
```

No exchange credentials are required. Public market data is read-only; paper fills are simulated.

## Run / control

```bash
# Start with TUI (component dashboard)
python3 bot_cli.py start --exchange kraken --timeframe 1m

# Open dashboard attached to the ledger; press x to start/stop the engine
python3 bot_cli.py tui --db data/bot_ledger.sqlite

# Headless
python3 bot_cli.py start --no-tui --exchange kraken --timeframe 1m --max-bars 20 --interval 2
```

TUI keys: `q` quit, `x` start/stop engine, `+` top-up, `s` stop, `p` pause/resume. The dashboard shows balance/cash, equity, deposits, realized/unrealized PnL, fees, funding, closed trades, wins/losses/win rate, max drawdown, open positions, recent fills, and component rows for data feed, ingestion, strategy/risk, OMS/execution, ledger, automation, MoE agent, and controls.

CLI controls against a running/ledger DB:

```bash
python3 bot_cli.py status --db data/bot_ledger.sqlite --json
python3 bot_cli.py topup --db data/bot_ledger.sqlite --amount 1000 --note "deposit"
python3 bot_cli.py pause --db data/bot_ledger.sqlite
python3 bot_cli.py resume --db data/bot_ledger.sqlite
python3 bot_cli.py stop --db data/bot_ledger.sqlite
```

## Multi-symbol, multi-strategy, futures, and task view

A runtime YAML can define several symbols, strategies, and market modes. Per-symbol strategy maps let one symbol run multiple strategies while another uses a different set.

```yaml
bot:
  symbols: [BTC/USDT, ETH/USDT]
  market: futures          # spot | futures
  exchange: binance        # binance, binance_futures, bybit, bybit_futures, kraken, okx
  starting_balance: 10000
strategies: [moe-multi, ema_cross]
strategy_map:
  BTC/USDT: [moe-multi, ema_cross]
  ETH/USDT: [moe-multi]
```

Supported strategy ids: `moe-multi` (full regime/reversion/breakout/funding logic), `ema_cross` (fast/slow EMA cross), `trend` (HTF/ADX trend gate), and `mean_reversion` (low-ADX band reversion). Each symbol runs its mapped strategies sequentially through the shared risk gate, OMS, and ledger; order identity includes the strategy id, so multiple strategies can fill without colliding.

```bash
# Validate/show configuration
python3 bot_cli.py config --config config.multi.yaml --json

# Start multi-symbol/futures with per-task status
python3 bot_cli.py start --config config.multi.yaml --timeframe 1m

# Per-symbol task view (works from a finished/attached ledger)
python3 bot_cli.py tasks --db data/bot_ledger.sqlite --json
```

CLI overrides: `--symbols BTC/USDT,ETH/USDT`, `--strategies moe-multi,ema_cross`, `--strategy ema_cross`, `--market futures`, `--exchange binance_futures`. `--config` fills unset values; explicit CLI options win.

TUI: press `v` to switch Overview/Tasks, `c` for a compact config summary, `x` start/stop, `+` top-up, `s` stop, `p` pause/resume. The Tasks view shows each symbol’s bars, last strategy report/reason, MoE action/confidence, fills/closed trades/realized PnL, and open position.

## Simulated bot: CLI/TUI and automated market linkage

The new `bot_engine.py` connects the deterministic pieces end to end:

1. `real_feed.RealExchangeFeed` fetches real public exchange OHLCV, L2 order books, tickers, funding rates, and open interest through CCXT. There is no synthetic price generator and no fake-data fallback; an unavailable exchange raises `FeedError`.
2. `runtime_pipeline.execute_candles` runs strategy → risk → OMS → L2 fill → audit for each newly closed real candle, using the current real book for fills.
3. `bot_ledger.BotLedger` records fills, round-trip trades, fees, funding, equity, open positions, and deposits.
4. `automation.AutomationRunner` adds event-driven paper orders with cooldown/dedupe and risk gating.
5. `BotEngine` applies a 2% stop-loss, liquidation prechecks, funding accrual, and controls for pause/stop/top-up.

Run the TUI (default for `run`):

```bash
python3 bot_cli.py run --symbols BTC/USDT,ETH/USDT --bars 200
```

By default the bot polls a live public exchange with CCXT (Kraken; Binance/Bybit may be geo-blocked from some networks, `--exchange binance` still works where allowed). If the exchange returns no data or a gap, the bot stops with `FeedError`/`FeedGapError` instead of using fake prices.

TUI keys: `q` quit, `+` top-up (prompts for an amount), `s` request stop, `p` pause/resume. The dashboard shows balance/cash, equity, realized/unrealized PnL, fees, funding, closed trades, wins/losses/win rate, max drawdown, open positions, and recent fills.

Headless/demo run:

```bash
python3 bot_cli.py run --no-tui --max-bars 200 --json
```

Control a running or existing ledger from another shell:

```bash
python3 bot_cli.py status --db data/bot_ledger.sqlite --json
python3 bot_cli.py topup --db data/bot_ledger.sqlite --amount 1000 --note "test deposit"
python3 bot_cli.py pause --db data/bot_ledger.sqlite
python3 bot_cli.py resume --db data/bot_ledger.sqlite
python3 bot_cli.py stop --db data/bot_ledger.sqlite
```

Top-up is written to SQLite and the engine reads it at the start of each iteration. `stop` is a cooperative control flag; the bot exits after the current bar/iteration. Incoming market data is real public exchange data; fills, PnL, and ledger accounting are simulated paper trades. No exchange credentials, live orders, or `locks/LIVE_TRADING.arm` are used.

## Running the WebSocket runner

```bash
# Paper mode, Binance spot depth, BTC/USDT only
python3 ws_runner.py --symbols BTC/USDT --mode paper --exchanges binance

# Multi-symbol, Binance + Bybit
python3 ws_runner.py --symbols BTC/USDT,ETH/USDT,SOL/USDT --mode paper --exchanges binance,bybit

# Futures (perpetuals): Binance fstream depth + Bybit linear, funding from fapi premiumIndex
python3 ws_runner.py --symbols BTC/USDT --mode paper --exchanges binance,bybit --market futures

# Replay a ledger (offline analysis, no network)
python3 ws_runner.py --replay data/paper_ledger.sqlite --mode paper --replay-symbol BTC/USDT
```

### Futures details

- Binance quote stream switches to `fstream.binance.com` (`btcusdt@depth5@100ms`); Bybit uses `/v5/public/linear` (`orderbook.50.BTCUSDT`). Spot uses `/spot` or the spot stream.
- Funding comes from Binance `fapi/v1/premiumIndex` and is populated only in `--market futures` (spot has no funding).
- Fees: futures simulated fills use a 5 bps taker fee, spot uses the ledger default 6 bps (`BINANCE_FUTURES_FEE_BPS` / `BINANCE_SPOT_FEE_BPS` in `ws_runner.py`).
- The ledger `fills` table gains a `market` column; existing databases get it via `ALTER TABLE` on first open, old rows default to `spot`.

Behavior per tick:
1. Read-only depth book maintained per symbol (Binance `@depth5@100ms`, Bybit `orderbook.50` snapshot+diff).
2. Local quant: mid, spread bps, EMA (12/26/50/200), RSI-14, MACD histogram, Bollinger Band position, Stochastic %K, ATR%,
   VWAP + distance from VWAP, CVD/OFI proxy, depth within ±2% of mid (slippage risk).
3. Derivatives & sentiment enrichment: open interest (Binance fapi), funding rate (premium index), Fear & Greed Index
   (alternative.me), CoinGecko 24h change / market cap / volume (rate-limited, public).
4. Regime classification: trend_up / trend_down / ranging / volatile (EMA slope + ATR% + Bollinger position).
5. Gate A: spread > 25 bps → skip. Gate B: daily notional exposure ≥ `equity × risk% × 4` → skip.
6. Coalesced triage: `material_change()` (regime flip, spread spike, vol spike, or 30s scheduled cooldown) → only then call `run_bot_cycle`.
7. `run_bot_cycle` → MoE router (provider cascade) → deterministic local fallback on total remote failure → size via Kelly-capped
   `suggested_size_usd`, regime-trimmed in fake_fund_bot → simulated fill recorded at ask/bid + depth-aware slippage + market fee.

## Futures and testnet setup

### What this code does today (read before trusting any key)

- Market data is public and read-only: Binance `fstream`/`stream.binance.com` depth and funding, Bybit `stream.bybit.com/v5/public/linear` order books. No API keys are needed for these.
- No order placement is implemented. `--mode testnet` records simulated fills in the SQLite ledger labeled `mode='testnet'` (same math, no exchange connection). `--mode live` prints `live_signer_ready` and never sends orders; a separate signer/execution module must be added — and it must never be exposed as an agent tool.
- Exchange API keys below are for that future execution module. The current code does not read them, so they are inert until the module exists.

### Binance USDⓈ-M futures (perpetuals)

Mainnet:
1. Create/log in to a Binance account, complete KYC, and open a Futures (USDT-M) account.
2. API Management → Create API Key. For futures-enabled orders, ensure the key has futures permission (the "Enable Futures" toggle), set an IP access restriction, and record the API Key + Secret (the secret is shown once).
3. Market data (no key): `wss://fstream.binance.com/ws/btcusdt@depth5@100ms`, funding `GET https://fapi.binance.com/fapi/v1/premiumIndex?symbol=BTCUSDT`. If execution is added: REST base `https://fapi.binance.com`.

Testnet:
1. Register separately at https://testnet.binancefuture.com (virtual balance, periodically reset, no real funds; do not reuse mainnet keys).
2. Create testnet API keys from the testnet dashboard; testnet keys cannot trade mainnet and vice versa.
3. If execution is added: REST base `https://testnet.binancefuture.com`, WS `wss://stream.binancefuture.com`.
4. Known gap: `ws_runner.py` fetches funding from the mainnet `fapi.binance.com`; pointing it at `https://testnet.binancefuture.com/fapi/v1/premiumIndex` is required for testnet funding.

### Bybit linear perpetuals (v5)

Mainnet:
1. Bybit account with linear perpetuals enabled; create API keys with the permissions you need (read/write for orders), enable IP whitelisting, and record Key + Secret.
2. Market data (no key): `wss://stream.bybit.com/v5/public/linear`, subscribe `orderbook.50.BTCUSDT`. If execution is added: REST base `https://api.bybit.com`.

Testnet:
1. Register at https://testnet.bybit.com, create testnet API keys from the testnet dashboard.
2. If execution is added: REST base `https://api-testnet.bybit.com`, WS `wss://stream-testnet.bybit.com/v5/public/linear`.

### Exchange key environment variables (future execution module)

```bash
export BINANCE_FUTURES_API_KEY="..."
export BINANCE_FUTURES_API_SECRET="..."
export BYBIT_API_KEY="..."
export BYBIT_API_SECRET="..."
export BYBIT_TESTNET="true"   # prefer testnet keys while testing
```

- Not read by the current code; consume them only in the execution module, and never in the agent-facing tool surface.
- Keep testnet keys separate from mainnet keys; restrict IPs; `chmod 600` the file or use a secret manager. Never commit keys or the `HUMAN_LIVE_CONFIRM` token.
- Fee reference for sizing/simulation: Binance USDT-M futures taker is typically ~5 bps (used in simulation; maker ~2 bps) and Bybit linear has its own tiered schedule — check current fee pages before relying on these numbers.

## Indicators & additional data sources (`indicators.py`, `ws_runner.py`)

All indicators are computed in local Python from the depth book ring buffer — no LLM computes market math.

### Technical indicators
| Indicator | Source / computation | Use |
|---|---|---|
| EMA 12 / 26 / 50 / 200 | Recursive EMA on mid-price ring buffer | Trend direction, dynamic support/resistance |
| RSI-14 | Wilder's smoothing on close changes | Momentum >70 overbought / <30 oversold |
| MACD (12, 26, 9) | EMA(12) − EMA(26) vs signal EMA(9) | Trend reversal / momentum |
| Bollinger Bands (20, ±2σ) | SMA(20) ± 2 standard deviations | Squeeze = breakout ahead; position within bands |
| Stochastic %K / %D (14) | Close vs recent high-low range | Momentum exhaustion |
| ATR / ATR% | True-range average | Stop-loss distance, volatility regime |
| VWAP + distance bps | Depth-weighted VWAP from top 10 levels each side | Institutional benchmark, deviation signal |
| CVD / OFI proxy | Net bid − ask depth change (top 5 levels) | Hidden absorption / exhaustion |

### Derivatives & sentiment (public REST, no API key)
- **Open Interest**: `https://fapi.binance.com/fapi/v1/openInterest?symbol=BTCUSDT` — rising OI + rising price = new long interest.
- **Funding Rate**: `https://fapi.binance.com/fapi/v1/premiumIndex?symbol=BTCUSDT` — heavily positive = overleveraged longs (squeeze risk).
- **Fear & Greed Index**: `https://api.alternative.me/fng/` — 0–100 composite, refreshed every 5 minutes.
- **CoinGecko market data**: 24h change, market cap, volume — rate-limited, no key (baseline liquidity/conviction).

### Regime classifier
Classifies each tick as `trend_up`, `trend_down`, `ranging`, or `volatile` using EMA slope + ATR% + Bollinger position. The MoE router sends the regime in its payload, and the local fallback avoids mean-reversion entries in volatile/ranging regimes (sizes trimmed to 25–50%).

## Hermes plugin integration

Install under Hermes' plugin directory:

```bash
# From the repo root (or wherever you keep the plugin sources):
cp -r /root/.hermes/plugins/crypto-bot-moe /root/.hermes/plugins/crypto-bot-moe
```

`plugin.yaml` declares:

- `provides_tools: [bot_cycle_tick, bot_reconfig_propose]`
- `provides_hooks: [on_tick_complete]`
- `requires_env: []` (router degrades to the local deterministic fallback when keys are absent)
- `category: productivity`

Register with Hermes:

```bash
hermes plugin install /root/.hermes/plugins/crypto-bot-moe   # if your Hermes CLI supports path install
# or add the mcp server / plugin entry per your Hermes config, then restart Hermes
```

Available read-only tools:

- `bot_cycle_tick(symbol="BTC/USDT", mode="paper", stats={...})` — one simulation tick: requires a stats dict (`bid`, `ask`, `atr`, `ema_fast`, `ema_slow`, optional `funding_rate`); runs local quant + MoE intent + simulated fill into `data/paper_ledger.sqlite`. Never signs or places live orders.
- `bot_fund_report(db_path="data/fake_fund_ledger.sqlite")` — final ledger calculation from the fake-fund bot (equity, fees, funding, closed trades, win rate, drawdown, per-symbol). Read-only.
- `bot_reconfig_propose(diff={...})` — writes a router/endpoint config diff to `config/candidates/` for human review. Never touches live arming state.

No live-arming tool is declared. Live mode requires the out-of-band lockfile + env token (see below).

## User-only live arming (mandatory for `mode=live`)

`ws_runner.py` refuses to open any sockets in live mode unless **both** conditions hold before startup:

1. `locks/LIVE_TRADING.arm` exists on disk — created manually by you, owned by root/user, never by the agent.
2. `HUMAN_LIVE_CONFIRM` environment variable matches the arm file's stripped contents exactly.

Procedure:

```bash
# 1. Create the arm file (human action only; content is your choice):
echo "ARM-2026-12-20-BTC-USER" > locks/LIVE_TRADING.arm
chmod 600 locks/LIVE_TRADING.arm

# 2. Export the matching confirmation token:
export HUMAN_LIVE_CONFIRM="ARM-2026-12-20-BTC-USER"

# 3. Run live (paper/testnet modes do not need this):
python3 ws_runner.py --symbols BTC/USDT --mode live --exchanges binance
```

If the arm file is missing or the token mismatches, the process prints `LIVE mode refused: locks/LIVE_TRADING.arm missing or HUMAN_LIVE_CONFIRM unset.` and exits without opening sockets. `ExecutionLock.assert_live_permitted()` in `bot_moe_testnet.py` re-checks inside `run_bot_cycle` as a second hard stop.

The Hermes agent can never construct `locks/LIVE_TRADING.arm` or supply `HUMAN_LIVE_CONFIRM`.

## Fake fund bot (simulated trading, custom fund coin)

`fake_fund_bot.py` is the fully simulated automated bot: it consumes mainnet public data (Binance/Bybit read-only depth + funding), decides via the same MoE router (or the deterministic local fallback), and trades a custom fake fund coin on a fake ledger. It never connects to an exchange for orders.

Fake fund coin: all balances/PnL are denominated in `--fund-name` (default `FUND`), with `--fund-value` = USD peg per coin (default 1.0). FUND is an accounting unit, not a market-listed asset; if you give it a market price, use that reference for the peg/conversion. Override with e.g. `--fund-name GOLDFUND --fund-value 0.85`.

Run (live mainnet data, simulated fills):

```bash
python3 fake_fund_bot.py --symbols BTC/USDT,ETH/USDT --market futures --exchanges binance,bybit --duration 60
python3 fake_fund_bot.py --duration 0 --fund-name FUND --fund-value 1.0   # until Ctrl-C
python3 fake_fund_bot.py --report-only --db data/fake_fund_ledger.sqlite
```

Realism model: BUY fills at ask×(1+slippage), SELL at bid×(1−slippage); slippage is depth-aware — base slippage (`--slippage-bps`,
default 2) scaled by order size relative to depth within ±2% of mid, capped at 5× base. Taker fees 5 bps futures / 6 bps spot
(`FEE_BPS` in `fake_fund_bot.py`); funding accrues per cycle on open futures positions at `lastFundingRate` over `--funding-interval`
(8h default); stop-loss exits at the entry `stop_bps`; positions flip (close + open) rather than pyramiding.

Ledger tables (db, default `data/fake_fund_ledger.sqlite`): `fills` (simulated fills: qty, ref/fill price, fee_fund, slippage_fund, provider, market, reason), `positions` (open positions with stop_bps), `funding` (accruals: amount_fund, rate, notional_usd), `trades` (closed round trips with pnl_fund), `equity_curve` (equity + cumulative realized/fees/funding), `meta` (fund name/value/starting fund/slippage).

`--report-only` prints the final ledger report: starting/current equity, fills, fees, slippage, funding, closed trades, win rate, realized PnL, open positions, max drawdown, per-symbol breakdown. The Hermes plugin exposes the same calculation via `bot_fund_report(db_path)`.

Limitations (honest): no order submission, no margin/leverage liquidation, no partial fills, no order latency, no maker orders,
funding rate is a snapshot applied by elapsed time (not funding-timestamp exact), no pyramiding, depth-based slippage is an
approximation (not fill-model exact), stop-loss is checked on the same ticks as book updates, Fear & Greed / CoinGecko are
rate-limited public endpoints (fall back to neutral values on failure).

Suggested additional functionality: portfolio-level risk (aggregate exposure/correlation/max positions), JSON intent schema validation + confidence threshold, config files instead of env for non-secrets, persisted positions/equity across restarts, circuit breakers/kill switch, stale-book and sequence-gap checks, backtest/replay from recorded StatPackets, and monitoring/alerting (heartbeat, drawdowns).

## Risk parameters (tune in code, not via LLM)

Located in `ws_runner.py`:

- `MAX_SPREAD_BPS = 25.0` — deterministic spread ceiling (Gate A).
- `DAILY_LOSS_FACTOR = 4.0` — daily notional cap = `equity × risk_per_trade_pct × factor` (Gate B).
- `DECISION_COOLDOWN_S = 30.0` — minimum seconds between LLM decisions per symbol.
- `SPREAD_REL_SPIKE = 0.5`, `ATR_SPIKE_MULT = 2.0` — material-change triggers for coalesced triage.
- `EMA_DELTA_FLIP_PCT = 0.05` — regime flip threshold on EMA delta %.
- Fear & Greed refreshed every 300s; CoinGecko market data fetched per tick (rate-limited).

`StatPacket` fields in `bot_moe_testnet.py`: `equity_usd` (default 10_000), `risk_per_trade_pct` (default 0.5), `max_leverage` (default 2.0).
`suggested_size_usd` caps notional at `equity × max_leverage` and risk budget at `equity × risk%`. `fake_fund_bot.py` trims size to
25% in volatile regimes and 50% in ranging regimes.

`fake_fund_bot.py` CLI: `--fund-name`, `--fund-value` (USD peg per fund coin), `--starting-fund`, `--slippage-bps` (base slippage,
depth-scaled), `--funding-interval` (default 28800s / 8h), `--duration` (0 = until Ctrl-C).

## Ledger schema

`data/paper_ledger.sqlite`, table `fills`:

| Column | Type | Notes |
|---|---|---|
| id | TEXT PK | `sha256(time_ns:symbol:side)[:16]` |
| ts | REAL | epoch seconds |
| mode | TEXT | paper / testnet / live |
| symbol | TEXT | e.g. BTC/USDT |
| side | TEXT | BUY / SELL |
| price | REAL | ask for BUY, bid for SELL (spread crossing) |
| notional_usd | REAL | sized notional |
| fee_usd | REAL | notional × fee_bps / 10_000 (default 6 bps) |
| provider | TEXT | endpoint name or `local` |
| market | TEXT | `spot` or `futures` (perpetuals); added via migration |

Replay:

```bash
python3 ws_runner.py --replay data/paper_ledger.sqlite --mode paper
```

## Production runtime modules (paper/read-only additions)

These modules are additive and testable. They do not modify the starter `bot_moe_testnet.py` live path or turn on live execution.

```bash
python -m pip install -r requirements.lock
python -m pytest -q
python -m compileall -q *.py
```

- `config_runtime.py` loads and Pydantic-validates the whole config at startup; unknown keys and secret keys fail fast.
- `contracts.py` / `oms.py` enforce versioned packets/intents, UTC timestamps, crossed-book rejection, deterministic order IDs, and the full `CREATED → ... → FILLED/REJECTED/CANCELED/EXPIRED` lifecycle with fill-id dedup and immutable ledger copies.
- `risk.py` provides spread, daily-loss, drawdown, consecutive-loss, gross/net exposure, position-count, leverage, min-hold, stop cooldown, reversal-confidence, feed-freshness and volatility-targeting gates. Correlation helpers cap clustered exposure.
- `execution_sim.py` walks L2 books, enforces max slippage/partial fills, models limit queue position and trade-through, settles funding only on configured UTC boundaries, and computes mark-vs-last margin/liquidation status.
- `instruments.py` caches exchange metadata daily, quantizes orders to tick/lot, validates minimum notional/fees/leverage, and ranks/filters the tradable universe.
- `features.py` and `strategies.py` add closed-higher-timeframe alignment, funding z/basis/OI divergence/OBI/CVD, ADX, regime-gated trend, mean reversion, squeeze breakouts, pairs spread z-scores and seeded TWAP slices.
- `real_feed.py` reads public market data from Binance/Bybit/Kraken/OKX via CCXT; `bot_engine.py` requires newly closed candles and a current real book, and stops on gaps/feed errors instead of substituting synthetic data.
- `bot_ledger.py` is the SQLite paper ledger: cash/deposits, positions with average entry/fees, round-trip trades, wins/losses/win rate, funding accrual, equity curve, max drawdown, and cooperative pause/stop controls.
- `bot_engine.py` wires real exchange candles into the existing strategy/risk/OMS/L2 pipeline, records fills in the ledger, applies a 2% stop-loss, accrues funding, checks liquidation, and runs automation orders.
- `bot_cli.py` exposes `run`, `status`, `topup`, `pause`, `resume`, and `stop`; `bot_tui.py` is the curses dashboard with live balances, PnL, trades, positions, and controls.
- `sizing.py` implements fractional Kelly with a safety cap, Kelly-to-notional conversion with leverage cap, expected-edge-vs-fees/slippage/spread/buffer gates, and the liquidation-distance rule `distance >= max(3*ATR, max adverse excursion)`.
- `regime.py` classifies liquid/high-vol/trend/mean-reverting states from ADX, ATR%, spread, quote volume, EMA alignment, and return, with liquidity/high-vol precedence.
- `orders.py` provides Decimal-typed immutable `TradePlan` objects for limit/market/post-only/stop-limit/IOC/FOK, deterministic client-order IDs from strategy/signal bucket/symbol/side/leg, plan validation, and tick/lot/min-notional quantization against an instrument spec.
- `execution_plans.py` simulates those plans against L2 books, including post-only rejection, IOC partial fills, FOK rejection, stop-limit trigger gating, and Decimal-filled quantities/averages/fees.
- `reconciliation.py` compares local and exchange positions with Decimal tolerance and reports reconciled/mismatch/local-only/exchange-only.
- `ingest.py` normalizes ticks to Decimal, rejects crossed/non-positive books and timestamp inversion, and detects sequence gaps/duplicates.
- `leverage.py` adds isolated linear-perp liquidation math with tiered maintenance brackets, mark/last-aware status, safety buffers, and a multi-position monitor. `runtime_pipeline.py` accepts a monitor, refuses entries when a marked position is near liquidation, and registers fills with isolated margin.
- `validation.py` provides purged walk-forward and k-fold splits plus seeded Monte Carlo trade-order bootstrap; use it before accepting a parameter set.
- `runtime_pipeline.py` wires one completed candle through strategy → strict intent → risk gate → deterministic OMS ID → L2 fill → SQLite audit. It is deliberately paper-only and does not place exchange orders.
- `moe_runtime.py` adds persistent HTTP clients, hedged high-volatility dispatch, rolling accuracy/Brier weights, timeouts/cooldowns, schema/expiry validation and safe local fallback. `moe_sidecar.py` exposes it on loopback as `/healthz` and `/v1/intent`; `moe_daemon.py` supervises that process, and `diagnostics.py` is read-only for SQLite/calibration/overfit reports.
- `feed_integrity.py`, `ws_runner.py` depth guards, and `storage.py` add sequence-gap/stale/clock-skew rejection, WAL checks, versioned packet replay, immutable traces, atomic backups with rotation, and hash-sealed candidate diffs.
- `observability.py` provides redacted JSON logs, Prometheus text metrics and per-endpoint circuit breakers.

Systemd unit: `deploy/crypto-bot-moe.service`. Enable only after reviewing paths, `User`, and paper/testnet mode. Live mode still requires the human-owned arm file and `HUMAN_LIVE_CONFIRM`.

Run the MoE daemon directly with:

```bash
python moe_daemon.py --host 127.0.0.1 --port 8765
```

Honest limits of this pass: `runtime_pipeline.py` keeps the OMS in memory (not durable across process restarts), does not implement stop/trail management, and the legacy `fake_fund_bot.py`/`backtest.py` remain simulation-only without the new queue/maker model. Automation and liquidation are paper-only; no live order path is added. Use the new modules for new paper/testnet work; port their order logic into `fake_fund_bot.py` before treating fill realism as complete. The new `bot_engine`/CLI/TUI trades with real public market data and simulated paper fills/accounting only; it does not connect to an exchange for orders or require live permissions.

## Safety summary

- LLMs never compute size, fees, slippage, or risk. They emit a structured `{action, confidence, stop_bps, reason}` intent only.
- All remote inference is wrapped in try/except with a 60s cooldown on failure; 429/timeout/schema failure rotates to the next provider.
- Total remote failure falls back to deterministic local HOLD/BIAS (EMA cross, spread guard).
- Live mode is double-gated by an out-of-band arm file and a human-supplied env token; the agent has no tool to arm, create, or mutate either.
- `bot_reconfig_propose` writes to `config/candidates/` only — a human reviews and applies; nothing is applied automatically.

## License

MIT. See `plugin.yaml`/`bot_moe_testnet.py` headers.
