import dataclasses

import pytest

from instruments import InstrumentSpec


def test_instrument_spec_is_immutable_and_quantizes_conservatively():
    spec = InstrumentSpec(
        symbol="BTC/USDT", market_type="linear_perp", tick_size=0.1,
        lot_size=0.001, min_notional=5,
    )
    assert dataclasses.is_dataclass(spec)
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.symbol = "ETH/USDT"
    assert spec.quantize_quantity(1.2349) == pytest.approx(1.234)
    assert spec.quantize_price(100.06) == pytest.approx(100.1)
    assert spec.quantize_price(100.06, side="buy") == pytest.approx(100.1)
    assert spec.quantize_price(100.06, side="BUY") == pytest.approx(100.1)
    assert spec.quantize_price(100.06, side="sell") == pytest.approx(100.0)
    assert spec.validate_order(100.0, 0.0001) == "below_min_notional"


def test_ccxt_mapping_daily_cache_and_universe_filters():
    from instruments import InstrumentRegistry, rank_universe

    market = {
        "symbol": "BTC/USDT:USDT", "type": "swap", "linear": True,
        "contractSize": 1, "precision": {"price": 0.1, "amount": 0.001},
        "limits": {"amount": {"min": 0.001}, "cost": {"min": 5}},
        "maker": -0.0001, "taker": 0.0005,
    }
    spec = InstrumentSpec.from_ccxt_market(market)
    assert spec.market_type.value == "linear_perp"
    assert spec.maker_fee == -0.0001
    now = [1_700_000_000.0]
    loads = [0]

    def load():
        loads[0] += 1
        return [InstrumentSpec("BTC/USDT", tick_size=0.1, lot_size=0.001)]

    registry = InstrumentRegistry(loader=load, clock=lambda: now[0])
    assert len(registry.list()) == 1
    assert len(registry.list()) == 1
    assert loads[0] == 1
    now[0] += 86_401
    assert registry.get("BTC/USDT").symbol == "BTC/USDT"
    assert loads[0] == 2

    metadata = dict(tick_size=0.1, lot_size=0.001)
    instruments = [
        InstrumentSpec("A", quote_volume=5_000, spread_bps=2, liquidity=30, age_days=100, **metadata),
        InstrumentSpec("B", quote_volume=1_000, spread_bps=50, liquidity=10, age_days=100, **metadata),
        InstrumentSpec("C", quote_volume=8_000, spread_bps=1, liquidity=20, age_days=100, **metadata),
    ]
    ranked = rank_universe(instruments, min_quote_volume=2_000, max_spread_bps=10,
                           min_liquidity=20, min_age_days=30, blacklist={"BAD"})
    assert [item.symbol for item in ranked] == ["C", "A"]


def test_l2_market_walk_has_partial_fills_slippage_bound_and_signed_fees():
    from execution_sim import BookLevel, L2Book, walk_l2_book

    book = L2Book(
        bids=(BookLevel(99, 2), BookLevel(98, 2)),
        asks=(BookLevel(100, 2), BookLevel(102, 3)),
    )
    original = tuple(book.asks)
    result = walk_l2_book(book, "BUY", 4, max_slippage=0.01, taker_fee=0.001)
    assert result.quantity == 2
    assert result.vwap == pytest.approx(100.10005)
    assert result.average_price == 100.0
    assert result.status == "insufficient_depth"  # 102 is beyond 1% of best ask
    fee = result.fee
    assert fee == pytest.approx(0.2)
    assert book.asks == original
    deep = walk_l2_book(book, "SELL", 5, taker_fee=-0.0001)
    assert deep.quantity == 4
    assert deep.status == "insufficient_depth"
    assert deep.average_price == 98.5
    assert deep.fee < 0
    assert walk_l2_book(book, "BUY", 0).status == "invalid_order"


def test_latency_limit_queue_and_trade_through_are_deterministic():
    import random
    from execution_sim import (BookLevel, L2Book, LatencyModel, LimitOrder,
                               delayed_book_match, simulate_limit_fill)

    model = LatencyModel(median_ms=100, sigma=0.2, rng=random.Random(7))
    same_seed = LatencyModel(median_ms=100, sigma=0.2, rng=random.Random(7))
    assert model.sample_seconds() == same_seed.sample_seconds() >= 0
    book = L2Book(bids=(BookLevel(99, 5),), asks=(BookLevel(100, 5),))
    callback = []
    delayed_book_match(book, 0.025, callback.append)
    assert callback == [book]

    order = LimitOrder("BUY", 100, 5)
    touch = simulate_limit_fill(book, order)
    assert touch.quantity == 0 and touch.status == "queued"
    queued = L2Book(bids=book.bids, asks=(BookLevel(100, 2),))
    partial_limit = simulate_limit_fill(queued, order, trades_ahead=1, available_level_volume=2)
    assert partial_limit.quantity == 1
    assert all(fill.liquidity == "maker" for fill in partial_limit.fills)
    through = L2Book(bids=book.bids, asks=(BookLevel(99.9, 2), BookLevel(100, 5)))
    flushed = simulate_limit_fill(through, order, tick_size=0.1)
    assert flushed.quantity == 5
    assert flushed.status == "filled"


def test_funding_only_settles_exact_slots_once_and_margin_uses_mark_and_last():
    from datetime import datetime, timezone
    from execution_sim import (FundingLedger, LinearPerpPosition, accrue_interval_rate,
                               margin_safety)

    ledger = FundingLedger()
    t0 = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    payment = ledger.settle("BTC", signed_quantity=2, mark_price=50_000,
                            funding_rate=0.0001, timestamp=t0)
    assert payment.cashflow == pytest.approx(-10)
    assert ledger.settle("BTC", 2, 50_000, 0.0001, t0).cashflow == 0
    assert ledger.settle("BTC", 2, 50_000, 0.0001, t0.replace(minute=1)).cashflow == 0
    short = ledger.settle("BTC", -2, 50_000, 0.0001,
                          t0.replace(hour=8))
    assert short.cashflow == pytest.approx(10)
    assert accrue_interval_rate(1000, 0.36, elapsed_seconds=7200,
                                interval_seconds=3600) == pytest.approx(0.0821917808219178)
    assert accrue_interval_rate(1000, 0.36, elapsed_seconds=1800,
                                interval_seconds=3600) == 0.0

    position = LinearPerpPosition(signed_quantity=2, entry_price=100,
                                  initial_margin=100)
    status = margin_safety(position, mark_price=110, last_price=105,
                           maintenance_margin_rate=0.05)
    assert status.mark_pnl == 20
    assert status.last_pnl == 10
    assert status.safe is True
    assert not margin_safety(position, 49, 100, 0.05).safe
    short_position = LinearPerpPosition(-2, 100, 100)
    assert margin_safety(short_position, 95, 110, 0.05).mark_pnl == 10
    assert not margin_safety(short_position, 151, 100, 0.05).safe
