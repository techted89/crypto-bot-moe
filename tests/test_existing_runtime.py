from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from config_runtime import AppConfig, load_config


def test_real_config_loads_and_rejects_invalid_risk_and_secrets(tmp_path):
    config = load_config(Path(__file__).parents[1] / "config.yaml")
    assert config.bot.mode == "paper"
    assert config.risk.confidence_floor >= 0.55
    assert config.moe.parallel_workers >= 2
    with pytest.raises(ValidationError):
        AppConfig.model_validate({**config.model_dump(), "risk": {**config.risk.model_dump(), "max_leverage": 0}})
    with pytest.raises(ValidationError):
        AppConfig.model_validate({**config.model_dump(), "api_key": "not-allowed"})


def test_open_interest_is_base_quantity_not_accidentally_multiplied(monkeypatch):
    import asyncio
    import httpx
    import ws_runner

    async def handler(request):
        assert request.url.params["symbol"] == "BTCUSDT"
        return httpx.Response(200, json={"symbol": "BTCUSDT", "openInterest": "12.5"})

    async def probe():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await ws_runner.fetch_open_interest(client, "BTC/USDT")

    assert asyncio.run(probe()) == 12.5


def test_depth_book_stale_ticks_and_sequence_gaps_cannot_create_entries():
    import time
    from ws_runner import DepthBook

    book = DepthBook("BTC/USDT", stale_after_s=1.0)
    now_ms = int(time.time() * 1000)
    gap = book.apply_levels([["100", "1"]], [["101", "1"]], snapshot=True, sequence=1, event_ts_ms=now_ms, now_ms=now_ms)
    assert gap.accepted
    # Guard against an initial gap by starting from a valid first frame.
    first = book.apply_levels([["100", "1"]], [["101", "1"]], snapshot=True, sequence=1, event_ts_ms=now_ms, now_ms=now_ms, force_resync=True)
    assert first.accepted
    rejected = book.apply_levels([["200", "1"]], [["201", "1"]], sequence=3, event_ts_ms=now_ms + 1, now_ms=now_ms + 1)
    assert not rejected.accepted and rejected.needs_resync
    assert book.best_bid() == 100
    book.last_update -= 2
    assert book.stat_packet() is None


def test_low_confidence_intent_is_rejected_before_ledger_write(tmp_path):
    import asyncio
    from bot_moe_testnet import ExecutionLock, PaperLedger, StatPacket, run_bot_cycle

    class Router:
        async def decide_intent(self, stats):
            return {"action": "BUY", "confidence": 0.54, "stop_bps": 50, "reason": "weak"}

    stats = StatPacket("BTC/USDT", 100, 100.01, 1, 100, 99)
    ledger = PaperLedger(tmp_path / "paper.sqlite")
    result = asyncio.run(run_bot_cycle(stats, Router(), ledger, ExecutionLock()))
    assert result["status"] == "blocked"
    assert ledger.daily_exposure_usd("paper", stats.symbol) == 0
