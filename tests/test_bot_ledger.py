from __future__ import annotations

from decimal import Decimal

import pytest

from bot_ledger import BotLedger


def test_deposit_buy_and_equity_track_cash_and_position(tmp_path):
    ledger = BotLedger(tmp_path / "ledger.sqlite", starting_balance=Decimal("1000"))
    ledger.add_balance(Decimal("500"), note="test deposit")
    ledger.record_fill("BTC/USDT", "BUY", Decimal("1"), Decimal("100"), Decimal("1"))
    status = ledger.status({"BTC/USDT": Decimal("100")})
    assert status["cash"] == pytest.approx(1399)
    assert status["equity"] == pytest.approx(1399)
    assert status["open_positions"][0]["qty"] == pytest.approx(1)
    assert status["realized_pnl"] == pytest.approx(0)
    ledger.close()


def test_sell_realizes_win_and_updates_win_rate(tmp_path):
    ledger = BotLedger(tmp_path / "ledger.sqlite", starting_balance=Decimal("1000"))
    ledger.record_fill("BTC/USDT", "BUY", Decimal("1"), Decimal("100"), Decimal("1"))
    ledger.record_fill("BTC/USDT", "SELL", Decimal("1"), Decimal("110"), Decimal("1"))
    status = ledger.status({})
    assert status["realized_pnl"] == pytest.approx(8)
    assert status["trades_closed"] == 1
    assert status["winning_trades"] == 1
    assert status["win_rate"] == pytest.approx(1.0)
    assert status["open_positions"] == []
    ledger.close()


def test_loss_reduces_realized_pnl_and_win_rate(tmp_path):
    ledger = BotLedger(tmp_path / "ledger.sqlite", starting_balance=Decimal("1000"))
    ledger.record_fill("BTC/USDT", "BUY", Decimal("1"), Decimal("100"), Decimal("0"))
    ledger.record_fill("BTC/USDT", "SELL", Decimal("1"), Decimal("90"), Decimal("0"))
    status = ledger.status({})
    assert status["realized_pnl"] == pytest.approx(-10)
    assert status["winning_trades"] == 0
    assert status["losing_trades"] == 1
    assert status["win_rate"] == 0.0
    ledger.close()


def test_add_balance_syncs_through_a_second_connection(tmp_path):
    path = tmp_path / "ledger.sqlite"
    first = BotLedger(path, starting_balance=Decimal("1000"))
    first.add_balance(Decimal("250"), note="external topup")
    first.close()

    second = BotLedger(path, starting_balance=Decimal("1000"))
    second.sync_from_db()
    assert second.cash == pytest.approx(1250)
    second.close()


def test_funding_payment_reduces_cash_for_a_long_position(tmp_path):
    ledger = BotLedger(tmp_path / "ledger.sqlite", starting_balance=Decimal("1000"))
    ledger.record_fill("BTC/USDT", "BUY", Decimal("1"), Decimal("100"), Decimal("0"))
    ledger.accrue_funding("BTC/USDT", mid=Decimal("100"), rate=Decimal("0.01"),
                          dt_seconds=Decimal("28800"), interval_seconds=Decimal("28800"))
    status = ledger.status({})
    assert status["cash"] == pytest.approx(899)
    assert status["funding_net"] == pytest.approx(-1)
    ledger.close()
