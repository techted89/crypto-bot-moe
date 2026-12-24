from __future__ import annotations

from decimal import Decimal

import pytest

from reconciliation import reconcile_positions


def test_matching_positions_reconcile_exactly():
    result = reconcile_positions({"BTC/USDT": "0.012"}, {"BTC/USDT": "0.012"})
    assert [row.status for row in result] == ["reconciled"]
    assert result[0].difference == Decimal("0")


def test_local_only_and_exchange_only_positions_are_reported():
    local = reconcile_positions({"BTC/USDT": "0.01"}, {"ETH/USDT": "0.02"})
    assert {row.symbol: row.status for row in local} == {
        "BTC/USDT": "local_only",
        "ETH/USDT": "exchange_only",
    }


def test_quantity_mismatch_requires_beyond_tolerance():
    result = reconcile_positions(
        {"BTC/USDT": "0.0100000001"},
        {"BTC/USDT": "0.01"},
        tolerance="0.000000000001",
    )[0]
    assert result.status == "mismatch"
    assert result.difference == Decimal("0.0000000001")


def test_tiny_difference_within_tolerance_is_reconciled():
    result = reconcile_positions(
        {"BTC/USDT": "0.0100000001"},
        {"BTC/USDT": "0.01"},
        tolerance="0.0000001",
    )[0]
    assert result.status == "reconciled"
    assert result.difference == Decimal("0.0000000001")


def test_invalid_decimal_is_rejected():
    with pytest.raises(ValueError, match="numeric"):
        reconcile_positions({"BTC/USDT": "not-a-number"}, {})
