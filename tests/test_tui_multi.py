from __future__ import annotations

from bot_tui import _component_lines, _task_lines


def test_tui_task_view_renders_per_symbol_status():
    status = {
        "tasks": [
            {
                "symbol": "BTC/USDT",
                "bars": 40,
                "last_report_status": "filled",
                "last_report_reason": "ema_cross",
                "moe_action": "BUY",
                "moe_confidence": 0.72,
                "fills_total": 3,
                "trades_closed": 1,
                "realized_pnl": 12.5,
                "position": {"side": "LONG", "qty": 0.001, "entry_price": 100.0},
            },
            {
                "symbol": "ETH/USDT",
                "bars": 39,
                "last_report_status": "blocked",
                "last_report_reason": "max_net_exposure",
                "moe_action": "HOLD",
                "fills_total": 0,
                "trades_closed": 0,
                "realized_pnl": 0.0,
            },
        ]
    }
    text = "\n".join(_task_lines(status))
    assert "BTC/USDT" in text
    assert "ETH/USDT" in text
    assert "moe=BUY" in text
    assert "max_net_exposure" in text
    assert "pos=LONG" in text

    component_text = "\n".join(_component_lines({}))
    assert "engine components unavailable" in component_text