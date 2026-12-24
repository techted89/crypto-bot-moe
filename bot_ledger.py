"""SQLite paper ledger with balance, positions, round-trip trades, and funding."""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Mapping


class BotLedger:
    def __init__(self, db_path: str | Path, starting_balance: Decimal | float | int = 10_000) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._cash = 0.0
        self._deposited = 0.0
        self._starting_balance = float(starting_balance)
        self._create_schema()
        self._refresh_cash()

    def _create_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS accounts (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                cash REAL NOT NULL,
                deposited REAL NOT NULL DEFAULT 0,
                starting_balance REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS positions (
                symbol TEXT PRIMARY KEY,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                entry_price REAL NOT NULL,
                entry_fee REAL NOT NULL,
                opened_ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS fills (
                id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                price REAL NOT NULL,
                fee REAL NOT NULL,
                notional REAL NOT NULL,
                order_id TEXT NOT NULL DEFAULT '',
                reason TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                fee REAL NOT NULL,
                pnl REAL NOT NULL,
                reason TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS funding (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                symbol TEXT NOT NULL,
                amount_usd REAL NOT NULL,
                rate REAL NOT NULL,
                notional REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS equity_curve (
                ts REAL PRIMARY KEY,
                equity REAL NOT NULL,
                cash REAL NOT NULL,
                realized REAL NOT NULL,
                fees REAL NOT NULL,
                funding REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                kind TEXT NOT NULL,
                symbol TEXT NOT NULL DEFAULT '',
                message TEXT NOT NULL DEFAULT '',
                data_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tracked_symbols (
                symbol TEXT PRIMARY KEY,
                first_ts REAL NOT NULL
            );
            """
        )
        self.conn.execute(
            "INSERT OR IGNORE INTO accounts(id, cash, deposited, starting_balance) VALUES (1, ?, ?, ?)",
            (self._starting_balance, self._starting_balance, self._starting_balance),
        )
        self.conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('starting_balance', ?)",
            (str(self._starting_balance),),
        )
        self.conn.commit()

    def _refresh_cash(self) -> None:
        row = self.conn.execute(
            "SELECT cash, deposited, starting_balance FROM accounts WHERE id=1"
        ).fetchone()
        if row is None:
            raise RuntimeError("ledger account is missing")
        self._cash = float(row["cash"])
        self._deposited = float(row["deposited"])
        self._starting_balance = float(row["starting_balance"])

    def _save_cash(self, cash: float, deposited: float | None = None) -> None:
        if deposited is None:
            deposited = self._deposited
        self.conn.execute(
            "UPDATE accounts SET cash=?, deposited=? WHERE id=1",
            (float(cash), float(deposited)),
        )
        self._cash = float(cash)
        self._deposited = float(deposited)

    def _event(self, kind: str, message: str = "", *, symbol: str = "", data: Mapping[str, Any] | None = None) -> None:
        self.conn.execute(
            "INSERT INTO events(ts, kind, symbol, message, data_json) VALUES (?,?,?,?,?)",
            (time.time(), kind, symbol, message, json.dumps(dict(data or {}), sort_keys=True, default=str)),
        )

    def add_balance(self, amount: Decimal | float | int, *, note: str = "topup") -> float:
        value = Decimal(str(amount))
        if value <= 0:
            raise ValueError("balance top-up must be positive")
        self._refresh_cash()
        self._save_cash(self._cash + float(value), self._deposited + float(value))
        self._event("deposit", note, data={"amount_usd": float(value)})
        self.conn.commit()
        return self._cash

    @property
    def cash(self) -> float:
        self._refresh_cash()
        return self._cash

    def sync_from_db(self) -> None:
        self._refresh_cash()

    def record_fill(
        self,
        symbol: str,
        side: str,
        quantity: Decimal | float,
        price: Decimal | float,
        fee: Decimal | float = 0,
        *,
        order_id: str = "",
        reason: str = "",
        ts: float | None = None,
    ) -> dict[str, Any]:
        qty = float(quantity)
        fill_price = float(price)
        fee_amount = float(fee)
        if qty <= 0 or fill_price <= 0:
            raise ValueError("quantity and price must be positive")
        if side not in {"BUY", "SELL"}:
            raise ValueError("side must be BUY or SELL")
        self._refresh_cash()
        signed_qty = -qty if side == "BUY" else qty
        notional = qty * fill_price
        self._cash += signed_qty * fill_price - fee_amount
        position_side = "LONG" if side == "BUY" else "SHORT"
        fill_id = f"{int((ts or time.time()) * 1000):013d}:{symbol}:{side}:{order_id or 'fill'}"
        self.conn.execute(
            "INSERT INTO fills(id, ts, symbol, side, qty, price, fee, notional, order_id, reason) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (fill_id, ts or time.time(), symbol, side, qty, fill_price, fee_amount, notional,
             order_id, reason),
        )

        old = self.conn.execute("SELECT * FROM positions WHERE symbol=?", (symbol,)).fetchone()
        if old is None:
            self.conn.execute(
                "INSERT INTO positions(symbol, side, qty, entry_price, entry_fee, opened_ts) VALUES (?,?,?,?,?,?)",
                (symbol, position_side, qty, fill_price, fee_amount, ts or time.time()),
            )
        elif old["side"] == position_side:
            new_qty = old["qty"] + qty
            new_entry = (old["qty"] * old["entry_price"] + qty * fill_price) / new_qty
            self.conn.execute(
                "UPDATE positions SET qty=?, entry_price=?, entry_fee=? WHERE symbol=?",
                (new_qty, new_entry, old["entry_fee"] + fee_amount, symbol),
            )
        else:
            sign = 1.0 if old["side"] == "LONG" else -1.0
            if qty >= old["qty"] - 1e-15:
                close_qty = old["qty"]
                closing_fee = fee_amount * (close_qty / qty) if qty else 0.0
                pnl = sign * close_qty * (fill_price - old["entry_price"]) - old["entry_fee"] - closing_fee
                self.conn.execute(
                    "INSERT INTO trades(ts, symbol, side, qty, entry_price, exit_price, fee, pnl, reason) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (ts or time.time(), symbol, old["side"], close_qty, old["entry_price"],
                     fill_price, closing_fee, pnl, reason or "flip"),
                )
                self.conn.execute("DELETE FROM positions WHERE symbol=?", (symbol,))
                remainder = qty - close_qty
                if remainder > 1e-15:
                    remainder_fee = fee_amount * (remainder / qty) if qty else 0.0
                    self.conn.execute(
                        "INSERT INTO positions(symbol, side, qty, entry_price, entry_fee, opened_ts) "
                        "VALUES (?,?,?,?,?,?)",
                        (symbol, position_side, remainder, fill_price, remainder_fee, ts or time.time()),
                    )
            else:
                allocated_entry_fee = old["entry_fee"] * (qty / old["qty"])
                pnl = sign * qty * (fill_price - old["entry_price"]) - allocated_entry_fee - fee_amount
                self.conn.execute(
                    "INSERT INTO trades(ts, symbol, side, qty, entry_price, exit_price, fee, pnl, reason) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (ts or time.time(), symbol, old["side"], qty, old["entry_price"], fill_price,
                     fee_amount, pnl, reason or "partial_close"),
                )
                new_qty = old["qty"] - qty
                new_entry_fee = old["entry_fee"] - allocated_entry_fee
                self.conn.execute(
                    "UPDATE positions SET qty=?, entry_fee=? WHERE symbol=?",
                    (new_qty, new_entry_fee, symbol),
                )
        self._save_cash(self._cash)
        self.conn.commit()
        return {
            "status": "filled",
            "symbol": symbol,
            "side": side,
            "quantity": qty,
            "price": fill_price,
            "fee": fee_amount,
            "notional": notional,
            "cash": self._cash,
        }

    def accrue_funding(
        self,
        symbol: str,
        *,
        mid: Decimal | float,
        rate: Decimal | float,
        dt_seconds: Decimal | float,
        interval_seconds: Decimal | float,
    ) -> float:
        position = self.conn.execute("SELECT * FROM positions WHERE symbol=?", (symbol,)).fetchone()
        if position is None:
            return 0.0
        rate_value = float(rate)
        dt_value = float(dt_seconds)
        interval_value = float(interval_seconds)
        if interval_value <= 0:
            raise ValueError("funding interval must be positive")
        notional = float(position["qty"]) * float(mid)
        sign = 1.0 if position["side"] == "LONG" else -1.0
        amount = -sign * notional * rate_value * (dt_value / interval_value)
        self._refresh_cash()
        self._cash += amount
        self.conn.execute(
            "INSERT INTO funding(ts, symbol, amount_usd, rate, notional) VALUES (?,?,?,?,?)",
            (time.time(), symbol, amount, rate_value, notional),
        )
        self._save_cash(self._cash)
        self.conn.commit()
        return amount

    def symbols(self) -> list[str]:
        """All symbols that have ever touched the ledger or been tracked."""
        rows = self.conn.execute(
            "SELECT symbol FROM tracked_symbols "
            "UNION SELECT symbol FROM fills "
            "UNION SELECT symbol FROM positions "
            "UNION SELECT symbol FROM trades ORDER BY symbol"
        ).fetchall()
        return [row["symbol"] for row in rows]

    def register_symbol(self, symbol: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO tracked_symbols(symbol, first_ts) VALUES (?, ?)",
            (symbol, time.time()),
        )
        self.conn.commit()

    def symbol_summary(self, symbol: str) -> dict[str, Any]:
        """Per-symbol fill/trade counts for the multi-task view."""
        fills = self.conn.execute("SELECT COUNT(*) FROM fills WHERE symbol=?", (symbol,)).fetchone()[0]
        trade = self.conn.execute(
            "SELECT COUNT(*) c, COALESCE(SUM(pnl), 0) pnl, "
            "COALESCE(SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END), 0) wins, "
            "COALESCE(SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END), 0) losses "
            "FROM trades WHERE symbol=?",
            (symbol,),
        ).fetchone()
        position = self.conn.execute("SELECT * FROM positions WHERE symbol=?", (symbol,)).fetchone()
        return {
            "symbol": symbol,
            "fills_total": int(fills),
            "trades_closed": int(trade["c"]),
            "realized_pnl": float(trade["pnl"]),
            "winning_trades": int(trade["wins"]),
            "losing_trades": int(trade["losses"]),
            "open_position": dict(position) if position is not None else None,
        }

    def status(self, marks: Mapping[str, Decimal | float] | None = None) -> dict[str, Any]:
        self._refresh_cash()
        marks_value = {symbol: float(price) for symbol, price in (marks or {}).items()}
        positions = self.conn.execute("SELECT * FROM positions ORDER BY symbol").fetchall()
        unrealized_total = 0.0
        open_positions: list[dict[str, Any]] = []
        for position in positions:
            mark = marks_value.get(position["symbol"], position["entry_price"])
            sign = 1.0 if position["side"] == "LONG" else -1.0
            unrealized = sign * position["qty"] * (mark - position["entry_price"])
            unrealized_total += unrealized
            open_positions.append({
                "symbol": position["symbol"],
                "side": position["side"],
                "qty": position["qty"],
                "entry_price": position["entry_price"],
                "unrealized": unrealized,
            })
        realized = self.conn.execute("SELECT COALESCE(SUM(pnl), 0) FROM trades").fetchone()[0]
        fees = self.conn.execute("SELECT COALESCE(SUM(fee), 0) FROM fills").fetchone()[0]
        funding = self.conn.execute("SELECT COALESCE(SUM(amount_usd), 0) FROM funding").fetchone()[0]
        fills_total = self.conn.execute("SELECT COUNT(*) FROM fills").fetchone()[0]
        trade_stats = self.conn.execute(
            "SELECT COUNT(*) c, COALESCE(SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END), 0) wins, "
            "COALESCE(SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END), 0) losses FROM trades"
        ).fetchone()
        curve = self.conn.execute("SELECT equity FROM equity_curve ORDER BY ts").fetchall()
        peak = float("-inf")
        max_drawdown = 0.0
        for (equity,) in curve:
            peak = max(peak, float(equity))
            if peak > 0:
                max_drawdown = max(max_drawdown, (peak - float(equity)) / peak)
        trades_recent = [
            dict(row) for row in self.conn.execute(
                "SELECT id, ts, symbol, side, qty, entry_price, exit_price, pnl, reason FROM trades ORDER BY id DESC LIMIT 10"
            )
        ]
        fills_recent = [
            dict(row) for row in self.conn.execute(
                "SELECT id, ts, symbol, side, qty, price, fee, order_id, reason FROM fills ORDER BY rowid DESC LIMIT 10"
            )
        ]
        return {
            "cash": self._cash,
            "deposited": self._deposited,
            "starting_balance": self._starting_balance,
            "equity": self._cash + unrealized_total,
            "unrealized": unrealized_total,
            "realized_pnl": realized,
            "fees": fees,
            "fills_total": fills_total,
            "funding_net": funding,
            "bars_processed": int(self.get_control("bars_processed") or 0),
            "positions_count": len(positions),
            "open_positions": open_positions,
            "trades_closed": trade_stats["c"],
            "winning_trades": trade_stats["wins"],
            "losing_trades": trade_stats["losses"],
            "win_rate": (trade_stats["wins"] / trade_stats["c"]) if trade_stats["c"] else 0.0,
            "max_drawdown": max_drawdown,
            "trades_recent": trades_recent,
            "fills_recent": fills_recent,
            "paused": self.get_control("paused") == "1",
            "stop_requested": self.get_control("stop_requested") == "1",
            "tasks": [self.symbol_summary(symbol) for symbol in self.symbols()],
        }

    def snapshot(self, marks: Mapping[str, Decimal | float] | None = None) -> dict[str, Any]:
        status = self.status(marks)
        self.conn.execute(
            "INSERT OR REPLACE INTO equity_curve(ts, equity, cash, realized, fees, funding) "
            "VALUES (?,?,?,?,?,?)",
            (time.time(), status["equity"], status["cash"], status["realized_pnl"],
             status["fees"], status["funding_net"]),
        )
        self.conn.commit()
        return status

    def report(self, marks: Mapping[str, Decimal | float] | None = None) -> dict[str, Any]:
        return self.status(marks)

    def get_control(self, key: str, default: str = "") -> str:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (f"control:{key}",)).fetchone()
        return str(row["value"]) if row else default

    def set_control(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (f"control:{key}", value),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
