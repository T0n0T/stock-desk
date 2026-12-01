"""Dedicated append-only SQLite store for the paper broker."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Self

from stock_desk.broker.models import BrokerOrder, ExecutionReceipt, OrderEvent
from stock_desk.investor.models import InvestorScope
from stock_desk.store.repository import scope_key

DEFAULT_BROKER_DB = Path(__file__).resolve().parents[3] / "data/broker_state.sqlite3"
BROKER_SCHEMA_VERSION = 1

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS broker_metadata (version INTEGER NOT NULL);
INSERT INTO broker_metadata SELECT {BROKER_SCHEMA_VERSION}
 WHERE NOT EXISTS (SELECT 1 FROM broker_metadata);

CREATE TABLE IF NOT EXISTS broker_orders (
    id TEXT PRIMARY KEY NOT NULL,
    investor TEXT NOT NULL,
    account TEXT NOT NULL,
    version TEXT NOT NULL,
    day TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS broker_order_scope ON broker_orders(investor, account, version, day);

CREATE TABLE IF NOT EXISTS broker_receipts (
    id TEXT PRIMARY KEY NOT NULL,
    order_id TEXT NOT NULL UNIQUE REFERENCES broker_orders(id),
    day TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS broker_receipt_day ON broker_receipts(day);

CREATE TABLE IF NOT EXISTS broker_order_events (
    id TEXT PRIMARY KEY NOT NULL,
    order_id TEXT NOT NULL REFERENCES broker_orders(id),
    receipt_id TEXT UNIQUE REFERENCES broker_receipts(id),
    day TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS broker_event_order ON broker_order_events(order_id, day);
"""

for _table, _link in (
    ("broker_orders", None),
    ("broker_order_events", "receipt_id"),
    ("broker_receipts", "order_id"),
):
    for _operation in ("UPDATE", "DELETE"):
        _SCHEMA += f"""
CREATE TRIGGER IF NOT EXISTS {_table}_no_{_operation.lower()}
BEFORE {_operation} ON {_table} BEGIN
    SELECT RAISE(ABORT, 'immutable broker record');
END;
"""
    _duplicate = f" OR {_link}=NEW.{_link}" if _link else ""
    _SCHEMA += f"""
CREATE TRIGGER IF NOT EXISTS {_table}_no_replace
BEFORE INSERT ON {_table}
WHEN EXISTS (SELECT 1 FROM {_table} WHERE id=NEW.id{_duplicate})
BEGIN
    SELECT RAISE(ABORT, 'immutable broker record');
END;
"""

_SCOPE = "o.investor=? AND o.account=? AND o.version=?"


class BrokerStore:
    def __init__(
        self,
        path: Path = DEFAULT_BROKER_DB,
        *,
        read_only: bool = False,
        threaded: bool = False,
    ):
        self.path = Path(path)
        self.read_only = read_only
        self._missing = read_only and not self.path.exists()
        if read_only:
            database = ":memory:" if self._missing else self.path.resolve().as_uri() + "?mode=ro"
            self.con = sqlite3.connect(database, uri=True, check_same_thread=not threaded)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.con = sqlite3.connect(self.path, check_same_thread=not threaded)
        try:
            self.con.execute("PRAGMA foreign_keys=ON")
            self.con.execute("PRAGMA recursive_triggers=ON")
            if self._missing:
                return
            tables = {
                row[0]
                for row in self.con.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if not tables and not read_only:
                self.con.executescript("BEGIN IMMEDIATE;" + _SCHEMA + "COMMIT;")
            elif "broker_metadata" not in tables or self.con.execute(
                "SELECT version FROM broker_metadata"
            ).fetchall() != [(BROKER_SCHEMA_VERSION,)]:
                raise ValueError("unsupported broker database schema")
        except (ValueError, sqlite3.Error):
            self.con.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_) -> None:
        self.con.close()

    @contextmanager
    def transaction(self, *, write: bool = True):
        if write and self.read_only:
            raise ValueError("read-only broker store")
        if self.con.in_transaction:
            yield
            return
        self.con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        with self.con:
            yield

    def existing_submission(self, order_id: str, request_hash: str) -> BrokerOrder | None:
        row = self.con.execute(
            "SELECT request_hash,payload FROM broker_orders WHERE id=?", (order_id,)
        ).fetchone()
        if row is None:
            return None
        if row[0] != request_hash:
            raise ValueError(f"broker order idempotency conflict: {order_id}")
        return BrokerOrder.model_validate_json(row[1])

    def save_order(self, order: BrokerOrder, request_hash: str) -> BrokerOrder:
        with self.transaction():
            old = self.existing_submission(order.order_id, request_hash)
            if old is not None:
                if old != order:
                    raise ValueError(f"broker order conflict: {order.order_id}")
                return old
            self.con.execute(
                "INSERT INTO broker_orders VALUES (?,?,?,?,?,?,?)",
                (
                    order.order_id,
                    *scope_key(order.scope),
                    order.submitted_on.isoformat(),
                    request_hash,
                    order.model_dump_json(),
                ),
            )
            return order

    def save_event(self, event: OrderEvent) -> OrderEvent:
        with self.transaction():
            old = self.con.execute(
                "SELECT payload FROM broker_order_events WHERE id=?", (event.event_id,)
            ).fetchone()
            if old:
                if OrderEvent.model_validate_json(old[0]) != event:
                    raise ValueError(f"broker event conflict: {event.event_id}")
                return event
            self.con.execute(
                "INSERT INTO broker_order_events VALUES (?,?,?,?,?)",
                (
                    event.event_id,
                    event.order_id,
                    event.receipt_id,
                    event.occurred_on.isoformat(),
                    event.model_dump_json(),
                ),
            )
            return event

    def save_receipt(self, receipt: ExecutionReceipt) -> ExecutionReceipt:
        if receipt.status != "matched" or receipt.ledger_key is not None:
            raise ValueError("receipt must be appended before settlement")
        with self.transaction():
            old = self.con.execute(
                "SELECT payload FROM broker_receipts WHERE order_id=?", (receipt.order_id,)
            ).fetchone()
            if old:
                if ExecutionReceipt.model_validate_json(old[0]) != receipt:
                    raise ValueError(f"broker receipt conflict: {receipt.receipt_id}")
                return receipt
            self.con.execute(
                "INSERT INTO broker_receipts VALUES (?,?,?,?)",
                (
                    receipt.receipt_id,
                    receipt.order_id,
                    receipt.trade_date.isoformat(),
                    receipt.model_dump_json(),
                ),
            )
            return receipt

    def orders(
        self,
        as_of: date | None = None,
        *,
        scope: InvestorScope | None = None,
        order_id: str | None = None,
    ) -> tuple[BrokerOrder, ...]:
        if self._missing:
            return ()
        day = (as_of or date.max).isoformat()
        sql = """
            SELECT o.payload, e.payload FROM broker_orders o
            LEFT JOIN broker_order_events e ON e.rowid=(
                SELECT rowid FROM broker_order_events
                WHERE order_id=o.id AND day<=? ORDER BY day DESC, rowid DESC LIMIT 1
            )
            WHERE o.day<=?
        """
        params = [day, day]
        if scope is not None:
            sql += " AND " + _SCOPE
            params.extend(scope_key(scope))
        if order_id is not None:
            sql += " AND o.id=?"
            params.append(order_id)
        orders = []
        for raw_order, raw_event in self.con.execute(sql + " ORDER BY o.day,o.rowid", params):
            order = BrokerOrder.model_validate_json(raw_order)
            if raw_event is not None:
                order = order.with_event(OrderEvent.model_validate_json(raw_event))
            orders.append(order)
        return tuple(orders)

    def receipts(
        self, as_of: date | None = None, *, scope: InvestorScope | None = None
    ) -> tuple[ExecutionReceipt, ...]:
        if self._missing:
            return ()
        sql = """
            SELECT r.payload, e.payload FROM broker_receipts r
            JOIN broker_orders o ON o.id=r.order_id
            LEFT JOIN broker_order_events e ON e.receipt_id=r.id AND e.day<=?
            WHERE r.day<=?
        """
        day = (as_of or date.max).isoformat()
        params = [day, day]
        if scope is not None:
            sql += " AND " + _SCOPE
            params.extend(scope_key(scope))
        receipts = []
        for raw_receipt, raw_event in self.con.execute(sql + " ORDER BY r.day,r.rowid", params):
            receipt = ExecutionReceipt.model_validate_json(raw_receipt)
            if raw_event is not None:
                receipt = receipt.with_event(OrderEvent.model_validate_json(raw_event))
            receipts.append(receipt)
        return tuple(receipts)

    def events(self, order_id: str) -> tuple[OrderEvent, ...]:
        if self._missing:
            return ()
        return tuple(
            OrderEvent.model_validate_json(row[0])
            for row in self.con.execute(
                "SELECT payload FROM broker_order_events WHERE order_id=? ORDER BY day,rowid",
                (order_id,),
            )
        )

    def require_chronological(self, scope: InvestorScope, as_of: date) -> None:
        if self.con.execute(
            f"""SELECT 1 FROM broker_orders o WHERE {_SCOPE} AND
            (o.day>? OR EXISTS(
                SELECT 1 FROM broker_order_events e WHERE e.order_id=o.id AND e.day>?
            ) OR EXISTS(
                SELECT 1 FROM broker_receipts r WHERE r.order_id=o.id AND r.day>?
            )) LIMIT 1""",
            (*scope_key(scope), as_of.isoformat(), as_of.isoformat(), as_of.isoformat()),
        ).fetchone():
            raise ValueError("broker writes must follow chronological dates within an account")
