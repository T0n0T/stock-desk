"""Dependency-free v2 schema registration; called inside StateStore's transaction."""

import sqlite3

TABLES = ("research_events", "evidence_packages", "action_audits")


def upgrade(con: sqlite3.Connection) -> None:
    """DDL and version marker commit together; never use executescript here."""
    for table in TABLES:
        con.execute(f"""CREATE TABLE IF NOT EXISTS {table} (
            id TEXT PRIMARY KEY, investor TEXT NOT NULL, account TEXT NOT NULL,
            version TEXT NOT NULL, stock TEXT NOT NULL, business_date TEXT NOT NULL,
            available_on TEXT NOT NULL, idempotency_key TEXT NOT NULL,
            request_hash TEXT NOT NULL, payload TEXT NOT NULL,
            UNIQUE(investor, account, version, idempotency_key))""")
        con.execute(
            f"CREATE INDEX IF NOT EXISTS {table}_visibility ON {table} "
            "(investor,account,version,business_date,available_on)"
        )
        for operation in ("UPDATE", "DELETE"):
            con.execute(f"""CREATE TRIGGER IF NOT EXISTS {table}_no_{operation.lower()}
                BEFORE {operation} ON {table} BEGIN
                SELECT RAISE(ABORT, 'immutable investor record'); END""")
    con.execute("UPDATE metadata SET version=2")
