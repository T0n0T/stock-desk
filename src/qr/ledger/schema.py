"""Register v3 DDL inside the StateStore migration transaction."""

import sqlite3


def upgrade(con: sqlite3.Connection) -> None:
    con.execute("""CREATE TABLE paper_events (
        sequence INTEGER PRIMARY KEY, investor TEXT NOT NULL, account TEXT NOT NULL,
        version TEXT NOT NULL, day TEXT NOT NULL, key TEXT NOT NULL,
        kind TEXT NOT NULL CHECK(kind IN ('cash', 'fill')), payload TEXT NOT NULL,
        UNIQUE(investor,account,version,key))""")
    con.execute("""CREATE INDEX paper_events_by_day ON paper_events
        (investor,account,version,day,sequence)""")
    con.execute("""CREATE TABLE paper_marks (
        investor TEXT NOT NULL, account TEXT NOT NULL, version TEXT NOT NULL,
        day TEXT NOT NULL, payload TEXT NOT NULL,
        PRIMARY KEY(investor,account,version,day))""")
    for table in ("paper_events", "paper_marks", "snapshots"):
        for operation in ("UPDATE", "DELETE"):
            con.execute(f"""CREATE TRIGGER {table}_no_{operation.lower()}
                BEFORE {operation} ON {table} BEGIN
                SELECT RAISE(ABORT, 'immutable ledger record'); END""")
    con.execute("UPDATE metadata SET version=3")
