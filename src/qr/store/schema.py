"""Single SQLite schema for research, investor state, and the paper ledger."""

SCHEMA_VERSION = 4
TABLES = ("research_events", "evidence_packages", "action_audits")

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS metadata (version INTEGER NOT NULL);
INSERT INTO metadata SELECT {SCHEMA_VERSION} WHERE NOT EXISTS (SELECT 1 FROM metadata);
CREATE TABLE IF NOT EXISTS snapshots (
 investor TEXT, account TEXT, version TEXT, source TEXT, day TEXT, payload TEXT NOT NULL,
 PRIMARY KEY(investor, account, version, source, day));
CREATE TABLE IF NOT EXISTS requests (
 id TEXT PRIMARY KEY, investor TEXT, account TEXT, version TEXT, day TEXT, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS proposals (
 request_id TEXT PRIMARY KEY REFERENCES requests(id), day TEXT, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS statuses (
 investor TEXT, account TEXT, version TEXT, day TEXT, payload TEXT NOT NULL,
 PRIMARY KEY(investor, account, version, day));
CREATE TABLE IF NOT EXISTS paper_events (
 sequence INTEGER PRIMARY KEY, investor TEXT NOT NULL, account TEXT NOT NULL,
 version TEXT NOT NULL, day TEXT NOT NULL, key TEXT NOT NULL,
 kind TEXT NOT NULL CHECK(kind IN ('cash', 'fill')), payload TEXT NOT NULL,
 UNIQUE(investor,account,version,key));
CREATE INDEX IF NOT EXISTS paper_events_by_day ON paper_events
 (investor,account,version,day,sequence);
CREATE TABLE IF NOT EXISTS paper_marks (
 investor TEXT NOT NULL, account TEXT NOT NULL, version TEXT NOT NULL,
 day TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(investor,account,version,day));
CREATE TABLE IF NOT EXISTS analysis_briefs (
 run_id TEXT NOT NULL, stock TEXT NOT NULL, business_date TEXT NOT NULL,
 available_on TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(run_id,stock));
"""

for table in TABLES:
    SCHEMA += f"""CREATE TABLE IF NOT EXISTS {table} (
      id TEXT PRIMARY KEY, investor TEXT NOT NULL, account TEXT NOT NULL,
      version TEXT NOT NULL, stock TEXT NOT NULL, business_date TEXT NOT NULL,
      available_on TEXT NOT NULL, idempotency_key TEXT NOT NULL,
      request_hash TEXT NOT NULL, payload TEXT NOT NULL,
      UNIQUE(investor,account,version,idempotency_key));
      CREATE INDEX IF NOT EXISTS {table}_visibility ON {table}
      (investor,account,version,business_date,available_on);"""

for table in (
    *TABLES,
    "paper_events",
    "paper_marks",
    "snapshots",
    "requests",
    "proposals",
    "analysis_briefs",
):
    for operation in ("UPDATE", "DELETE"):
        SCHEMA += f"""CREATE TRIGGER IF NOT EXISTS {table}_no_{operation.lower()}
          BEFORE {operation} ON {table} BEGIN
          SELECT RAISE(ABORT, 'immutable {"investor" if table in TABLES else "state"} record'); END;"""
