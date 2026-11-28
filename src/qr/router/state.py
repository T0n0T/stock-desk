"""SQLite 事件仓储。历史查询按业务日期隔离，写入在事务中去重。"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

from qr.router.models import (
    InvestorDefinition,
    InvestorStatus,
    OptimizationProposal,
    OptimizationRequest,
    PerformanceSnapshot,
)

DEFAULT_DB = Path(__file__).resolve().parents[3] / "data/router_state.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (version INTEGER NOT NULL);
INSERT INTO metadata SELECT 1 WHERE NOT EXISTS (SELECT 1 FROM metadata);
CREATE TABLE IF NOT EXISTS snapshots (
 investor TEXT, account TEXT, version TEXT, source TEXT, day TEXT, payload TEXT NOT NULL,
 PRIMARY KEY(investor, account, version, source, day));
CREATE TABLE IF NOT EXISTS requests (
 id TEXT PRIMARY KEY, investor TEXT, account TEXT, version TEXT, day TEXT,
 payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS proposals (
 request_id TEXT PRIMARY KEY REFERENCES requests(id), day TEXT, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS statuses (
 investor TEXT, account TEXT, version TEXT, day TEXT, payload TEXT NOT NULL,
 PRIMARY KEY(investor, account, version, day));
"""


def identity(definition: InvestorDefinition) -> tuple[str, str, str]:
    return definition.investor, definition.account_id, definition.strategy_version


class StateStore:
    def __init__(self, path: Path = DEFAULT_DB, *, read_only: bool = False):
        self.read_only = read_only
        path = Path(path)
        if read_only and path.exists():
            self.con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            if not read_only:
                path.parent.mkdir(parents=True, exist_ok=True)
            self.con = sqlite3.connect(":memory:" if read_only else str(path))
            self.con.executescript(SCHEMA)
        self.con.execute("PRAGMA foreign_keys=ON")
        if self.con.execute("SELECT version FROM metadata").fetchall() != [(1,)]:
            self.con.close()
            raise ValueError("unsupported router state schema version")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.con.close()

    def _writable(self):
        if self.read_only:
            raise ValueError("read-only state store")

    def import_snapshots(self, snapshots: list[PerformanceSnapshot]) -> int:
        self._writable()
        added = 0
        with self.con:
            for s in snapshots:
                key = (s.investor, s.account_id, s.strategy_version, s.source,
                       s.trade_date.isoformat())
                row = self.con.execute(
                    "SELECT payload FROM snapshots WHERE investor=? AND account=? AND version=? "
                    "AND source=? AND day=?", key,
                ).fetchone()
                if row:
                    if PerformanceSnapshot.model_validate_json(row[0]) != s:
                        raise ValueError(f"snapshot conflict: {key}")
                    continue
                self.con.execute("INSERT INTO snapshots VALUES (?,?,?,?,?,?)",
                                 (*key, s.model_dump_json()))
                added += 1
        return added

    def snapshots(self, definition: InvestorDefinition, as_of: date) -> list[PerformanceSnapshot]:
        rows = self.con.execute(
            "SELECT payload FROM snapshots WHERE investor=? AND account=? AND version=? "
            "AND source='paper' AND day<=? ORDER BY day", (*identity(definition), str(as_of)),
        )
        return [PerformanceSnapshot.model_validate_json(r[0]) for r in rows]

    def requests(self, definition: InvestorDefinition, as_of: date) -> list[OptimizationRequest]:
        rows = self.con.execute(
            "SELECT r.payload, p.day, p.payload FROM requests r "
            "LEFT JOIN proposals p ON r.id=p.request_id "
            "WHERE r.investor=? AND r.account=? AND r.version=? AND r.day<=? ORDER BY r.day, r.id",
            (*identity(definition), str(as_of)),
        )
        result = []
        for payload, proposal_day, proposal_json in rows:
            request = OptimizationRequest.model_validate_json(payload)
            if proposal_day and proposal_day <= str(as_of):
                request = request.model_copy(update={
                    "proposal": OptimizationProposal.model_validate_json(proposal_json),
                })
            result.append(request)
        return result

    def request(self, request_id: str) -> OptimizationRequest:
        row = self.con.execute("SELECT payload FROM requests WHERE id=?", (request_id,)).fetchone()
        if not row:
            raise ValueError(f"unknown optimization request: {request_id}")
        return OptimizationRequest.model_validate_json(row[0])

    def answer(self, proposal: OptimizationProposal):
        self._writable()
        with self.con:
            request = self.request(proposal.request_id)
            if (proposal.investor, proposal.account_id, proposal.strategy_version) != (
                request.investor, request.account_id, request.strategy_version
            ):
                raise ValueError("proposal identity does not match request")
            if proposal.submitted_on < request.created_on:
                raise ValueError("proposal precedes request")
            old = self.con.execute("SELECT payload FROM proposals WHERE request_id=?",
                                   (proposal.request_id,)).fetchone()
            if old:
                if OptimizationProposal.model_validate_json(old[0]) != proposal:
                    raise ValueError("proposal conflict")
                return
            self.con.execute("INSERT INTO proposals VALUES (?,?,?)", (
                proposal.request_id, str(proposal.submitted_on), proposal.model_dump_json(),
            ))

    def save_status(self, definition: InvestorDefinition, status: InvestorStatus):
        self._writable()
        self.con.execute("INSERT OR REPLACE INTO statuses VALUES (?,?,?,?,?)", (
            *identity(definition), str(status.as_of), status.model_dump_json(),
        ))
