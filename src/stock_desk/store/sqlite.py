"""SQLite 事件仓储。历史查询按业务日期隔离，写入在事务中去重。"""

from __future__ import annotations

import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from stock_desk.contracts import AnalysisBrief
from stock_desk.router.models import (
    InvestorDefinition,
    InvestorStatus,
    OptimizationProposal,
    OptimizationRequest,
    PerformanceSnapshot,
)
from stock_desk.store.schema import SCHEMA, SCHEMA_VERSION

DEFAULT_DB = Path(__file__).resolve().parents[3] / "data/router_state.sqlite3"


def identity(definition: InvestorDefinition) -> tuple[str, str, str]:
    return definition.investor, definition.account_id, definition.strategy_version


class StateStore:
    def __init__(
        self,
        path: Path = DEFAULT_DB,
        *,
        read_only: bool = False,
        temporary_replay: bool = False,
        threaded: bool = False,
    ):
        self.read_only = read_only
        path = Path(path)
        self.temporary_replay = temporary_replay
        if temporary_replay and (
            path.resolve() == DEFAULT_DB.resolve()
            or not path.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
        ):
            raise ValueError("replay requires an explicit temporary store")
        self._missing = read_only and not path.exists()
        if read_only and not self._missing:
            self.con = sqlite3.connect(
                path.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=not threaded
            )
        else:
            if not read_only:
                path.parent.mkdir(parents=True, exist_ok=True)
            self.con = sqlite3.connect(
                ":memory:" if read_only else str(path), check_same_thread=not threaded
            )
        try:
            tables = self.con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            if tables:
                versions = (
                    self.con.execute("SELECT version FROM metadata").fetchall()
                    if ("metadata",) in tables
                    else []
                )
                if versions != [(SCHEMA_VERSION,)]:
                    raise ValueError("unsupported router state schema version")
            elif not read_only:
                self.con.executescript("BEGIN IMMEDIATE;" + SCHEMA + "COMMIT;")
            elif not self._missing:
                raise ValueError("unsupported router state schema version")
            self.con.execute("PRAGMA foreign_keys=ON")
        except (ValueError, sqlite3.Error):
            self.con.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.con.close()

    def copy_as_of(self, target: StateStore, as_of: date) -> None:
        """Copy only records visible on or before ``as_of`` into an empty writable target store."""
        target._writable()
        if self._missing:
            return
        cutoff = str(as_of)
        with self.transaction(write=False), target.transaction():
            for table, query, params in (
                ("snapshots", "SELECT * FROM snapshots WHERE day <= ?", (cutoff,)),
                ("requests", "SELECT * FROM requests WHERE day <= ?", (cutoff,)),
                (
                    "proposals",
                    (
                        "SELECT p.* FROM proposals p JOIN requests r ON r.id = p.request_id "
                        "WHERE r.day <= ? AND p.day <= ?"
                    ),
                    (cutoff, cutoff),
                ),
                ("statuses", "SELECT * FROM statuses WHERE day <= ?", (cutoff,)),
                ("paper_events", "SELECT * FROM paper_events WHERE day <= ?", (cutoff,)),
                ("paper_marks", "SELECT * FROM paper_marks WHERE day <= ?", (cutoff,)),
                (
                    "analysis_briefs",
                    "SELECT * FROM analysis_briefs WHERE business_date <= ? AND available_on <= ?",
                    (cutoff, cutoff),
                ),
                (
                    "research_events",
                    "SELECT * FROM research_events WHERE business_date <= ? AND available_on <= ?",
                    (cutoff, cutoff),
                ),
                (
                    "evidence_packages",
                    "SELECT * FROM evidence_packages WHERE business_date <= ? AND available_on <= ?",
                    (cutoff, cutoff),
                ),
                (
                    "action_audits",
                    "SELECT * FROM action_audits WHERE business_date <= ? AND available_on <= ?",
                    (cutoff, cutoff),
                ),
            ):
                rows = self.con.execute(query, params).fetchall()
                if not rows:
                    continue
                placeholders = ",".join("?" for _ in rows[0])
                target.con.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)

    def _writable(self):
        if self.read_only:
            raise ValueError("read-only state store")

    @contextmanager
    def transaction(self, *, write: bool = True):
        """Hold a consistent report view; serialize read-check-write operations."""
        if write:
            self._writable()
        if self.con.in_transaction:
            yield
            return
        self.con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        with self.con:
            yield

    def import_snapshots(self, snapshots: list[PerformanceSnapshot]) -> int:
        self._writable()
        added = 0
        with self.transaction():
            for s in snapshots:
                key = (
                    s.investor,
                    s.account_id,
                    s.strategy_version,
                    s.source,
                    s.trade_date.isoformat(),
                )
                row = self.con.execute(
                    "SELECT payload FROM snapshots WHERE investor=? AND account=? AND version=? "
                    "AND source=? AND day=?",
                    key,
                ).fetchone()
                if row:
                    if PerformanceSnapshot.model_validate_json(row[0]) != s:
                        raise ValueError(f"snapshot conflict: {key}")
                    continue
                self.con.execute(
                    "INSERT INTO snapshots VALUES (?,?,?,?,?,?)", (*key, s.model_dump_json())
                )
                added += 1
        return added

    def snapshots(self, definition: InvestorDefinition, as_of: date) -> list[PerformanceSnapshot]:
        if self._missing:
            return []
        rows = self.con.execute(
            "SELECT payload FROM snapshots WHERE investor=? AND account=? AND version=? "
            "AND source='paper' AND day<=? ORDER BY day",
            (*identity(definition), str(as_of)),
        )
        return [PerformanceSnapshot.model_validate_json(r[0]) for r in rows]

    def requests(self, definition: InvestorDefinition, as_of: date) -> list[OptimizationRequest]:
        if self._missing:
            return []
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
                request = request.model_copy(
                    update={
                        "proposal": OptimizationProposal.model_validate_json(proposal_json),
                    }
                )
            result.append(request)
        return result

    def request(self, request_id: str) -> OptimizationRequest:
        if self._missing:
            raise ValueError(f"unknown optimization request: {request_id}")
        row = self.con.execute(
            "SELECT r.payload, p.payload FROM requests r "
            "LEFT JOIN proposals p ON p.request_id = r.id WHERE r.id=?",
            (request_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"unknown optimization request: {request_id}")
        request = OptimizationRequest.model_validate_json(row[0])
        if row[1] is None:
            return request
        return request.model_copy(
            update={"proposal": OptimizationProposal.model_validate_json(row[1])}
        )

    def create_request(self, request: OptimizationRequest) -> OptimizationRequest:
        with self.transaction():
            row = self.con.execute(
                "SELECT payload FROM requests WHERE id=?", (request.request_id,)
            ).fetchone()
            if row:
                existing = OptimizationRequest.model_validate_json(row[0])
                if existing != request:
                    raise ValueError("optimization request ID conflict")
                return existing
            future = self.con.execute(
                "SELECT 1 FROM requests WHERE investor=? AND account=? AND version=? AND day>?",
                (
                    request.investor,
                    request.account_id,
                    request.strategy_version,
                    str(request.created_on),
                ),
            ).fetchone()
            if future:
                raise ValueError("later review requests exist; replay history with --dry-run")
            self.con.execute(
                "INSERT INTO requests VALUES (?,?,?,?,?,?)",
                (
                    request.request_id,
                    request.investor,
                    request.account_id,
                    request.strategy_version,
                    str(request.created_on),
                    request.model_dump_json(),
                ),
            )
        return request

    def answer(self, proposal: OptimizationProposal):
        self._writable()
        with self.transaction():
            request = self.request(proposal.request_id)
            if (proposal.investor, proposal.account_id, proposal.strategy_version) != (
                request.investor,
                request.account_id,
                request.strategy_version,
            ):
                raise ValueError("proposal identity does not match request")
            if proposal.submitted_on < request.created_on:
                raise ValueError("proposal precedes request")
            old = self.con.execute(
                "SELECT payload FROM proposals WHERE request_id=?", (proposal.request_id,)
            ).fetchone()
            if old:
                if OptimizationProposal.model_validate_json(old[0]) != proposal:
                    raise ValueError("proposal conflict")
                return
            self.con.execute(
                "INSERT INTO proposals VALUES (?,?,?)",
                (
                    proposal.request_id,
                    str(proposal.submitted_on),
                    proposal.model_dump_json(),
                ),
            )

    def save_status(self, definition: InvestorDefinition, status: InvestorStatus):
        with self.transaction():
            self.con.execute(
                "INSERT OR REPLACE INTO statuses VALUES (?,?,?,?,?)",
                (
                    *identity(definition),
                    str(status.as_of),
                    status.model_dump_json(),
                ),
            )

    def save_brief(self, run_id: str, brief: AnalysisBrief, available_on: date) -> None:
        if available_on < brief.trade_date or any(
            evidence.trade_date > brief.trade_date for evidence in brief.db_evidence
        ):
            raise ValueError("analysis brief contains future evidence or invalid availability")
        with self.transaction():
            existing = self.con.execute(
                "SELECT available_on,payload FROM analysis_briefs WHERE run_id=? AND stock=?",
                (run_id, brief.ts_code),
            ).fetchone()
            if existing:
                if existing != (str(available_on), brief.model_dump_json()):
                    raise ValueError(
                        "analysis brief already saved for this run; refusing different content"
                    )
                return
            self.con.execute(
                "INSERT INTO analysis_briefs VALUES (?,?,?,?,?)",
                (
                    run_id,
                    brief.ts_code,
                    str(brief.trade_date),
                    str(available_on),
                    brief.model_dump_json(),
                ),
            )
