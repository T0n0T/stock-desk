"""Append-only SQLite repository for evolution hypotheses, experiments, and approvals.

Stored in a dedicated, isolated SQLite file (or alongside a temporary test DB)
with `NO UPDATE / NO DELETE` triggers so evolution audit trails are immutable
and never disturb `data/router_state.sqlite3` schema v4.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import tempfile
from collections.abc import Collection
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Self

from stock_desk.evolution.models import (
    ApprovalDecision,
    EvolutionAdvisory,
    EvolutionExperiment,
    EvolutionHypothesis,
    ProbationObservation,
    ProbationRecord,
    ProbationSettlement,
    ProbationStatusEvent,
    evolution_id,
)
from stock_desk.investor.models import InvestorScope

EVOLUTION_SCHEMA_VERSION = 1

EVOLUTION_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS evolution_metadata (version INTEGER NOT NULL);
INSERT INTO evolution_metadata SELECT {EVOLUTION_SCHEMA_VERSION}
 WHERE NOT EXISTS (SELECT 1 FROM evolution_metadata);

CREATE TABLE IF NOT EXISTS evolution_hypotheses (
    id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    investor TEXT NOT NULL,
    account TEXT NOT NULL,
    version TEXT NOT NULL,
    created_on TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evo_hyp_req ON evolution_hypotheses (request_id, investor);

CREATE TABLE IF NOT EXISTS evolution_experiments (
    id TEXT PRIMARY KEY,
    hypothesis_id TEXT NOT NULL REFERENCES evolution_hypotheses(id),
    request_id TEXT NOT NULL,
    investor TEXT NOT NULL,
    account TEXT NOT NULL,
    version TEXT NOT NULL,
    evaluated_on TEXT NOT NULL,
    verdict TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evo_exp_hyp ON evolution_experiments (hypothesis_id, evaluated_on);

CREATE TABLE IF NOT EXISTS evolution_approvals (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES evolution_experiments(id),
    hypothesis_id TEXT NOT NULL REFERENCES evolution_hypotheses(id),
    request_id TEXT NOT NULL,
    investor TEXT NOT NULL,
    decided_on TEXT NOT NULL,
    action TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evo_app_exp ON evolution_approvals (experiment_id, decided_on);

CREATE TABLE IF NOT EXISTS evolution_advisories (
    id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    investor TEXT NOT NULL,
    account TEXT NOT NULL,
    version TEXT NOT NULL,
    created_on TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evo_adv_req ON evolution_advisories (request_id, investor, created_on);

CREATE TABLE IF NOT EXISTS evolution_probations (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL UNIQUE REFERENCES evolution_experiments(id),
    request_id TEXT NOT NULL,
    investor TEXT NOT NULL,
    account TEXT NOT NULL,
    version TEXT NOT NULL,
    started_on TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evo_prob_scope ON evolution_probations (investor, started_on);

CREATE TABLE IF NOT EXISTS evolution_probation_observations (
    id TEXT PRIMARY KEY,
    probation_id TEXT NOT NULL REFERENCES evolution_probations(id),
    trade_date TEXT NOT NULL,
    payload TEXT NOT NULL,
    UNIQUE(probation_id, trade_date)
);

CREATE TABLE IF NOT EXISTS evolution_probation_events (
    id TEXT PRIMARY KEY,
    probation_id TEXT NOT NULL REFERENCES evolution_probations(id),
    event_date TEXT NOT NULL,
    status TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evo_prob_event ON evolution_probation_events (probation_id, event_date);

CREATE TABLE IF NOT EXISTS evolution_probation_settlements (
    probation_id TEXT NOT NULL REFERENCES evolution_probations(id),
    source_trade_date TEXT NOT NULL,
    ts_code TEXT NOT NULL,
    horizon_days INTEGER NOT NULL,
    settled_on TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (probation_id, source_trade_date, ts_code, horizon_days)
);
CREATE INDEX IF NOT EXISTS evo_prob_settle ON evolution_probation_settlements (probation_id, settled_on);

CREATE TABLE IF NOT EXISTS evolution_work_events (
    id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    investor TEXT NOT NULL,
    account TEXT NOT NULL,
    version TEXT NOT NULL,
    event_date TEXT NOT NULL,
    status TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evo_work_req ON evolution_work_events (request_id, event_date);
"""

for _tbl in (
    "evolution_hypotheses",
    "evolution_experiments",
    "evolution_approvals",
    "evolution_advisories",
    "evolution_probations",
    "evolution_probation_observations",
    "evolution_probation_events",
    "evolution_probation_settlements",
    "evolution_work_events",
):
    for _op in ("UPDATE", "DELETE"):
        EVOLUTION_SCHEMA += f"""
CREATE TRIGGER IF NOT EXISTS {_tbl}_no_{_op.lower()}
BEFORE {_op} ON {_tbl} BEGIN
    SELECT RAISE(ABORT, 'immutable evolution record');
END;
"""

DEFAULT_EVOLUTION_DB = Path(__file__).resolve().parents[3] / "data/evolution_state.sqlite3"


class EvolutionStore:
    """Append-only SQLite store for post-reflection evolution artifacts."""

    def __init__(
        self,
        path: Path = DEFAULT_EVOLUTION_DB,
        *,
        read_only: bool = False,
        temporary_replay: bool = False,
        threaded: bool = False,
    ) -> None:
        self.path = Path(path)
        self.read_only = read_only
        self.temporary_replay = temporary_replay
        if temporary_replay and (
            self.path.resolve() == DEFAULT_EVOLUTION_DB.resolve()
            or not self.path.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
        ):
            raise ValueError("replay requires an explicit temporary evolution store")
        self._missing = read_only and not self.path.exists()
        if read_only and not self._missing:
            self.con = sqlite3.connect(
                self.path.resolve().as_uri() + "?mode=ro",
                uri=True,
                check_same_thread=not threaded,
            )
        else:
            if not read_only:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            self.con = sqlite3.connect(
                ":memory:" if read_only else str(self.path),
                check_same_thread=not threaded,
            )
        try:
            self.con.execute("PRAGMA foreign_keys=ON")
            self.con.execute("PRAGMA recursive_triggers=ON")
            tables = {
                row[0]
                for row in self.con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "evolution_metadata" in tables:
                versions = self.con.execute("SELECT version FROM evolution_metadata").fetchall()
                if versions != [(EVOLUTION_SCHEMA_VERSION,)]:
                    raise ValueError("unsupported evolution schema version")
            elif not read_only:
                self.con.executescript("BEGIN IMMEDIATE;" + EVOLUTION_SCHEMA + "COMMIT;")
            elif not self._missing and tables:
                raise ValueError("unsupported evolution schema version")
            if not read_only and "evolution_metadata" in tables:
                self.con.executescript("BEGIN IMMEDIATE;" + EVOLUTION_SCHEMA + "COMMIT;")
            if not read_only:
                tables = {
                    row[0]
                    for row in self.con.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
            self._tables: frozenset[str] = frozenset() if self._missing else frozenset(tables)
        except (ValueError, sqlite3.Error):
            self.con.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_) -> None:
        self.con.close()

    def _writable(self) -> None:
        if self.read_only:
            raise ValueError("read-only evolution store")

    def _has_table(self, table: str) -> bool:
        return not self._missing and table in self._tables

    def copy_as_of(self, target: EvolutionStore, as_of: dt.date) -> None:
        """Copy only records visible on or before ``as_of`` into an empty writable target store."""
        target._writable()
        if self._missing:
            return
        cutoff = as_of.isoformat()
        with self.transaction(write=False), target.transaction():
            for table, query, params in (
                (
                    "evolution_hypotheses",
                    "SELECT * FROM evolution_hypotheses WHERE created_on <= ?",
                    (cutoff,),
                ),
                (
                    "evolution_experiments",
                    (
                        "SELECT e.* FROM evolution_experiments e "
                        "JOIN evolution_hypotheses h ON h.id = e.hypothesis_id "
                        "WHERE h.created_on <= ? AND e.evaluated_on <= ?"
                    ),
                    (cutoff, cutoff),
                ),
                (
                    "evolution_approvals",
                    (
                        "SELECT a.* FROM evolution_approvals a "
                        "JOIN evolution_experiments e ON e.id = a.experiment_id "
                        "JOIN evolution_hypotheses h ON h.id = a.hypothesis_id "
                        "WHERE h.created_on <= ? AND e.evaluated_on <= ? AND a.decided_on <= ?"
                    ),
                    (cutoff, cutoff, cutoff),
                ),
                (
                    "evolution_advisories",
                    "SELECT * FROM evolution_advisories WHERE created_on <= ?",
                    (cutoff,),
                ),
                (
                    "evolution_probations",
                    (
                        "SELECT p.* FROM evolution_probations p "
                        "JOIN evolution_experiments e ON e.id = p.experiment_id "
                        "JOIN evolution_hypotheses h ON h.id = e.hypothesis_id "
                        "WHERE h.created_on <= ? AND e.evaluated_on <= ? AND p.started_on <= ?"
                    ),
                    (cutoff, cutoff, cutoff),
                ),
                (
                    "evolution_probation_observations",
                    (
                        "SELECT o.* FROM evolution_probation_observations o "
                        "JOIN evolution_probations p ON p.id = o.probation_id "
                        "JOIN evolution_experiments e ON e.id = p.experiment_id "
                        "JOIN evolution_hypotheses h ON h.id = e.hypothesis_id "
                        "WHERE h.created_on <= ? AND e.evaluated_on <= ? "
                        "AND p.started_on <= ? AND o.trade_date <= ?"
                    ),
                    (cutoff, cutoff, cutoff, cutoff),
                ),
                (
                    "evolution_probation_events",
                    (
                        "SELECT ev.* FROM evolution_probation_events ev "
                        "JOIN evolution_probations p ON p.id = ev.probation_id "
                        "JOIN evolution_experiments e ON e.id = p.experiment_id "
                        "JOIN evolution_hypotheses h ON h.id = e.hypothesis_id "
                        "WHERE h.created_on <= ? AND e.evaluated_on <= ? "
                        "AND p.started_on <= ? AND ev.event_date <= ? "
                        "ORDER BY ev.rowid ASC"
                    ),
                    (cutoff, cutoff, cutoff, cutoff),
                ),
                (
                    "evolution_probation_settlements",
                    (
                        "SELECT s.* FROM evolution_probation_settlements s "
                        "JOIN evolution_probations p ON p.id = s.probation_id "
                        "JOIN evolution_experiments e ON e.id = p.experiment_id "
                        "JOIN evolution_hypotheses h ON h.id = e.hypothesis_id "
                        "WHERE h.created_on <= ? AND e.evaluated_on <= ? "
                        "AND p.started_on <= ? AND s.settled_on <= ?"
                    ),
                    (cutoff, cutoff, cutoff, cutoff),
                ),
                (
                    "evolution_work_events",
                    (
                        "SELECT * FROM evolution_work_events "
                        "WHERE event_date <= ? ORDER BY rowid ASC"
                    ),
                    (cutoff,),
                ),
            ):
                if not self._has_table(table):
                    continue
                rows = self.con.execute(query, params).fetchall()
                if not rows:
                    continue
                placeholders = ",".join("?" for _ in rows[0])
                target.con.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)

    @contextmanager
    def transaction(self, *, write: bool = True):
        if write:
            self._writable()
        if self.con.in_transaction:
            yield
            return
        self.con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        with self.con:
            yield

    # ── Hypotheses ──

    def save_hypothesis(self, hypothesis: EvolutionHypothesis) -> EvolutionHypothesis:
        self._writable()
        payload = hypothesis.model_dump_json()
        with self.transaction():
            row = self.con.execute(
                "SELECT payload FROM evolution_hypotheses WHERE id = ?",
                (hypothesis.hypothesis_id,),
            ).fetchone()
            if row is not None:
                existing = EvolutionHypothesis.model_validate_json(row[0])
                if existing != hypothesis:
                    raise ValueError(f"hypothesis conflict: {hypothesis.hypothesis_id}")
                return existing
            self.con.execute(
                "INSERT INTO evolution_hypotheses "
                "(id, request_id, investor, account, version, created_on, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    hypothesis.hypothesis_id,
                    hypothesis.request_id,
                    hypothesis.scope.investor,
                    hypothesis.scope.account_id,
                    hypothesis.scope.strategy_version,
                    hypothesis.created_on.isoformat(),
                    payload,
                ),
            )
        return hypothesis

    def get_hypothesis(
        self, hypothesis_id: str, *, as_of: dt.date | None = None
    ) -> EvolutionHypothesis | None:
        if self._missing:
            return None
        query = "SELECT payload FROM evolution_hypotheses WHERE id = ?"
        params: list[str] = [hypothesis_id]
        if as_of:
            query += " AND created_on <= ?"
            params.append(as_of.isoformat())
        row = self.con.execute(query, params).fetchone()
        return EvolutionHypothesis.model_validate_json(row[0]) if row else None

    def list_hypotheses(
        self,
        *,
        investor: str | None = None,
        request_id: str | None = None,
        as_of: dt.date | None = None,
    ) -> tuple[EvolutionHypothesis, ...]:
        if self._missing:
            return ()
        clauses: list[str] = []
        params: list[str] = []
        if investor:
            clauses.append("investor = ?")
            params.append(investor)
        if request_id:
            clauses.append("request_id = ?")
            params.append(request_id)
        if as_of:
            clauses.append("created_on <= ?")
            params.append(as_of.isoformat())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.con.execute(
            f"SELECT payload FROM evolution_hypotheses {where} ORDER BY created_on, id",
            params,
        ).fetchall()
        return tuple(EvolutionHypothesis.model_validate_json(r[0]) for r in rows)

    # ── Experiments ──

    def save_experiment(self, experiment: EvolutionExperiment) -> EvolutionExperiment:
        self._writable()
        payload = experiment.model_dump_json()
        with self.transaction():
            row = self.con.execute(
                "SELECT payload FROM evolution_experiments WHERE id = ?",
                (experiment.experiment_id,),
            ).fetchone()
            if row is not None:
                existing = EvolutionExperiment.model_validate_json(row[0])
                if existing != experiment:
                    raise ValueError(f"experiment conflict: {experiment.experiment_id}")
                return existing
            self.con.execute(
                "INSERT INTO evolution_experiments "
                "(id, hypothesis_id, request_id, investor, account, version, evaluated_on, verdict, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    experiment.experiment_id,
                    experiment.hypothesis_id,
                    experiment.request_id,
                    experiment.scope.investor,
                    experiment.scope.account_id,
                    experiment.scope.strategy_version,
                    experiment.evaluated_on.isoformat(),
                    experiment.verdict,
                    payload,
                ),
            )
        return experiment

    def get_experiment(
        self, experiment_id: str, *, as_of: dt.date | None = None
    ) -> EvolutionExperiment | None:
        if self._missing:
            return None
        query = "SELECT payload FROM evolution_experiments WHERE id = ?"
        params: list[str] = [experiment_id]
        if as_of:
            query += " AND evaluated_on <= ?"
            params.append(as_of.isoformat())
        row = self.con.execute(query, params).fetchone()
        return EvolutionExperiment.model_validate_json(row[0]) if row else None

    def list_experiments(
        self,
        *,
        investor: str | None = None,
        hypothesis_id: str | None = None,
        verdict: str | None = None,
        request_id: str | None = None,
        stage: str | None = None,
        as_of: dt.date | None = None,
    ) -> tuple[EvolutionExperiment, ...]:
        if self._missing:
            return ()
        clauses: list[str] = []
        params: list[str] = []
        if investor:
            clauses.append("investor = ?")
            params.append(investor)
        if hypothesis_id:
            clauses.append("hypothesis_id = ?")
            params.append(hypothesis_id)
        if verdict:
            clauses.append("verdict = ?")
            params.append(verdict)
        if request_id:
            clauses.append("request_id = ?")
            params.append(request_id)
        if stage:
            clauses.append("COALESCE(json_extract(payload, '$.stage'), 'holdout') = ?")
            params.append(stage)
        if as_of:
            clauses.append("evaluated_on <= ?")
            params.append(as_of.isoformat())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.con.execute(
            f"SELECT payload FROM evolution_experiments {where} ORDER BY evaluated_on, id",
            params,
        ).fetchall()
        return tuple(EvolutionExperiment.model_validate_json(r[0]) for r in rows)

    # ── Advisories and probation ──

    def save_advisory(self, advisory: EvolutionAdvisory) -> EvolutionAdvisory:
        self._writable()
        payload = advisory.model_dump_json()
        with self.transaction():
            row = self.con.execute(
                "SELECT payload FROM evolution_advisories WHERE id = ?",
                (advisory.advisory_id,),
            ).fetchone()
            if row is not None:
                existing = EvolutionAdvisory.model_validate_json(row[0])
                if existing != advisory:
                    raise ValueError(f"advisory conflict: {advisory.advisory_id}")
                return existing
            self.con.execute(
                "INSERT INTO evolution_advisories "
                "(id, request_id, investor, account, version, created_on, recommended_action, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    advisory.advisory_id,
                    advisory.request_id,
                    advisory.scope.investor,
                    advisory.scope.account_id,
                    advisory.scope.strategy_version,
                    advisory.created_on.isoformat(),
                    advisory.recommended_action,
                    payload,
                ),
            )
        return advisory

    def list_advisories(
        self,
        *,
        request_id: str | None = None,
        investor: str | None = None,
        as_of: dt.date | None = None,
    ) -> tuple[EvolutionAdvisory, ...]:
        if not self._has_table("evolution_advisories"):
            return ()
        clauses: list[str] = []
        params: list[str] = []
        if request_id:
            clauses.append("request_id = ?")
            params.append(request_id)
        if investor:
            clauses.append("investor = ?")
            params.append(investor)
        if as_of:
            clauses.append("created_on <= ?")
            params.append(as_of.isoformat())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.con.execute(
            f"SELECT payload FROM evolution_advisories {where} ORDER BY created_on, id", params
        ).fetchall()
        return tuple(EvolutionAdvisory.model_validate_json(row[0]) for row in rows)

    def save_probation(self, probation: ProbationRecord) -> ProbationRecord:
        self._writable()
        payload = probation.model_dump_json()
        with self.transaction():
            row = self.con.execute(
                "SELECT payload FROM evolution_probations WHERE id = ?",
                (probation.probation_id,),
            ).fetchone()
            if row is None:
                row = self.con.execute(
                    "SELECT payload FROM evolution_probations WHERE experiment_id = ?",
                    (probation.experiment_id,),
                ).fetchone()
            if row is not None:
                existing = ProbationRecord.model_validate_json(row[0])
                if existing != probation:
                    raise ValueError(f"probation conflict: {probation.probation_id}")
                return existing
            experiment = self.get_experiment(probation.experiment_id)
            if experiment is None:
                raise ValueError(f"unknown experiment: {probation.experiment_id}")
            hypothesis = self.get_hypothesis(probation.hypothesis_id)
            if hypothesis is None:
                raise ValueError(f"unknown hypothesis: {probation.hypothesis_id}")
            if experiment.hypothesis_id != probation.hypothesis_id:
                raise ValueError("probation hypothesis_id does not match experiment")
            if experiment.evaluated_on > probation.started_on:
                raise ValueError("probation started_on precedes experiment evaluated_on")
            if hypothesis.created_on > probation.started_on:
                raise ValueError("probation started_on precedes hypothesis created_on")
            self.con.execute(
                "INSERT INTO evolution_probations "
                "(id, experiment_id, request_id, investor, account, version, started_on, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    probation.probation_id,
                    probation.experiment_id,
                    probation.request_id,
                    probation.scope.investor,
                    probation.scope.account_id,
                    probation.scope.strategy_version,
                    probation.started_on.isoformat(),
                    payload,
                ),
            )
        return probation

    def get_probation(
        self, probation_id: str, *, as_of: dt.date | None = None
    ) -> ProbationRecord | None:
        if not self._has_table("evolution_probations"):
            return None
        query = "SELECT payload FROM evolution_probations WHERE id = ?"
        params: list[str] = [probation_id]
        if as_of:
            query += " AND started_on <= ?"
            params.append(as_of.isoformat())
        row = self.con.execute(query, params).fetchone()
        return ProbationRecord.model_validate_json(row[0]) if row else None

    def get_probation_by_experiment(
        self, experiment_id: str, *, as_of: dt.date | None = None
    ) -> ProbationRecord | None:
        if not self._has_table("evolution_probations"):
            return None
        query = "SELECT payload FROM evolution_probations WHERE experiment_id = ?"
        params: list[str] = [experiment_id]
        if as_of:
            query += " AND started_on <= ?"
            params.append(as_of.isoformat())
        row = self.con.execute(query, params).fetchone()
        return ProbationRecord.model_validate_json(row[0]) if row else None

    def list_probations(
        self,
        *,
        investor: str | None = None,
        request_id: str | None = None,
        as_of: dt.date | None = None,
    ) -> tuple[ProbationRecord, ...]:
        if not self._has_table("evolution_probations"):
            return ()
        clauses: list[str] = []
        params: list[str] = []
        if investor:
            clauses.append("investor = ?")
            params.append(investor)
        if request_id:
            clauses.append("request_id = ?")
            params.append(request_id)
        if as_of:
            clauses.append("started_on <= ?")
            params.append(as_of.isoformat())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.con.execute(
            f"SELECT payload FROM evolution_probations {where} ORDER BY started_on, id", params
        ).fetchall()
        return tuple(ProbationRecord.model_validate_json(row[0]) for row in rows)

    def save_probation_event(self, event: ProbationStatusEvent) -> ProbationStatusEvent:
        self._writable()
        payload = event.model_dump_json()
        with self.transaction():
            row = self.con.execute(
                "SELECT payload FROM evolution_probation_events WHERE id = ?", (event.event_id,)
            ).fetchone()
            if row is not None:
                existing = ProbationStatusEvent.model_validate_json(row[0])
                if existing != event:
                    raise ValueError(f"event conflict: {event.event_id}")
                return existing
            self.con.execute(
                "INSERT INTO evolution_probation_events "
                "(id, probation_id, event_date, status, payload) VALUES (?, ?, ?, ?, ?)",
                (
                    event.event_id,
                    event.probation_id,
                    event.event_date.isoformat(),
                    event.status,
                    payload,
                ),
            )
        return event

    def list_probation_events(
        self, probation_id: str, *, as_of: dt.date | None = None
    ) -> tuple[ProbationStatusEvent, ...]:
        if not self._has_table("evolution_probation_events"):
            return ()
        clauses = ["probation_id = ?"]
        params: list[str] = [probation_id]
        if as_of:
            clauses.append("event_date <= ?")
            params.append(as_of.isoformat())
        rows = self.con.execute(
            "SELECT payload FROM evolution_probation_events WHERE "
            + " AND ".join(clauses)
            + " ORDER BY event_date, rowid",
            params,
        ).fetchall()
        return tuple(ProbationStatusEvent.model_validate_json(row[0]) for row in rows)

    def latest_probation_status(
        self, probation_id: str, *, as_of: dt.date | None = None
    ) -> str | None:
        if not self._has_table("evolution_probation_events"):
            return None
        clauses = ["probation_id = ?"]
        params: list[str] = [probation_id]
        if as_of:
            clauses.append("event_date <= ?")
            params.append(as_of.isoformat())
        row = self.con.execute(
            "SELECT status FROM evolution_probation_events WHERE "
            + " AND ".join(clauses)
            + " ORDER BY event_date DESC, rowid DESC LIMIT 1",
            params,
        ).fetchone()
        return row[0] if row else None

    def save_probation_observation(self, observation: ProbationObservation) -> ProbationObservation:
        self._writable()
        if observation.settled_return_delta is not None or any(
            diff.settled_on is not None or diff.realized_return_delta is not None
            for diff in observation.counterfactual_diffs
        ):
            raise ValueError(
                "probation observations cannot store pre-populated settlement fields; "
                "record settlements via save_probation_settlement"
            )
        payload = observation.model_dump_json()
        with self.transaction():
            row = self.con.execute(
                "SELECT payload FROM evolution_probation_observations WHERE id = ?",
                (observation.observation_id,),
            ).fetchone()
            if row is None:
                row = self.con.execute(
                    "SELECT payload FROM evolution_probation_observations "
                    "WHERE probation_id = ? AND trade_date = ?",
                    (observation.probation_id, observation.trade_date.isoformat()),
                ).fetchone()
            if row is not None:
                existing = ProbationObservation.model_validate_json(row[0])
                if existing != observation:
                    raise ValueError(f"observation conflict: {observation.observation_id}")
                return existing
            self.con.execute(
                "INSERT INTO evolution_probation_observations "
                "(id, probation_id, trade_date, payload) VALUES (?, ?, ?, ?)",
                (
                    observation.observation_id,
                    observation.probation_id,
                    observation.trade_date.isoformat(),
                    payload,
                ),
            )
        return observation

    def list_probation_observations(
        self, probation_id: str, *, as_of: dt.date | None = None
    ) -> tuple[ProbationObservation, ...]:
        if not self._has_table("evolution_probation_observations"):
            return ()
        clauses = ["probation_id = ?"]
        params: list[str] = [probation_id]
        if as_of:
            clauses.append("trade_date <= ?")
            params.append(as_of.isoformat())
        rows = self.con.execute(
            "SELECT payload FROM evolution_probation_observations WHERE "
            + " AND ".join(clauses)
            + " ORDER BY trade_date, rowid",
            params,
        ).fetchall()
        observations = [ProbationObservation.model_validate_json(row[0]) for row in rows]
        if not observations:
            return ()
        settlements = {
            (item.source_trade_date, item.ts_code, item.horizon_days): item
            for item in self.list_probation_settlements(probation_id, as_of=as_of)
        }
        projected: list[ProbationObservation] = []
        for obs in observations:
            updated_diffs = []
            deltas: list[float] = []
            changed = False
            for diff in obs.counterfactual_diffs:
                stl = settlements.get((obs.trade_date, diff.ts_code, diff.horizon_days))
                if stl is not None:
                    updated_diffs.append(
                        diff.model_copy(
                            update={
                                "settled_on": stl.settled_on,
                                "realized_return_delta": stl.realized_return_delta,
                            }
                        )
                    )
                    deltas.append(float(stl.realized_return_delta))
                    changed = True
                elif diff.settled_on is not None or diff.realized_return_delta is not None:
                    updated_diffs.append(
                        diff.model_copy(update={"settled_on": None, "realized_return_delta": None})
                    )
                    changed = True
                else:
                    updated_diffs.append(diff)
            projected_delta = sum(deltas) if deltas else None
            if changed or obs.settled_return_delta != projected_delta:
                projected.append(
                    obs.model_copy(
                        update={
                            "counterfactual_diffs": tuple(updated_diffs),
                            "settled_return_delta": projected_delta,
                        }
                    )
                )
            else:
                projected.append(obs)
        return tuple(projected)

    def save_probation_settlement(self, settlement: ProbationSettlement) -> ProbationSettlement:
        self._writable()
        payload = settlement.model_dump_json()
        key = (
            settlement.probation_id,
            settlement.source_trade_date.isoformat(),
            settlement.ts_code,
            settlement.horizon_days,
        )
        with self.transaction():
            row = self.con.execute(
                "SELECT payload FROM evolution_probation_settlements "
                "WHERE probation_id = ? AND source_trade_date = ? AND ts_code = ? AND horizon_days = ?",
                key,
            ).fetchone()
            if row is not None:
                existing = ProbationSettlement.model_validate_json(row[0])
                if existing != settlement:
                    raise ValueError(f"settlement conflict: {key}")
                return existing
            self.con.execute(
                "INSERT INTO evolution_probation_settlements "
                "(probation_id, source_trade_date, ts_code, horizon_days, settled_on, payload) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (*key, settlement.settled_on.isoformat(), payload),
            )
        return settlement

    def list_probation_settlements(
        self, probation_id: str, *, as_of: dt.date | None = None
    ) -> tuple[ProbationSettlement, ...]:
        if not self._has_table("evolution_probation_settlements"):
            return ()
        clauses = ["probation_id = ?"]
        params: list[str] = [probation_id]
        if as_of:
            clauses.append("settled_on <= ?")
            params.append(as_of.isoformat())
        rows = self.con.execute(
            "SELECT payload FROM evolution_probation_settlements WHERE "
            + " AND ".join(clauses)
            + " ORDER BY settled_on, source_trade_date, ts_code, horizon_days",
            params,
        ).fetchall()
        return tuple(ProbationSettlement.model_validate_json(row[0]) for row in rows)

    # ── Durable Evolution Work Events ──

    def save_work_event(
        self,
        *,
        request_id: str,
        scope: InvestorScope,
        event_date: dt.date,
        status: Literal["queued", "split_locked", "completed"],
        split: dict | None = None,
        advisory_id: str | None = None,
    ) -> str:
        self._writable()
        event_id = evolution_id("ewe", {"request_id": request_id, "status": status})
        payload_obj = {
            "request_id": request_id,
            "scope": scope.model_dump(mode="json"),
            "event_date": event_date.isoformat(),
            "status": status,
            "split": split,
            "advisory_id": advisory_id,
        }
        payload = json.dumps(payload_obj, sort_keys=True, ensure_ascii=False)
        with self.transaction():
            row = self.con.execute(
                "SELECT id FROM evolution_work_events WHERE id = ?",
                (event_id,),
            ).fetchone()
            if row is not None:
                return str(row[0])
            self.con.execute(
                "INSERT INTO evolution_work_events "
                "(id, request_id, investor, account, version, event_date, status, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event_id,
                    request_id,
                    scope.investor,
                    scope.account_id,
                    scope.strategy_version,
                    event_date.isoformat(),
                    status,
                    payload,
                ),
            )
        return event_id

    def list_pending_work_request_ids(
        self,
        *,
        as_of: dt.date,
        scopes: Collection[InvestorScope] | None = None,
    ) -> tuple[str, ...]:
        if not self._has_table("evolution_work_events"):
            return ()
        cutoff = as_of.isoformat()
        allowed_scopes = frozenset(scopes) if scopes is not None else None
        rows = self.con.execute(
            "SELECT request_id, investor, account, version "
            "FROM evolution_work_events "
            "WHERE event_date <= ? AND status IN ('queued', 'split_locked') "
            "ORDER BY event_date ASC, rowid ASC",
            (cutoff,),
        ).fetchall()
        completed_rows = self.con.execute(
            "SELECT DISTINCT request_id FROM evolution_work_events "
            "WHERE event_date <= ? AND status = 'completed'",
            (cutoff,),
        ).fetchall()
        completed_ids = {str(row[0]) for row in completed_rows}
        if self._has_table("evolution_advisories"):
            adv_rows = self.con.execute(
                "SELECT DISTINCT request_id FROM evolution_advisories WHERE created_on <= ?",
                (cutoff,),
            ).fetchall()
            completed_ids.update(str(row[0]) for row in adv_rows)
        pending: dict[str, None] = {}
        for req_id, investor, account, version in rows:
            req_key = str(req_id)
            if req_key in completed_ids or req_key in pending:
                continue
            if allowed_scopes is not None:
                scope = InvestorScope(
                    investor=str(investor),
                    account_id=str(account),
                    strategy_version=str(version),
                )
                if scope not in allowed_scopes:
                    continue
            pending[req_key] = None
        return tuple(pending)

    def get_locked_split(self, request_id: str, *, as_of: dt.date) -> dict | None:
        if not self._has_table("evolution_work_events"):
            return None
        row = self.con.execute(
            "SELECT payload FROM evolution_work_events "
            "WHERE request_id = ? AND status = 'split_locked' AND event_date <= ? "
            "ORDER BY event_date ASC, rowid ASC LIMIT 1",
            (request_id, as_of.isoformat()),
        ).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        split = data.get("split")
        return split if isinstance(split, dict) else None

    # ── Approvals ──

    def save_approval(self, decision: ApprovalDecision) -> ApprovalDecision:
        self._writable()
        payload = decision.model_dump_json()
        with self.transaction():
            row = self.con.execute(
                "SELECT payload FROM evolution_approvals WHERE id = ?",
                (decision.decision_id,),
            ).fetchone()
            if row is not None:
                existing = ApprovalDecision.model_validate_json(row[0])
                if existing != decision:
                    raise ValueError(f"approval conflict: {decision.decision_id}")
                return existing
            self.con.execute(
                "INSERT INTO evolution_approvals "
                "(id, experiment_id, hypothesis_id, request_id, investor, decided_on, action, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    decision.decision_id,
                    decision.experiment_id,
                    decision.hypothesis_id,
                    decision.request_id,
                    decision.scope.investor,
                    decision.decided_on.isoformat(),
                    decision.action,
                    payload,
                ),
            )
        return decision

    def list_approvals(
        self,
        *,
        experiment_id: str | None = None,
        investor: str | None = None,
    ) -> tuple[ApprovalDecision, ...]:
        if self._missing:
            return ()
        clauses: list[str] = []
        params: list[str] = []
        if experiment_id:
            clauses.append("experiment_id = ?")
            params.append(experiment_id)
        if investor:
            clauses.append("investor = ?")
            params.append(investor)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.con.execute(
            f"SELECT payload FROM evolution_approvals {where} ORDER BY decided_on, id",
            params,
        ).fetchall()
        return tuple(ApprovalDecision.model_validate_json(r[0]) for r in rows)
