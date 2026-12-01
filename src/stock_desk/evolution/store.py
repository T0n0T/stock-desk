"""Append-only SQLite repository for evolution hypotheses, experiments, and approvals.

Stored in a dedicated, isolated SQLite file (or alongside a temporary test DB)
with `NO UPDATE / NO DELETE` triggers so evolution audit trails are immutable
and never disturb `data/router_state.sqlite3` schema v4.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Self

from stock_desk.evolution.models import ApprovalDecision, EvolutionExperiment, EvolutionHypothesis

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
"""

for _tbl in ("evolution_hypotheses", "evolution_experiments", "evolution_approvals"):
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

    def __init__(self, path: Path = DEFAULT_EVOLUTION_DB, *, read_only: bool = False) -> None:
        self.path = Path(path)
        self.read_only = read_only
        self._missing = read_only and not self.path.exists()
        if read_only and not self._missing:
            self.con = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            if not read_only:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            self.con = sqlite3.connect(":memory:" if read_only else str(self.path))
        try:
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
            self.con.execute("PRAGMA foreign_keys=ON")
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

    def get_hypothesis(self, hypothesis_id: str) -> EvolutionHypothesis | None:
        if self._missing:
            return None
        row = self.con.execute(
            "SELECT payload FROM evolution_hypotheses WHERE id = ?", (hypothesis_id,)
        ).fetchone()
        return EvolutionHypothesis.model_validate_json(row[0]) if row else None

    def list_hypotheses(
        self,
        *,
        investor: str | None = None,
        request_id: str | None = None,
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

    def get_experiment(self, experiment_id: str) -> EvolutionExperiment | None:
        if self._missing:
            return None
        row = self.con.execute(
            "SELECT payload FROM evolution_experiments WHERE id = ?", (experiment_id,)
        ).fetchone()
        return EvolutionExperiment.model_validate_json(row[0]) if row else None

    def list_experiments(
        self,
        *,
        investor: str | None = None,
        hypothesis_id: str | None = None,
        verdict: str | None = None,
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
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.con.execute(
            f"SELECT payload FROM evolution_experiments {where} ORDER BY evaluated_on, id",
            params,
        ).fetchall()
        return tuple(EvolutionExperiment.model_validate_json(r[0]) for r in rows)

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
