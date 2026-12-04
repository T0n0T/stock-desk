# Factor Evolution Agent & Probation Tracker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an event-driven semi-supervised `factor_researcher` agent, deterministic three-way `Train / Val / Locked Holdout` evaluation, zero-LLM daily counterfactual probation tracking (`ProbationTracker`), and tiered Router reporting + investor read-only advisories—all isolated in `evolution_state.sqlite3` without mutating active policy rules or `router_state.sqlite3` schema v4.

**Architecture:** When `run-harness` (`--mode daily` or `--mode review`) produces a newly answered `OptimizationProposal` with no prior evolution experiments, the host deterministically locks `Train / Val / Locked Holdout` splits and the investor's pool universe, then dispatches the declarative `factor_researcher` role through a 5-tool allowlist (max 3 rounds / 6 Train-Val explorations, 1 Locked Holdout submission). Candidates passing Holdout enter an append-only `ProbationRecord` advanced deterministically each `daily` run by `ProbationTracker` with delayed `T+5` settlement, surfaced via `RouterReport` / `compact_report()` / `MarkdownDisplaySkill` and read-only `ToolState.evolution_advisories`, and closed only when a human runs `stock-desk evolution decide`.

**Tech Stack:** Python 3.13, Pydantic v2, SQLite (append-only triggers), DuckDB + Polars (`stock_stk_factor_pro`), `akquant.factor` (`ExpressionFactor`), Deep Agents (`compile_role` + `ToolBoundary`), pytest, ruff.

---

## File Structure

| File | Action | Responsibility |
|---|---|---|
| `src/stock_desk/evolution/models.py` | Modify | Extend `EvolutionExperiment` (backward-compatible defaults); add `ExpressionFactorDraft`, `FactorExplanation`, `AttemptStats`, `EvolutionAdvisory`, `ProbationRecord`, `ProbationStatusEvent`, `CounterfactualDiff`, `ProbationObservation`, `ProbationSettlement`, `DEFAULT_PROBATION_DAYS` |
| `src/stock_desk/evolution/__init__.py` | Modify | Export new evolution contracts and `ProbationTracker` |
| `src/stock_desk/evolution/store.py` | Modify | Add 5 append-only SQLite tables + triggers, `threaded` mode, and `as_of`-filtered persistence/query methods |
| `src/stock_desk/evolution/splits.py` | Create | Host-deterministic `Train / Val / Locked Holdout` three-way split and investor-pool universe locking (`trade_date <= as_of`) |
| `src/stock_desk/evolution/service.py` | Modify | Support `stage` / `iteration` / `parent_experiment_id` / `expression_specs` in `evaluate_hypothesis`; auto-close active probation in `decide_promotion` |
| `src/stock_desk/evolution/probation.py` | Create | `ProbationTracker` for zero-LLM daily factor recomputation, counterfactual action diffing, delayed settlement, degradation flagging, and completion |
| `src/stock_desk/roles/loader.py` | Modify | Accept `kind: Literal["researcher", "investor", "router", "evolution"]` |
| `src/stock_desk/roles/factor_researcher/manifest.yaml` | Create | Declarative role manifest (`kind: evolution`) |
| `src/stock_desk/roles/factor_researcher/SOUL.md` | Create | Role persona & anti-overfitting discipline |
| `src/stock_desk/roles/factor_researcher/SKILL.md` | Create | Operational workflow for bounded explore → single holdout / no-viable-candidate |
| `src/stock_desk/tools/evolution_tools.py` | Create | 5 host-bound tools for `factor_researcher` with 3-round / 6-experiment budget and single-shot holdout lock |
| `src/stock_desk/tools/investor_tools.py` | Modify | Optional `evolution_store` param; project up to 3 read-only `evolution_advisories` in `ToolState` (`created_on <= as_of`) |
| `src/stock_desk/router/models.py` | Modify | Add optional `EvolutionReportSummary` on `RouterReport` |
| `src/stock_desk/router/summary.py` | Modify | Populate `evolution_summary` when `evolution_store` is supplied |
| `src/stock_desk/tools/router_tools.py` | Modify | Add compact `evolution` block (`recent_advisories` + tiered `probations`) in `compact_report()` |
| `src/stock_desk/router/display.py` | Modify | Render「因子进化与考察期进展」section in `MarkdownDisplaySkill` when present |
| `src/stock_desk/evolution/commands.py` | Modify | Show attempt stats and probation status in `evolution list` |
| `src/stock_desk/router/commands.py` | Modify | Add `--evolution-db` CLI option to `run-harness` |
| `src/stock_desk/harness/runner.py` | Modify | Add `_evolution_workspace`, `evolution_db` param, `advance_probations()`, and event-driven `evolve()` phase |
| `tests/test_evolution_agent_models.py` | Create | Contract & append-only SQLite + `as_of` projection tests |
| `tests/test_evolution_tools.py` | Create | Three-way split, budget enforcement, cloned registry, single-shot holdout tests |
| `tests/test_probation_tracker.py` | Create | Daily counterfactual diff, delayed `T+5` settlement, degradation & ready-for-decision, auto-close on `decide` tests |
| `tests/test_harness_evolution.py` | Create | End-to-end Harness mock-model tests: skip when no proposal, trigger on new proposal, tool allowlist, `--dry-run` isolation, investor read-only advisories, Router tiered output |
| `docs/01-现状.md` | Modify | Document implemented capability, verification results, and remaining boundaries |

---

### Task 1: Domain Contracts for Evolution Advisory & Probation

**Files:**
- Modify: `src/stock_desk/evolution/models.py`
- Modify: `src/stock_desk/evolution/__init__.py`
- Test: `tests/test_evolution_agent_models.py`

- [ ] **Step 1: Write the failing contract tests**

Create `tests/test_evolution_agent_models.py`:

```python
"""Deterministic tests for evolution advisory and probation contracts and store."""

from __future__ import annotations

import datetime as dt

import pytest
from pydantic import ValidationError

from stock_desk.evolution.models import (
    DEFAULT_PROBATION_DAYS,
    AttemptStats,
    CounterfactualDiff,
    EvolutionAdvisory,
    EvolutionExperiment,
    ExpressionFactorDraft,
    FactorExplanation,
    ProbationObservation,
    ProbationRecord,
    ProbationSettlement,
    ProbationStatusEvent,
    default_probation_days,
)
from stock_desk.investor.models import InvestorScope


def _scope(investor: str = "buffett") -> InvestorScope:
    return InvestorScope(investor=investor, account_id=f"{investor}-paper", strategy_version="1")


def test_advisory_rejects_approve_recommendation():
    with pytest.raises(ValidationError):
        EvolutionAdvisory(
            advisory_id="adv_1",
            request_id="req_1",
            scope=_scope(),
            created_on=dt.date(2026, 12, 1),
            style_fit_note="价投短期逆风提醒",
            attempt_stats=AttemptStats(total_experiments=2, val_passed=1, holdout_passed=1),
            recommended_action="approve",  # type: ignore[arg-type]
            summary="invalid",
        )


def test_experiment_backward_compatible_defaults_and_expression_draft():
    draft = ExpressionFactorDraft(
        factor_id="rev_5d",
        expression="-Delta(close, 5) / Delay(close, 5)",
        financial_hypothesis="短线超跌后存在均值回归效应",
        role="context_filter",
    )
    exp = EvolutionExperiment(
        experiment_id="exp_1",
        hypothesis_id="hyp_1",
        request_id="req_1",
        scope=_scope("yangjia"),
        evaluated_on=dt.date(2026, 12, 1),
        train_start=dt.date(2026, 9, 1),
        train_end=dt.date(2026, 10, 30),
        oos_start=dt.date(2026, 11, 2),
        oos_end=dt.date(2026, 11, 27),
        verdict="pass",
        summary="ok",
        expression_specs=(draft,),
    )
    assert exp.stage == "holdout"
    assert exp.iteration == 1
    assert exp.parent_experiment_id is None
    assert exp.expression_specs[0].factor_id == "rev_5d"


def test_probation_models_and_style_defaults():
    assert DEFAULT_PROBATION_DAYS["buffett"] == 20
    assert DEFAULT_PROBATION_DAYS["yangjia"] == 10
    assert DEFAULT_PROBATION_DAYS["zuoshou"] == 10
    assert default_probation_days("unknown_style") == 10

    rec = ProbationRecord(
        probation_id="prob_1",
        experiment_id="exp_1",
        hypothesis_id="hyp_1",
        advisory_id="adv_1",
        request_id="req_1",
        scope=_scope("buffett"),
        started_on=dt.date(2026, 12, 1),
        target_trading_days=default_probation_days("buffett"),
    )
    assert rec.target_trading_days == 20

    ev = ProbationStatusEvent(
        event_id="pev_1",
        probation_id="prob_1",
        event_date=dt.date(2026, 12, 1),
        status="observing",
        reason="holdout passed",
    )
    assert ev.decision_id is None

    with pytest.raises(ValidationError):
        ProbationStatusEvent(
            event_id="pev_bad",
            probation_id="prob_1",
            event_date=dt.date(2026, 12, 1),
            status="observing",
            reason="only closed may carry decision_id",
            decision_id="app_1",
        )

    diff = CounterfactualDiff(
        ts_code="600519.SH",
        baseline_action="buy",
        candidate_effect="would_block",
        factor_values={"bias_6": 0.12},
        reason="bias_6 exceeds upper threshold",
    )
    obs = ProbationObservation(
        observation_id="pobs_1",
        probation_id="prob_1",
        trade_date=dt.date(2026, 12, 2),
        evaluated_codes=("600519.SH",),
        counterfactual_diffs=(diff,),
        baseline_nav=1.012,
    )
    assert obs.degradation_flag is False

    settlement = ProbationSettlement(
        probation_id="prob_1",
        source_trade_date=dt.date(2026, 12, 2),
        ts_code="600519.SH",
        horizon_days=5,
        settled_on=dt.date(2026, 12, 9),
        realized_return_delta=0.042,
        note="blocked buy dropped -4.2% over 5 trading days",
    )
    assert settlement.realized_return_delta == pytest.approx(0.042)
    with pytest.raises(ValidationError):
        ProbationSettlement(
            probation_id="prob_1",
            source_trade_date=dt.date(2026, 12, 9),
            ts_code="600519.SH",
            horizon_days=5,
            settled_on=dt.date(2026, 12, 2),
            realized_return_delta=0.01,
            note="invalid backwards settlement",
        )

    expl = FactorExplanation(
        factor_id="bias_6",
        factor_version="1",
        economic_rationale="短期乖离过大易引发获利盘兑现",
        suitable_regime="震荡与退潮切换期",
        invalidation_conditions=("主升浪连续逼空时可能过早过滤龙头",),
    )
    assert expl.invalidation_conditions
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_evolution_agent_models.py -v`
Expected: FAIL with `ImportError: cannot import name 'DEFAULT_PROBATION_DAYS' from 'stock_desk.evolution.models'`.

- [ ] **Step 3: Implement the domain contracts in `src/stock_desk/evolution/models.py` and export in `__init__.py`**

Update `src/stock_desk/evolution/models.py` by adding the new literals, `ExpressionFactorDraft`, `FactorExplanation`, `AttemptStats`, `EvolutionAdvisory`, `ProbationRecord`, `ProbationStatusEvent`, `CounterfactualDiff`, `ProbationObservation`, `ProbationSettlement`, `DEFAULT_PROBATION_DAYS`, `default_probation_days`, and the 4 backward-compatible optional fields on `EvolutionExperiment`:

```python
ExperimentStage = Literal["explore", "holdout"]
AdvisoryAction = Literal["observe", "reject", "defer"]
ProbationStatus = Literal["observing", "flagged_degraded", "ready_for_decision", "closed"]
CounterfactualEffect = Literal["would_block", "would_highlight", "rank_shift", "aligned"]
FactorBindingRole = Literal["hard_gate", "weighted_score", "context_filter", "reference"]

DEFAULT_PROBATION_DAYS: dict[str, int] = {
    "buffett": 20,
    "yangjia": 10,
    "zuoshou": 10,
}


def default_probation_days(investor: str) -> int:
    return DEFAULT_PROBATION_DAYS.get(investor, 10)


class ExpressionFactorDraft(EvolutionModel):
    """Serializable specification for an ad-hoc controlled ExpressionFactor."""

    factor_id: Text
    factor_version: Text = "1"
    expression: Text
    financial_hypothesis: str = Field(min_length=4)
    role: FactorBindingRole = "context_filter"
```

Add to `EvolutionExperiment`:

```python
    stage: ExperimentStage = "holdout"
    iteration: int = Field(default=1, ge=1)
    parent_experiment_id: Text | None = None
    expression_specs: tuple[ExpressionFactorDraft, ...] = ()
```

Add the new contract models at the bottom of `src/stock_desk/evolution/models.py`:

```python
class FactorExplanation(EvolutionModel):
    factor_id: Text
    factor_version: Text = "1"
    economic_rationale: Text
    suitable_regime: Text
    invalidation_conditions: tuple[Text, ...] = Field(min_length=1)


class AttemptStats(EvolutionModel):
    total_experiments: int = Field(ge=0)
    val_passed: int = Field(ge=0)
    holdout_passed: int = Field(ge=0)


class EvolutionAdvisory(EvolutionModel):
    """Structured factor explanation & recommendation for Router and read-only investor view."""

    advisory_id: Text
    request_id: Text
    hypothesis_id: Text | None = None
    experiment_id: Text | None = None
    scope: InvestorScope
    created_on: dt.date
    factor_explanations: tuple[FactorExplanation, ...] = ()
    style_fit_note: Text
    attempt_stats: AttemptStats
    recommended_action: AdvisoryAction
    summary: Text


class ProbationRecord(EvolutionModel):
    """Immutable probation enrollment for a holdout-passing candidate experiment."""

    probation_id: Text
    experiment_id: Text
    hypothesis_id: Text
    advisory_id: Text
    request_id: Text
    scope: InvestorScope
    started_on: dt.date
    target_trading_days: int = Field(ge=1, le=250)


class ProbationStatusEvent(EvolutionModel):
    """Append-only probation lifecycle event."""

    event_id: Text
    probation_id: Text
    event_date: dt.date
    status: ProbationStatus
    reason: Text
    decision_id: Text | None = None

    @model_validator(mode="after")
    def _validate_decision_link(self) -> ProbationStatusEvent:
        if self.decision_id is not None and self.status != "closed":
            raise ValueError("only closed probation events may reference decision_id")
        return self


class CounterfactualDiff(EvolutionModel):
    """Per-symbol counterfactual comparison between baseline action and candidate factor."""

    ts_code: Text
    baseline_action: Text
    candidate_effect: CounterfactualEffect
    factor_values: dict[str, float | None] = Field(default_factory=dict)
    reason: Text
    horizon_days: int = Field(default=5, ge=1)


class ProbationObservation(EvolutionModel):
    """Immutable daily forward observation recorded by host ProbationTracker."""

    observation_id: Text
    probation_id: Text
    trade_date: dt.date
    evaluated_codes: tuple[Text, ...] = ()
    counterfactual_diffs: tuple[CounterfactualDiff, ...] = ()
    baseline_nav: Number | None = None
    degradation_flag: bool = False
    notes: tuple[Text, ...] = ()


class ProbationSettlement(EvolutionModel):
    """Append-only delayed return settlement for a prior counterfactual diff."""

    probation_id: Text
    source_trade_date: dt.date
    ts_code: Text
    horizon_days: int = Field(default=5, ge=1)
    settled_on: dt.date
    realized_return_delta: Number
    note: Text

    @model_validator(mode="after")
    def _validate_dates(self) -> ProbationSettlement:
        if self.settled_on <= self.source_trade_date:
            raise ValueError("settled_on must strictly follow source_trade_date")
        return self
```

Re-export all new classes in `src/stock_desk/evolution/__init__.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_evolution_agent_models.py tests/test_evolution.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/stock_desk/evolution/models.py src/stock_desk/evolution/__init__.py tests/test_evolution_agent_models.py
git commit -m "feat(evolution): add advisory and probation domain contracts"
```

---

### Task 2: Append-Only SQLite Storage Extension (`evolution_state.sqlite3`)

**Files:**
- Modify: `src/stock_desk/evolution/store.py`
- Test: `tests/test_evolution_agent_models.py`

- [ ] **Step 1: Write failing storage tests for the 5 new tables, triggers, idempotency, and `as_of` filtering**

Append to `tests/test_evolution_agent_models.py`:

```python
import sqlite3

from stock_desk.evolution.models import EvolutionHypothesis
from stock_desk.evolution.store import EvolutionStore
from stock_desk.router.models import PerformanceWindow


def test_evolution_store_advisory_probation_as_of_and_immutability(tmp_path):
    db = tmp_path / "evo.sqlite3"
    scope = _scope("buffett")
    window = PerformanceWindow(
        start_date=dt.date(2026, 10, 1),
        end_date=dt.date(2026, 11, 20),
        intervals=2,
        total_return=-0.03,
        source_refs=("p:1", "p:2", "p:3"),
    )
    hyp = EvolutionHypothesis(
        hypothesis_id="hyp_s1",
        request_id="req_s1",
        scope=scope,
        created_on=dt.date(2026, 11, 25),
        kind="factor_screen",
        summary="test",
        rationale="test",
        source_window=window,
    )
    exp = EvolutionExperiment(
        experiment_id="exp_s1",
        hypothesis_id="hyp_s1",
        request_id="req_s1",
        scope=scope,
        evaluated_on=dt.date(2026, 11, 25),
        train_start=dt.date(2026, 8, 1),
        train_end=dt.date(2026, 10, 1),
        oos_start=dt.date(2026, 10, 2),
        oos_end=dt.date(2026, 11, 24),
        verdict="pass",
        summary="passed",
    )
    adv = EvolutionAdvisory(
        advisory_id="adv_s1",
        request_id="req_s1",
        hypothesis_id="hyp_s1",
        experiment_id="exp_s1",
        scope=scope,
        created_on=dt.date(2026, 11, 25),
        style_fit_note="价投短期逆风提醒",
        attempt_stats=AttemptStats(total_experiments=3, val_passed=1, holdout_passed=1),
        recommended_action="observe",
        summary="enter probation",
    )
    prob = ProbationRecord(
        probation_id="prob_s1",
        experiment_id="exp_s1",
        hypothesis_id="hyp_s1",
        advisory_id="adv_s1",
        request_id="req_s1",
        scope=scope,
        started_on=dt.date(2026, 11, 25),
        target_trading_days=20,
    )
    ev1 = ProbationStatusEvent(
        event_id="pev_1",
        probation_id="prob_s1",
        event_date=dt.date(2026, 11, 25),
        status="observing",
        reason="started",
    )
    ev2 = ProbationStatusEvent(
        event_id="pev_2",
        probation_id="prob_s1",
        event_date=dt.date(2026, 12, 2),
        status="ready_for_decision",
        reason="completed",
    )
    obs = ProbationObservation(
        observation_id="pobs_1",
        probation_id="prob_s1",
        trade_date=dt.date(2026, 11, 26),
        evaluated_codes=("600519.SH",),
    )
    stl = ProbationSettlement(
        probation_id="prob_s1",
        source_trade_date=dt.date(2026, 11, 26),
        ts_code="600519.SH",
        horizon_days=5,
        settled_on=dt.date(2026, 12, 3),
        realized_return_delta=0.031,
        note="settled",
    )

    with EvolutionStore(db, threaded=True) as store:
        store.save_hypothesis(hyp)
        store.save_experiment(exp)
        assert store.save_advisory(adv) == adv
        assert store.save_advisory(adv) == adv  # idempotent
        assert store.save_probation(prob) == prob
        assert store.save_probation(prob) == prob  # idempotent
        store.save_probation_event(ev1)
        store.save_probation_event(ev2)
        assert store.save_probation_observation(obs) == obs
        assert store.save_probation_observation(obs) == obs  # idempotent
        assert store.save_probation_settlement(stl) == stl
        assert store.save_probation_settlement(stl) == stl  # idempotent

        # as_of filtering prevents future leakage
        assert store.latest_probation_status("prob_s1", as_of=dt.date(2026, 11, 30)) == "observing"
        assert (
            store.latest_probation_status("prob_s1", as_of=dt.date(2026, 12, 2))
            == "ready_for_decision"
        )
        assert store.list_probation_settlements("prob_s1", as_of=dt.date(2026, 12, 2)) == ()
        assert len(store.list_probation_settlements("prob_s1", as_of=dt.date(2026, 12, 3))) == 1
        assert store.list_advisories(investor="buffett", as_of=dt.date(2026, 11, 24)) == ()
        assert len(store.list_advisories(investor="buffett", as_of=dt.date(2026, 11, 25))) == 1

        # Immutability triggers block UPDATE/DELETE
        for table in (
            "evolution_advisories",
            "evolution_probations",
            "evolution_probation_observations",
            "evolution_probation_events",
            "evolution_probation_settlements",
        ):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                store.con.execute(f"DELETE FROM {table}")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_evolution_agent_models.py::test_evolution_store_advisory_probation_as_of_and_immutability -v`
Expected: FAIL with `TypeError` (`threaded` kwarg) / `AttributeError` (`save_advisory`).

- [ ] **Step 3: Implement the 5 tables, triggers, `threaded=False`, and query methods in `src/stock_desk/evolution/store.py`**

In `src/stock_desk/evolution/store.py`:
1. Add the 5 `CREATE TABLE IF NOT EXISTS` definitions and indexes to `EVOLUTION_SCHEMA`:
   - `evolution_advisories (id TEXT PRIMARY KEY, request_id TEXT NOT NULL, investor TEXT NOT NULL, account TEXT NOT NULL, version TEXT NOT NULL, created_on TEXT NOT NULL, recommended_action TEXT NOT NULL, payload TEXT NOT NULL)` + index `(request_id, investor, created_on)`.
   - `evolution_probations (id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL UNIQUE REFERENCES evolution_experiments(id), request_id TEXT NOT NULL, investor TEXT NOT NULL, account TEXT NOT NULL, version TEXT NOT NULL, started_on TEXT NOT NULL, payload TEXT NOT NULL)` + index `(investor, started_on)`.
   - `evolution_probation_observations (id TEXT PRIMARY KEY, probation_id TEXT NOT NULL REFERENCES evolution_probations(id), trade_date TEXT NOT NULL, payload TEXT NOT NULL, UNIQUE(probation_id, trade_date))`.
   - `evolution_probation_events (id TEXT PRIMARY KEY, probation_id TEXT NOT NULL REFERENCES evolution_probations(id), event_date TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL)` + index `(probation_id, event_date)`.
   - `evolution_probation_settlements (probation_id TEXT NOT NULL REFERENCES evolution_probations(id), source_trade_date TEXT NOT NULL, ts_code TEXT NOT NULL, horizon_days INTEGER NOT NULL, settled_on TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY (probation_id, source_trade_date, ts_code, horizon_days))` + index `(probation_id, settled_on)`.
2. Include all 8 table names in the `NO UPDATE / NO DELETE` trigger loop.
3. Accept `*, read_only: bool = False, threaded: bool = False` in `EvolutionStore.__init__` (`check_same_thread=not threaded`). When an existing v1 database is opened in writable mode and lacks any of the 5 new tables, execute `EVOLUTION_SCHEMA` idempotently (`CREATE TABLE IF NOT EXISTS` / `CREATE TRIGGER IF NOT EXISTS`) inside a transaction so existing `evolution_state.sqlite3` files upgrade seamlessly.
4. Extend `list_experiments` with optional `request_id: str | None = None`, `stage: str | None = None`, `as_of: dt.date | None = None` filters.
5. Implement idempotent `save_*` and `as_of`-filtered `list_*` / `get_*` / `latest_probation_status` methods for advisories, probations, probation events, observations, and settlements.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_evolution_agent_models.py tests/test_evolution.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/stock_desk/evolution/store.py tests/test_evolution_agent_models.py
git commit -m "feat(evolution): add append-only advisory and probation tables"
```

---

### Task 3: Deterministic 3-Way Window Split, Universe Lock & `EvolutionService` Updates

**Files:**
- Create: `src/stock_desk/evolution/splits.py`
- Modify: `src/stock_desk/evolution/service.py`
- Test: `tests/test_evolution_tools.py`

- [ ] **Step 1: Write failing tests for three-way split, universe lock, and auto-closing probation on `decide_promotion`**

Create `tests/test_evolution_tools.py`:

```python
"""Tests for deterministic 3-way splits, evolution tools budget, and holdout locking."""

from __future__ import annotations

import datetime as dt

import duckdb
import pytest

from stock_desk.evolution.models import (
    AttemptStats,
    EvolutionAdvisory,
    EvolutionGate,
    ProbationRecord,
    ProbationStatusEvent,
)
from stock_desk.evolution.service import EvolutionService
from stock_desk.evolution.splits import resolve_three_way_split
from stock_desk.evolution.store import EvolutionStore
from stock_desk.factors.models import StrategyFactorBinding
from stock_desk.investor.models import InvestorScope
from stock_desk.router.models import OptimizationProposal, OptimizationRequest, PerformanceWindow


def _make_duckdb(path, *, n_days: int = 100, symbols: tuple[str, ...] = ("000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ", "000005.SZ", "000006.SZ")):
    con = duckdb.connect(str(path))
    con.execute(
        """
        CREATE TABLE stock_stk_factor_pro (
            ts_code VARCHAR,
            trade_date DATE,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            close_qfq DOUBLE,
            vol DOUBLE,
            amount DOUBLE,
            pct_chg DOUBLE,
            turnover_rate DOUBLE,
            bias1_qfq DOUBLE,
            rsi_qfq_6 DOUBLE
        )
        """
    )
    start = dt.date(2026, 7, 1)
    dates = [start + dt.timedelta(days=i) for i in range(n_days)]
    rows = []
    for idx, sym in enumerate(symbols, start=1):
        price = 10.0
        for d in dates:
            rows.append(
                (
                    sym,
                    d,
                    price,
                    price * 1.01,
                    price * 0.99,
                    price,
                    price,
                    1000.0 * idx,
                    10000.0 * idx,
                    0.4 * idx,
                    2.0 + idx * 0.5,
                    float(idx),
                    40.0 + idx * 5.0,
                )
            )
            price *= 1.0 + 0.004 * idx
    con.executemany(
        "INSERT INTO stock_stk_factor_pro VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    return con, dates


def test_resolve_three_way_split_non_overlapping_and_locked_universe(tmp_path):
    con, dates = _make_duckdb(tmp_path / "cache.duckdb", n_days=100)
    try:
        as_of = dates[-1]
        window = PerformanceWindow(
            start_date=dates[-11],
            end_date=dates[-1],
            intervals=10,
            total_return=-0.05,
            source_refs=tuple(f"p:{i}" for i in range(11)),
        )
        split = resolve_three_way_split(
            con,
            as_of=as_of,
            window=window,
            pool_codes=("000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ", "000005.SZ"),
        )
        assert split is not None
        assert split.train_start <= split.train_end < split.val_start <= split.val_end
        assert split.val_end < split.holdout_start <= split.holdout_end <= as_of
        assert split.universe == ("000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ", "000005.SZ")

        # Insufficient calendar returns None
        short_split = resolve_three_way_split(con, as_of=dates[15], window=window)
        assert short_split is None
    finally:
        con.close()


def test_decide_promotion_auto_closes_active_probation(tmp_path):
    con, dates = _make_duckdb(tmp_path / "cache.duckdb", n_days=40)
    db = tmp_path / "evo.sqlite3"
    try:
        as_of = dates[-1]
        window = PerformanceWindow(
            start_date=dates[-11],
            end_date=dates[-1],
            intervals=2,
            total_return=-0.04,
            source_refs=("p:1", "p:2", "p:3"),
        )
        req = OptimizationRequest(
            request_id="req_close_1",
            investor="yangjia",
            strategy_version="1",
            account_id="yangjia-paper",
            created_on=as_of,
            source_run_id="run:1",
            window=window,
            questions=("为什么回撤？",),
            proposal=OptimizationProposal(
                request_id="req_close_1",
                investor="yangjia",
                strategy_version="1",
                account_id="yangjia-paper",
                submitted_on=as_of,
                analysis="乖离过高",
                changes=("增加 bias_6 过滤",),
                validation_plan="前推验证",
            ),
        )
        price_panel = con.execute(
            "SELECT ts_code, trade_date, CAST(close_qfq AS DOUBLE) AS close FROM stock_stk_factor_pro"
        ).pl()
        with EvolutionStore(db) as store:
            svc = EvolutionService(store)
            hyp = svc.propose_from_review(
                req,
                created_on=as_of,
                kind="factor_screen",
                summary="test bias_6",
                candidate_factors=(
                    StrategyFactorBinding(
                        factor_id="bias_6",
                        factor_version="1",
                        role="context_filter",
                        interpretation="乖离过滤",
                    ),
                ),
            )
            from stock_desk.factors.models import FactorContext

            exp = svc.evaluate_hypothesis(
                hyp.hypothesis_id,
                evaluated_on=as_of,
                train_start=dates[0],
                train_end=dates[19],
                oos_start=dates[20],
                oos_end=dates[-1],
                price_panel=price_panel,
                ctx=FactorContext(duckdb_con=con),
                dates=dates,
                universe=("000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ", "000005.SZ", "000006.SZ"),
                horizons=(1, 5),
                gate=EvolutionGate(min_sample_dates=5, min_abs_oos_ic=0.05, primary_horizon_days=1),
                stage="holdout",
                iteration=2,
            )
            assert exp.verdict == "pass"
            assert exp.stage == "holdout"
            assert exp.iteration == 2

            scope = InvestorScope(investor="yangjia", account_id="yangjia-paper", strategy_version="1")
            adv = store.save_advisory(
                EvolutionAdvisory(
                    advisory_id="adv_c1",
                    request_id="req_close_1",
                    hypothesis_id=hyp.hypothesis_id,
                    experiment_id=exp.experiment_id,
                    scope=scope,
                    created_on=as_of,
                    style_fit_note="短线适用",
                    attempt_stats=AttemptStats(total_experiments=2, val_passed=1, holdout_passed=1),
                    recommended_action="observe",
                    summary="ok",
                )
            )
            prob = store.save_probation(
                ProbationRecord(
                    probation_id="prob_c1",
                    experiment_id=exp.experiment_id,
                    hypothesis_id=hyp.hypothesis_id,
                    advisory_id=adv.advisory_id,
                    request_id="req_close_1",
                    scope=scope,
                    started_on=as_of,
                    target_trading_days=10,
                )
            )
            store.save_probation_event(
                ProbationStatusEvent(
                    event_id="pev_c1",
                    probation_id=prob.probation_id,
                    event_date=as_of,
                    status="observing",
                    reason="started",
                )
            )
            decision = svc.decide_promotion(
                exp.experiment_id,
                decided_on=as_of + dt.timedelta(days=1),
                reviewer="human",
                action="approve",
                rationale="probation confirmed",
                new_strategy_version="2",
            )
            assert (
                store.latest_probation_status(prob.probation_id, as_of=as_of + dt.timedelta(days=1))
                == "closed"
            )
            events = store.list_probation_events(prob.probation_id)
            assert events[-1].decision_id == decision.decision_id
    finally:
        con.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_evolution_tools.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stock_desk.evolution.splits'`.

- [ ] **Step 3: Implement `src/stock_desk/evolution/splits.py` and update `src/stock_desk/evolution/service.py`**

Create `src/stock_desk/evolution/splits.py`:

```python
"""Host-deterministic Train / Val / Locked Holdout window splitting and universe locking."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import duckdb
import polars as pl

from stock_desk.evolution.models import EvolutionModel


class EvolutionSplit(EvolutionModel):
    """Immutable three-way walk-forward split locked by the host."""

    train_start: dt.date
    train_end: dt.date
    val_start: dt.date
    val_end: dt.date
    holdout_start: dt.date
    holdout_end: dt.date
    all_dates: tuple[dt.date, ...]
    universe: tuple[str, ...]


def resolve_three_way_split(
    con: duckdb.DuckDBPyConnection,
    *,
    as_of: dt.date,
    window,
    pool_codes: Sequence[str] = (),
    train_days: int = 60,
    val_days: int = 20,
    min_holdout_days: int = 10,
    max_universe: int = 60,
) -> EvolutionSplit | None:
    """Compute non-overlapping Train / Val / Locked Holdout strictly with trade_date <= as_of."""
    holdout_days = max(getattr(window, "intervals", min_holdout_days), min_holdout_days)
    needed = train_days + val_days + holdout_days
    rows = con.execute(
        "SELECT DISTINCT trade_date FROM stock_stk_factor_pro "
        "WHERE trade_date <= ? ORDER BY trade_date DESC LIMIT ?",
        [as_of, needed],
    ).fetchall()
    dates = tuple(sorted(row[0] for row in rows))
    if len(dates) < needed:
        return None

    train_slice = dates[:train_days]
    val_slice = dates[train_days : train_days + val_days]
    holdout_slice = dates[train_days + val_days :]

    if pool_codes:
        universe = tuple(dict.fromkeys(code.strip() for code in pool_codes if code.strip()))[:max_universe]
    else:
        sym_rows = con.execute(
            "SELECT DISTINCT ts_code FROM stock_stk_factor_pro "
            "WHERE trade_date >= ? AND trade_date <= ? AND close_qfq IS NOT NULL "
            "ORDER BY ts_code LIMIT ?",
            [train_slice[0], holdout_slice[-1], max_universe],
        ).fetchall()
        universe = tuple(str(r[0]) for r in sym_rows)
    if not universe:
        return None

    return EvolutionSplit(
        train_start=train_slice[0],
        train_end=train_slice[-1],
        val_start=val_slice[0],
        val_end=val_slice[-1],
        holdout_start=holdout_slice[0],
        holdout_end=holdout_slice[-1],
        all_dates=dates,
        universe=universe,
    )


def load_price_panel(
    con: duckdb.DuckDBPyConnection,
    start: dt.date,
    end: dt.date,
    universe: Sequence[str],
) -> pl.DataFrame:
    schema = {"ts_code": pl.Utf8, "trade_date": pl.Date, "close": pl.Float64}
    if not universe:
        return pl.DataFrame(schema=schema)
    placeholders = ",".join("?" for _ in universe)
    rows = con.execute(
        f"""
        SELECT ts_code, trade_date, CAST(close_qfq AS DOUBLE) AS close
        FROM stock_stk_factor_pro
        WHERE trade_date >= ? AND trade_date <= ?
          AND close_qfq IS NOT NULL
          AND ts_code IN ({placeholders})
        ORDER BY trade_date, ts_code
        """,
        [start, end, *universe],
    ).fetchall()
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema, orient="row", strict=False)
```

In `src/stock_desk/evolution/service.py`:
1. Extend `evaluate_hypothesis(...)` parameters with `stage: ExperimentStage = "holdout"`, `iteration: int = 1`, `parent_experiment_id: str | None = None`, `expression_specs: Sequence[ExpressionFactorDraft] = ()`. Include `stage`, `iteration`, `parent_experiment_id`, and `expression_specs` in the `eid` hash payload and `EvolutionExperiment(...)` constructor.
2. In `decide_promotion(...)`, wrap `save_approval` and probation auto-close inside `with self.store.transaction():`: if `probation := self.store.get_probation_by_experiment(experiment_id)` exists and `self.store.latest_probation_status(probation.probation_id) != "closed"`, append `ProbationStatusEvent(event_id=evolution_id("pev", {...}), probation_id=probation.probation_id, event_date=decided_on, status="closed", reason=f"closed by {action}: {rationale}", decision_id=decision.decision_id)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_evolution_tools.py tests/test_evolution.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/stock_desk/evolution/splits.py src/stock_desk/evolution/service.py tests/test_evolution_tools.py
git commit -m "feat(evolution): add deterministic 3-way split and probation auto-close"
```

---

### Task 4: `factor_researcher` Declarative Role Package & Controlled Tools

**Files:**
- Modify: `src/stock_desk/roles/loader.py:16-35`
- Create: `src/stock_desk/roles/factor_researcher/manifest.yaml`
- Create: `src/stock_desk/roles/factor_researcher/SOUL.md`
- Create: `src/stock_desk/roles/factor_researcher/SKILL.md`
- Create: `src/stock_desk/tools/evolution_tools.py`
- Test: `tests/test_evolution_tools.py`

- [ ] **Step 1: Write failing tests for role loading and all 5 `evolution_tools` behaviors (budget, cloned registry, single-shot holdout, no-viable-candidate)**

Append to `tests/test_evolution_tools.py`:

```python
from stock_desk.factors.builtin import DEFAULT_REGISTRY
from stock_desk.roles.loader import load_roles
from stock_desk.tools.evolution_tools import EvolutionToolSession, evolution_tools


def test_factor_researcher_role_loads():
    roles = load_roles()
    assert "factor_researcher" in roles
    assert roles["factor_researcher"].kind == "evolution"


def test_evolution_tools_budget_holdout_lock_and_probation_enrollment(tmp_path):
    con, dates = _make_duckdb(tmp_path / "cache.duckdb", n_days=100)
    db = tmp_path / "evo.sqlite3"
    try:
        as_of = dates[-1]
        window = PerformanceWindow(
            start_date=dates[-11],
            end_date=dates[-1],
            intervals=10,
            total_return=-0.06,
            source_refs=tuple(f"p:{i}" for i in range(11)),
        )
        req = OptimizationRequest(
            request_id="req_tools_1",
            investor="yangjia",
            strategy_version="1",
            account_id="yangjia-paper",
            created_on=as_of,
            source_run_id="run:t1",
            window=window,
            questions=("如何改善弱转强过滤？",),
            proposal=OptimizationProposal(
                request_id="req_tools_1",
                investor="yangjia",
                strategy_version="1",
                account_id="yangjia-paper",
                submitted_on=as_of,
                analysis="高位乖离回撤",
                changes=("测试 bias_6 与短期动量表达式",),
                validation_plan="样本外 IC 验证",
            ),
        )
        split = resolve_three_way_split(con, as_of=as_of, window=window)
        assert split is not None
        before_ids = {s.factor_id for s in DEFAULT_REGISTRY.list_specs()}

        with EvolutionStore(db) as store:
            session = EvolutionToolSession(
                request=req,
                as_of=as_of,
                split=split,
                evolution_store=store,
                duckdb_con=con,
                current_factors=(),
                gate=EvolutionGate(min_sample_dates=5, min_abs_oos_ic=0.05, primary_horizon_days=1),
                max_rounds=3,
                max_experiments=6,
            )
            tools = {fn.__name__: fn for fn in evolution_tools(session)}
            assert set(tools) == {
                "review_context",
                "list_available_factors",
                "run_explore_experiment",
                "submit_for_holdout",
                "record_no_viable_candidate",
            }

            ctx = tools["review_context"]()
            assert ctx["request_id"] == "req_tools_1"
            assert "holdout_start" not in ctx  # Locked Holdout hidden during exploration

            avail = tools["list_available_factors"]()
            assert any(item["factor_id"] == "bias_6" for item in avail["factors"])

            # Run 1: built-in candidate
            r1 = tools["run_explore_experiment"](
                kind="factor_screen",
                summary="测试 bias_6",
                rationale="验证乖离过滤",
                candidate_factors=[{"factor_id": "bias_6", "role": "context_filter"}],
            )
            assert r1["stage"] == "explore"
            assert r1["iteration"] == 1
            assert r1["verdict"] == "pass"

            # Run 2: ad-hoc ExpressionFactor (must not leak into DEFAULT_REGISTRY)
            r2 = tools["run_explore_experiment"](
                kind="factor_screen",
                summary="测试短期动量表达式",
                rationale="验证动量连续性",
                expressions=[
                    {
                        "factor_id": "tmp_mom_3d",
                        "expression": "Delta(close, 3) / Delay(close, 3)",
                        "financial_hypothesis": "强势股3日动量在发酵期具有延续性",
                        "role": "weighted_score",
                    }
                ],
                parent_experiment_id=r1["experiment_id"],
            )
            assert r2["iteration"] == 2
            assert {s.factor_id for s in DEFAULT_REGISTRY.list_specs()} == before_ids

            # Submit for single-shot Locked Holdout
            sub = tools["submit_for_holdout"](
                experiment_id=r1["experiment_id"],
                factor_explanations=[
                    {
                        "factor_id": "bias_6",
                        "factor_version": "1",
                        "economic_rationale": "乖离率衡量短线偏离均线程度",
                        "suitable_regime": "退潮期防追高",
                        "invalidation_conditions": ["主升浪连续一字板阶段可能失效"],
                    }
                ],
                style_fit_note="适配养家短线情绪退潮保护",
                recommended_action="observe",
            )
            assert sub["holdout_verdict"] == "pass"
            assert sub["probation_id"] is not None
            assert sub["attempt_stats"]["total_experiments"] == 2

            # Second holdout submission is rejected
            with pytest.raises(ValueError, match="holdout already submitted"):
                tools["submit_for_holdout"](
                    experiment_id=r2["experiment_id"],
                    factor_explanations=[],
                    style_fit_note="retry",
                    recommended_action="observe",
                )
    finally:
        con.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_evolution_tools.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'stock_desk.tools.evolution_tools'`).

- [ ] **Step 3: Create the `factor_researcher` role package, update `loader.py`, and implement `src/stock_desk/tools/evolution_tools.py`**

1. In `src/stock_desk/roles/loader.py`: change `Manifest.kind` to `Literal["researcher", "investor", "router", "evolution"]`.
2. Create `src/stock_desk/roles/factor_researcher/manifest.yaml`:
   ```yaml
   name: factor_researcher
   kind: evolution
   display_name: 因子进化研究员
   description: 基于复盘提案在受控预算内探索可解释因子组合，提交锁定样本外终审并输出解释建议。
   ```
3. Create `src/stock_desk/roles/factor_researcher/SOUL.md` and `SKILL.md` defining its anti-overfitting discipline, style orthogonality (`buffett` vs `yangjia` vs `zuoshou`), 3-round / 6-experiment budget, mandatory financial hypothesis + invalidation conditions, and hard prohibition on activating rules.
4. Create `src/stock_desk/tools/evolution_tools.py` implementing `EvolutionToolSession` and `evolution_tools(session)`:
   - `review_context()`: returns `request_id`, `scope`, `proposal`, `current_factors`, `train_start/end`, `val_start/end`, `universe_size`, `prior_experiments` (never exposes `holdout_start/end`).
   - `list_available_factors()`: lists `DEFAULT_REGISTRY.list_specs()` plus `_BASE_COLUMNS` and `_OP_ALIASES` / allowed operators from `stock_desk.factors.expression`.
   - `run_explore_experiment(...)`: enforces `len(explore_exps) < max_experiments` and `iteration <= max_rounds`; builds cloned registry when `expressions` provided (using `ExpressionFactor` with `status="candidate"`); runs `EvolutionService(store, registry=cloned).evaluate_hypothesis(..., oos_start=split.val_start, oos_end=split.val_end, stage="explore", iteration=iteration, parent_experiment_id=parent_experiment_id, expression_specs=drafts)`. Returns compact metrics + gate checks.
   - `submit_for_holdout(...)`: enforces single-shot per `request_id`; reconstructs cloned registry from the chosen explore experiment's `expression_specs` and `factor_reports` bindings; runs `evaluate_hypothesis(..., oos_start=split.holdout_start, oos_end=split.holdout_end, stage="holdout")`; computes `AttemptStats` across all explore/holdout experiments for `request_id`; saves `EvolutionAdvisory`; if `verdict == "pass"`, saves `ProbationRecord` (`target_trading_days=default_probation_days(scope.investor)`) and initial `ProbationStatusEvent(status="observing")`.
   - `record_no_viable_candidate(...)`: enforces single-shot terminal advisory if no holdout submitted; saves `EvolutionAdvisory(recommended_action="reject")` with actual `AttemptStats`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_evolution_tools.py tests/test_evolution.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/stock_desk/roles/loader.py src/stock_desk/roles/factor_researcher/ src/stock_desk/tools/evolution_tools.py tests/test_evolution_tools.py
git commit -m "feat(evolution): add factor_researcher role and bounded evolution tools"
```

---

### Task 5: Deterministic Daily Counterfactual Probation Tracker (`ProbationTracker`)

**Files:**
- Create: `src/stock_desk/evolution/probation.py`
- Modify: `src/stock_desk/evolution/__init__.py`
- Test: `tests/test_probation_tracker.py`

- [ ] **Step 1: Write failing tests for daily counterfactual diffing, delayed `T+5` settlement, degradation flagging, and completion**

Create `tests/test_probation_tracker.py`:

```python
"""Deterministic tests for ProbationTracker daily forward evaluation and settlement."""

from __future__ import annotations

import datetime as dt

import pytest

from stock_desk.contracts import DbEvidence
from stock_desk.evolution.models import (
    AttemptStats,
    EvolutionAdvisory,
    EvolutionExperiment,
    EvolutionHypothesis,
    ProbationRecord,
    ProbationStatusEvent,
)
from stock_desk.evolution.probation import ProbationTracker
from stock_desk.evolution.store import EvolutionStore
from stock_desk.factors.evaluator import FactorEvalReport
from stock_desk.factors.models import StrategyFactorBinding
from stock_desk.investor.models import ActionAudit, ActionCheck, ActionIntent, InvestorScope
from stock_desk.router.models import PerformanceWindow


def _setup_probation(store: EvolutionStore, *, target_days: int = 3) -> ProbationRecord:
    scope = InvestorScope(investor="yangjia", account_id="yangjia-paper", strategy_version="1")
    window = PerformanceWindow(
        start_date=dt.date(2026, 11, 1),
        end_date=dt.date(2026, 11, 20),
        intervals=2,
        total_return=-0.05,
        source_refs=("p:1", "p:2", "p:3"),
    )
    hyp = store.save_hypothesis(
        EvolutionHypothesis(
            hypothesis_id="hyp_p1",
            request_id="req_p1",
            scope=scope,
            created_on=dt.date(2026, 11, 25),
            kind="factor_screen",
            summary="bias_6 filter",
            rationale="block overextended buys",
            source_window=window,
            candidate_factors=(
                StrategyFactorBinding(
                    factor_id="bias_6",
                    factor_version="1",
                    role="context_filter",
                    interpretation="block when bias_6 > 0.08",
                ),
            ),
        )
    )
    exp = store.save_experiment(
        EvolutionExperiment(
            experiment_id="exp_p1",
            hypothesis_id=hyp.hypothesis_id,
            request_id="req_p1",
            scope=scope,
            evaluated_on=dt.date(2026, 11, 25),
            train_start=dt.date(2026, 8, 1),
            train_end=dt.date(2026, 10, 1),
            oos_start=dt.date(2026, 10, 2),
            oos_end=dt.date(2026, 11, 24),
            factor_reports=(FactorEvalReport(factor_id="bias_6", factor_version="1"),),
            verdict="pass",
            summary="passed",
        )
    )
    adv = store.save_advisory(
        EvolutionAdvisory(
            advisory_id="adv_p1",
            request_id="req_p1",
            hypothesis_id=hyp.hypothesis_id,
            experiment_id=exp.experiment_id,
            scope=scope,
            created_on=dt.date(2026, 11, 25),
            style_fit_note="短线适用",
            attempt_stats=AttemptStats(total_experiments=1, val_passed=1, holdout_passed=1),
            recommended_action="observe",
            summary="observe",
        )
    )
    prob = store.save_probation(
        ProbationRecord(
            probation_id="prob_p1",
            experiment_id=exp.experiment_id,
            hypothesis_id=hyp.hypothesis_id,
            advisory_id=adv.advisory_id,
            request_id="req_p1",
            scope=scope,
            started_on=dt.date(2026, 11, 25),
            target_trading_days=target_days,
        )
    )
    store.save_probation_event(
        ProbationStatusEvent(
            event_id="pev_p1_init",
            probation_id=prob.probation_id,
            event_date=dt.date(2026, 11, 25),
            status="observing",
            reason="holdout passed",
        )
    )
    return prob


def _pass_buy_audit(scope: InvestorScope, code: str, day: dt.date) -> ActionAudit:
    intent = ActionIntent(
        action_id=f"act_{day.isoformat()}_{code}",
        scope=scope,
        ts_code=code,
        as_of=day,
        action="buy",
        reason="test buy",
        source_refs=("run:1",),
    )
    check = ActionCheck(
        action_id=intent.action_id,
        scope=scope,
        as_of=day,
        status="pass",
        checker_revision="test",
        input_hash="a" * 16,
        rules_hash="b" * 16,
        results=(),
    )
    return ActionAudit(action=intent, check=check, recorded_at="2026-11-26T15:00:00+08:00")


def test_probation_tracker_advances_settles_and_completes(tmp_path):
    db = tmp_path / "evo.sqlite3"
    prices = {
        ("000001.SZ", dt.date(2026, 11, 26)): 10.0,
        ("000001.SZ", dt.date(2026, 11, 27)): 9.8,
        ("000001.SZ", dt.date(2026, 11, 30)): 9.6,
        ("000001.SZ", dt.date(2026, 12, 1)): 9.5,
    }
    with EvolutionStore(db) as store:
        prob = _setup_probation(store, target_days=3)
        tracker = ProbationTracker(store, settlement_horizon_days=2)

        ev_day1 = {
            "000001.SZ": (
                DbEvidence(table="stock_stk_factor_pro", field="bias1_qfq", trade_date=dt.date(2026, 11, 26), value=12.0),
            )
        }
        r1 = tracker.advance_day(
            dt.date(2026, 11, 26),
            evidence_by_scope={prob.scope: ev_day1},
            actions_by_scope={prob.scope: (_pass_buy_audit(prob.scope, "000001.SZ", dt.date(2026, 11, 26)),)},
            nav_by_scope={prob.scope: 1.00},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert len(r1) == 1
        assert r1[0].counterfactual_diffs[0].candidate_effect == "would_block"
        # No premature settlement on day 1
        assert store.list_probation_settlements(prob.probation_id, as_of=dt.date(2026, 11, 26)) == ()

        # Day 2: still observing
        tracker.advance_day(
            dt.date(2026, 11, 27),
            evidence_by_scope={prob.scope: {"000001.SZ": ()}},
            actions_by_scope={prob.scope: ()},
            nav_by_scope={prob.scope: 0.99},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert store.latest_probation_status(prob.probation_id, as_of=dt.date(2026, 11, 27)) == "observing"

        # Day 3: reaches horizon=2 settlement for Day 1 (10.0 -> 9.6 => blocked -4% => +0.04 delta) and target_days=3
        tracker.advance_day(
            dt.date(2026, 11, 30),
            evidence_by_scope={prob.scope: {"000001.SZ": ()}},
            actions_by_scope={prob.scope: ()},
            nav_by_scope={prob.scope: 0.98},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        stls = store.list_probation_settlements(prob.probation_id, as_of=dt.date(2026, 11, 30))
        assert len(stls) == 1
        assert stls[0].realized_return_delta == pytest.approx(0.04)
        assert (
            store.latest_probation_status(prob.probation_id, as_of=dt.date(2026, 11, 30))
            == "ready_for_decision"
        )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_probation_tracker.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'stock_desk.evolution.probation'`).

- [ ] **Step 3: Implement `src/stock_desk/evolution/probation.py` and export `ProbationTracker`**

Implement `ProbationTracker` in `src/stock_desk/evolution/probation.py`:
- Constructor: `__init__(self, store: EvolutionStore, *, settlement_horizon_days: int = 5, degradation_threshold: float = -0.02, min_degradation_settlements: int = 3)`.
- `advance_day(as_of, *, evidence_by_scope, actions_by_scope, nav_by_scope, price_lookup, duckdb_con=None) -> list[ProbationObservation]`:
  1. Lists all probations with `started_on <= as_of` whose `latest_probation_status(probation_id, as_of=as_of)` is in `{"observing", "flagged_degraded"}`.
  2. Rebuilds candidate factors (including `ExpressionFactor` from `experiment.expression_specs`) in a cloned `FactorRegistry`.
  3. Computes factor observations for each symbol in `evidence_by_scope.get(prob.scope, {})` with `FactorContext(evidence=ev, duckdb_con=duckdb_con)`.
  4. Compares against passing `buy`/`increase` actions in `actions_by_scope.get(prob.scope, ())`:
     - For `hard_gate` / `context_filter` bindings: if computed value is non-null and triggers a filter bound (or negative z/extreme positive bias), emits `would_block`; if no buy action exists and factor value is strongly positive, emits `would_highlight`; otherwise `aligned`.
     - For `weighted_score` / `reference` bindings: emits `rank_shift` or `aligned`.
  5. Saves immutable `ProbationObservation` (idempotent on `(probation_id, trade_date)`).
  6. Settles prior unsettled `would_block` / `would_highlight` diffs whose observation index is `>= settlement_horizon_days` trading days before `as_of`: computes `ret = (price_as_of - price_src) / price_src`, sets `delta = -ret` for `would_block` and `+ret` for `would_highlight`, and persists `ProbationSettlement(settled_on=as_of, ...)`.
  7. Status transitions:
     - If `len(observations) >= prob.target_trading_days`: append `ProbationStatusEvent(status="ready_for_decision")`.
     - Else if `len(settlements) >= min_degradation_settlements` and `sum(s.realized_return_delta for s in settlements) <= degradation_threshold` and current status != `"flagged_degraded"`: append `ProbationStatusEvent(status="flagged_degraded")`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_probation_tracker.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/stock_desk/evolution/probation.py src/stock_desk/evolution/__init__.py tests/test_probation_tracker.py
git commit -m "feat(evolution): implement deterministic ProbationTracker with delayed settlement"
```

---

### Task 6: Router Reporting, Investor Read-Only Advisories & CLI Integration

**Files:**
- Modify: `src/stock_desk/router/models.py`
- Modify: `src/stock_desk/router/summary.py`
- Modify: `src/stock_desk/tools/router_tools.py`
- Modify: `src/stock_desk/router/display.py`
- Modify: `src/stock_desk/tools/investor_tools.py`
- Modify: `src/stock_desk/evolution/commands.py`
- Modify: `src/stock_desk/router/commands.py`
- Test: `tests/test_harness_evolution.py`

- [ ] **Step 1: Write failing tests for Router tiered projection, Markdown rendering, Investor read-only `ToolState.evolution_advisories`, and CLI `evolution list`**

Create `tests/test_harness_evolution.py` (first half testing Router + InvestorTools + CLI):

```python
"""End-to-end tests for Router evolution reporting, investor advisories, and Harness evolve loop."""

from __future__ import annotations

import datetime as dt

from stock_desk.cli import main as cli_main
from stock_desk.contracts import Budget, JobKind, JobStatus, RunReport
from stock_desk.evolution.models import (
    AttemptStats,
    EvolutionAdvisory,
    EvolutionExperiment,
    EvolutionHypothesis,
    ProbationRecord,
    ProbationStatusEvent,
)
from stock_desk.evolution.store import EvolutionStore
from stock_desk.investor.models import InvestorScope
from stock_desk.router.display import MarkdownDisplaySkill
from stock_desk.router.models import PerformanceWindow
from stock_desk.router.summary import build_report, builtin_definitions
from stock_desk.store.sqlite import StateStore
from stock_desk.tools.investor_tools import InvestorTools
from stock_desk.tools.router_tools import compact_report


def test_router_tiered_probation_and_investor_readonly_advisories(tmp_path, capsys):
    state_db = tmp_path / "state.sqlite3"
    evo_db = tmp_path / "evo.sqlite3"
    day = dt.date(2026, 12, 1)
    buffett_scope = InvestorScope(investor="buffett", account_id="buffett-paper", strategy_version="1")
    yangjia_scope = InvestorScope(investor="yangjia", account_id="yangjia-paper", strategy_version="1")
    window = PerformanceWindow(
        start_date=dt.date(2026, 11, 1),
        end_date=dt.date(2026, 11, 25),
        intervals=2,
        total_return=-0.04,
        source_refs=("p:1", "p:2", "p:3"),
    )
    with EvolutionStore(evo_db) as evo:
        for idx, (scope, status) in enumerate(
            [(buffett_scope, "observing"), (yangjia_scope, "ready_for_decision")], start=1
        ):
            hyp = evo.save_hypothesis(
                EvolutionHypothesis(
                    hypothesis_id=f"hyp_r{idx}",
                    request_id=f"req_r{idx}",
                    scope=scope,
                    created_on=day,
                    kind="factor_screen",
                    summary=f"summary {idx}",
                    rationale="test",
                    source_window=window,
                )
            )
            exp = evo.save_experiment(
                EvolutionExperiment(
                    experiment_id=f"exp_r{idx}",
                    hypothesis_id=hyp.hypothesis_id,
                    request_id=f"req_r{idx}",
                    scope=scope,
                    evaluated_on=day,
                    train_start=dt.date(2026, 8, 1),
                    train_end=dt.date(2026, 10, 1),
                    oos_start=dt.date(2026, 10, 2),
                    oos_end=dt.date(2026, 11, 25),
                    verdict="pass",
                    summary="pass",
                )
            )
            adv = evo.save_advisory(
                EvolutionAdvisory(
                    advisory_id=f"adv_r{idx}",
                    request_id=f"req_r{idx}",
                    hypothesis_id=hyp.hypothesis_id,
                    experiment_id=exp.experiment_id,
                    scope=scope,
                    created_on=day,
                    style_fit_note="价投短期逆风提醒" if scope.investor == "buffett" else "短线适用",
                    attempt_stats=AttemptStats(total_experiments=3, val_passed=1, holdout_passed=1),
                    recommended_action="observe",
                    summary=f"advisory {idx}",
                )
            )
            prob = evo.save_probation(
                ProbationRecord(
                    probation_id=f"prob_r{idx}",
                    experiment_id=exp.experiment_id,
                    hypothesis_id=hyp.hypothesis_id,
                    advisory_id=adv.advisory_id,
                    request_id=f"req_r{idx}",
                    scope=scope,
                    started_on=day,
                    target_trading_days=20 if scope.investor == "buffett" else 10,
                )
            )
            evo.save_probation_event(
                ProbationStatusEvent(
                    event_id=f"pev_r{idx}",
                    probation_id=prob.probation_id,
                    event_date=day,
                    status=status,
                    reason=status,
                )
            )

    run = RunReport(
        run_id="run-evo-test",
        trade_date=day,
        kind=JobKind.DAILY_SIGNAL,
        started_at="2026-12-01T15:00:00+08:00",
        finished_at="2026-12-01T15:05:00+08:00",
        status=JobStatus.DONE,
        budget=Budget(max_llm_calls=50, used_llm_calls=5),
    )
    defs = builtin_definitions()
    with StateStore(state_db) as store, EvolutionStore(evo_db, read_only=True) as evo:
        report = build_report(run, defs, store, persist=False, evolution_store=evo)
        assert report.evolution_summary is not None
        compact = compact_report(report)
        assert "evolution" in compact
        assert len(compact["evolution"]["probations"]) == 2
        ready = [p for p in compact["evolution"]["probations"] if p["status"] == "ready_for_decision"]
        assert len(ready) == 1
        assert "stock-desk evolution decide" in ready[0]["decide_command"]

        md = MarkdownDisplaySkill().render(report)
        assert "## 因子进化与考察期进展" in md
        assert "ready_for_decision" in md

        # InvestorTool state exposes only own-scope read-only advisories
        buffett_def = next(d for d in defs if d.investor == "buffett")
        b_state = InvestorTools(buffett_def, day, store, evolution_store=evo).state()
        assert len(b_state.evolution_advisories) == 1
        assert b_state.evolution_advisories[0]["advisory_id"] == "adv_r1"

    rc = cli_main(["evolution", "--evolution-db", str(evo_db), "list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "observing" in out and "ready_for_decision" in out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_harness_evolution.py::test_router_tiered_probation_and_investor_readonly_advisories -v`
Expected: FAIL (`TypeError: build_report() got an unexpected keyword argument 'evolution_store'`).

- [ ] **Step 3: Implement Router models/summary/compact/display, `InvestorTools.state()` read-only projection, and CLI updates**

1. `src/stock_desk/router/models.py`: add `EvolutionAdvisoryDigest`, `ProbationReportItem`, `EvolutionReportSummary` (`RouterModel` subclasses) and optional `evolution_summary: EvolutionReportSummary | None = None` on `RouterReport`.
2. `src/stock_desk/router/summary.py`: accept optional `evolution_store=None` on `build_report(...)`; when provided, build `EvolutionReportSummary` strictly at `as_of=run.trade_date` (including `recent_advisories` and tiered `probations` with `decide_command` for `ready_for_decision`/`flagged_degraded`).
3. `src/stock_desk/tools/router_tools.py`: include `"evolution"` key in `compact_report()` when `report.evolution_summary` is not `None`, keeping `observing` compact and expanding `ready_for_decision`/`flagged_degraded`.
4. `src/stock_desk/router/display.py`: render `## 因子进化与考察期进展` in `MarkdownDisplaySkill.render()` when `report.evolution_summary` has advisories or probations.
5. `src/stock_desk/tools/investor_tools.py`: add optional `evolution_store=None` to `InvestorTools.__init__` and `evolution_advisories: tuple[dict, ...] = ()` to `ToolState` (omitted when empty in `_serialize` to keep existing snapshots clean). Project at most 3 own-scope holdout-passed advisories with active status (`observing` / `ready_for_decision`) and `created_on <= self.as_of`.
6. `src/stock_desk/evolution/commands.py`: in `_cmd_list`, append `attempts=<val>/<total>` and probation status (`observing X/N`, `flagged_degraded`, `ready_for_decision`, `closed`).
7. `src/stock_desk/router/commands.py`: add `--evolution-db` (`type=Path, default=None`) to `run-harness` and forward `evolution_db=args.evolution_db` to `run_harness(...)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_harness_evolution.py tests/test_router.py tests/test_investor_tools.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/stock_desk/router/models.py src/stock_desk/router/summary.py src/stock_desk/tools/router_tools.py src/stock_desk/router/display.py src/stock_desk/tools/investor_tools.py src/stock_desk/evolution/commands.py src/stock_desk/router/commands.py tests/test_harness_evolution.py
git commit -m "feat(router,investor): surface tiered evolution advisories and probation progress"
```

---

### Task 7: Harness Integration (`advance_probations` + `evolve`), End-to-End Tests & Docs Sync

**Files:**
- Modify: `src/stock_desk/harness/runner.py`
- Modify: `docs/01-现状.md`
- Test: `tests/test_harness_evolution.py`

- [ ] **Step 1: Write failing Harness end-to-end tests (skip without new proposal, trigger on new proposal, allowlist isolation, `--dry-run` isolation)**

Append to `tests/test_harness_evolution.py`:

```python
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from stock_desk.harness.runner import run_harness
from stock_desk.router.models import OptimizationProposal, OptimizationRequest


class _ScriptedModel(GenericFakeChatModel):
    """Deterministic tool-calling model for Harness evolution tests."""

    def bind_tools(self, tools, **kwargs):
        return self


def test_harness_skips_evolve_when_no_new_proposals(tmp_path):
    state_db = tmp_path / "state.sqlite3"
    evo_db = tmp_path / "evo.sqlite3"
    model = _ScriptedModel(messages=iter([AIMessage(content="无待复盘项，汇总完成。")]))
    report = run_harness(
        dt.date(2026, 12, 1),
        investors=("yangjia",),
        mode="review",
        state_db=state_db,
        evolution_db=evo_db,
        model=model,
        temporary_replay=True,
    )
    assert report.source_run.status.value == "done"
    with EvolutionStore(evo_db, read_only=True) as evo:
        assert evo.list_hypotheses() == ()
        assert evo.list_advisories() == ()


def test_harness_evolve_dry_run_does_not_mutate_source_evolution_db(tmp_path):
    state_db = tmp_path / "state.sqlite3"
    evo_db = tmp_path / "evo.sqlite3"
    day = dt.date(2026, 12, 1)
    with EvolutionStore(evo_db) as evo:
        assert evo.list_hypotheses() == ()
    model = _ScriptedModel(messages=iter([AIMessage(content="dry-run 汇总完成。")]))
    report = run_harness(
        day,
        investors=("yangjia",),
        mode="review",
        dry_run=True,
        state_db=state_db,
        evolution_db=evo_db,
        model=model,
    )
    assert report.preview is True
    with EvolutionStore(evo_db, read_only=True) as evo:
        assert evo.list_hypotheses() == ()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_harness_evolution.py -v`
Expected: FAIL (`TypeError: run_harness() got an unexpected keyword argument 'evolution_db'`).

- [ ] **Step 3: Implement `_evolution_workspace`, `advance_probations()`, and `evolve()` in `src/stock_desk/harness/runner.py`**

In `src/stock_desk/harness/runner.py`:
1. Add `_evolution_workspace(path: Path | None, *, dry_run: bool)` mirroring `_broker_workspace` (using `EvolutionStore(path, threaded=True)` and SQLite `.backup()` into a temp directory when `dry_run=True`).
2. Pass `evolution_store` into `_Run.__init__`, `InvestorTools(..., evolution_store=evolution_store)`, and `build_report(..., evolution_store=self.evolution_store)`.
3. Add `_Run.advance_probations()`:
   - If `self.evolution_store is None`, return immediately.
   - Build `evidence_by_scope` from `self.assigned`, `actions_by_scope` from `self.repository.actions(bound.scope, self.as_of, current=True)`, `nav_by_scope` from latest paper snapshot, and `price_lookup` from `self.data` / DuckDB.
   - Run `ProbationTracker(self.evolution_store).advance_day(...)`, catching expected errors into `self.errors`.
4. Add `_Run.evolve()`:
   - If `self.evolution_store is None`, return immediately.
   - Find answered `OptimizationRequest`s (`request.proposal is not None` and `request.proposal.submitted_on <= self.as_of`) for selected investors that have no existing experiments (`not self.evolution_store.list_experiments(request_id=req.request_id)`).
   - If none, return immediately (zero LLM cost).
   - For each new request, compute `resolve_three_way_split(...)` using DuckDB (strictly `trade_date <= self.as_of`). If `None`, record `insufficient_data` advisory without waking the agent; otherwise spawn `self.child("factor_researcher", evolution_tools(session), instruction)` and invoke `self.phase("evolve", ..., children)`.
5. Wire into `run_harness(..., evolution_db: Path | None = None)`:
   - In `--mode daily`: call `run.advance_probations()` after `settle_paper`, then `run.review()`, then `run.evolve()`, then `summary`.
   - In `--mode review`: call `run.review()`, then `run.evolve()`, then `summary`.
   - In `--mode premarket`: unchanged.

- [ ] **Step 4: Run targeted and full test suite + ruff checks**

Run:
```bash
.venv/bin/python -m pytest tests/test_evolution_agent_models.py tests/test_evolution_tools.py tests/test_probation_tracker.py tests/test_harness_evolution.py -v
.venv/bin/python -m pytest tests/ -q
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
```
Expected: All new tests PASS, full suite PASS (no regressions), ruff check & format PASS.

- [ ] **Step 5: Sync `docs/01-现状.md` and commit**

Add a dated section to `docs/01-现状.md` documenting the `factor_researcher` role, `ProbationTracker`, `--evolution-db`, verification results, and remaining boundaries (still no automatic rule promotion; requires manual `evolution decide`).

```bash
git add src/stock_desk/harness/runner.py tests/test_harness_evolution.py docs/01-现状.md
git commit -m "feat(harness): integrate event-driven factor evolution and daily probation tracking"
```
