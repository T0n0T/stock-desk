"""Host-bound tools for the declarative factor researcher role.

The session object is assembled by the host.  The role receives only the five
callables returned by :func:`evolution_tools`, so split dates, the locked
universe, storage and registry ownership remain outside the model boundary.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import duckdb
import polars as pl

from stock_desk.evolution.models import (
    AttemptStats,
    EvolutionAdvisory,
    EvolutionExperiment,
    EvolutionGate,
    ExperimentKind,
    ExpressionFactorDraft,
    FactorExplanation,
    ProbationRecord,
    ProbationStatusEvent,
    default_probation_days,
    evolution_id,
    expression_factor_spec,
)
from stock_desk.evolution.service import EvolutionService
from stock_desk.evolution.splits import EvolutionSplit
from stock_desk.evolution.store import EvolutionStore
from stock_desk.factors.builtin import DEFAULT_REGISTRY
from stock_desk.factors.expression import ExpressionFactor, expression_metadata
from stock_desk.factors.models import (
    FactorContext,
    StrategyFactorBinding,
)
from stock_desk.factors.registry import FactorRegistry
from stock_desk.investor.models import InvestorScope
from stock_desk.router.models import OptimizationRequest


@dataclass
class EvolutionToolSession:
    """Host-owned state for one factor researcher invocation."""

    request: OptimizationRequest
    as_of: dt.date
    split: EvolutionSplit
    evolution_store: EvolutionStore
    duckdb_con: duckdb.DuckDBPyConnection
    current_factors: tuple[StrategyFactorBinding, ...] = ()
    gate: EvolutionGate = field(default_factory=EvolutionGate)
    max_rounds: int = 3
    max_experiments: int = 6
    price_panel: pl.DataFrame | None = None
    factor_context: FactorContext | None = None
    horizons: tuple[int, ...] = (1, 5, 20)
    experiment_bindings: dict[str, tuple[StrategyFactorBinding, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.as_of = dt.date.fromisoformat(str(self.as_of))
        if self.max_rounds < 1 or self.max_rounds > 3:
            raise ValueError("max_rounds must be between 1 and 3")
        if self.max_experiments < 1 or self.max_experiments > 6:
            raise ValueError("max_experiments must be between 1 and 6")
        if self.request.proposal is None:
            raise ValueError("factor evolution requires a recorded optimization proposal")
        if self.request.created_on > self.as_of:
            raise ValueError("optimization request created_on cannot exceed as_of")
        if self.request.proposal.submitted_on > self.as_of:
            raise ValueError("optimization proposal submitted_on cannot exceed as_of")
        if self.request.window.end_date > self.as_of:
            raise ValueError("request source window cannot end after as_of")
        if self.split.holdout_end > self.as_of:
            raise ValueError("locked holdout cannot extend beyond as_of")
        if self.price_panel is None:
            from stock_desk.evolution.splits import load_price_panel

            self.price_panel = load_price_panel(
                self.duckdb_con,
                self.split.train_start,
                self.split.holdout_end,
                self.split.universe,
            )
        if self.factor_context is None:
            self.factor_context = FactorContext(con=self.duckdb_con)

    @property
    def scope(self) -> InvestorScope:
        return InvestorScope(
            investor=self.request.investor,
            account_id=self.request.account_id,
            strategy_version=self.request.strategy_version,
        )

    def experiments(self) -> tuple[EvolutionExperiment, ...]:
        return self.evolution_store.list_experiments(
            request_id=self.request.request_id, as_of=self.as_of
        )

    def terminal(self) -> bool:
        return bool(
            self.evolution_store.list_advisories(
                request_id=self.request.request_id, as_of=self.as_of
            )
            or self.evolution_store.list_experiments(
                request_id=self.request.request_id, stage="holdout", as_of=self.as_of
            )
        )

    def ensure_open(self) -> None:
        if self.terminal():
            raise ValueError("terminal decision already recorded for request")


_factor_spec = expression_factor_spec


def _registry_and_bindings(
    candidate_factors: tuple[StrategyFactorBinding, ...],
    expressions: tuple[ExpressionFactorDraft, ...],
) -> tuple[FactorRegistry, tuple[StrategyFactorBinding, ...]]:
    registry = DEFAULT_REGISTRY.clone()
    bindings = list(candidate_factors)
    for draft in expressions:
        if registry.has(draft.factor_id, draft.factor_version):
            raise ValueError(
                f"expression factor ID conflicts with existing registry factor: "
                f"{draft.factor_id}@{draft.factor_version}"
            )
        factor = ExpressionFactor(_factor_spec(draft), draft.expression, draft.financial_hypothesis)
        registry.register(factor, replace=False)
        bindings.append(
            StrategyFactorBinding(
                factor_id=draft.factor_id,
                factor_version=draft.factor_version,
                role=draft.role,
                interpretation=draft.financial_hypothesis,
            )
        )
    return registry, tuple(bindings)


def _compact_experiment(experiment: EvolutionExperiment, remaining: int) -> dict[str, Any]:
    factor_metrics = []
    for report in experiment.factor_reports:
        horizons = []
        for metric in report.horizons:
            horizons.append(
                {
                    "horizon_days": metric.horizon_days,
                    "sample_dates": metric.sample_dates,
                    "coverage_ratio": metric.coverage_ratio,
                    "in_sample_ic": metric.in_sample_ic,
                    "out_of_sample_ic": metric.out_of_sample_ic,
                    "icir": metric.icir,
                }
            )
        factor_metrics.append(
            {
                "factor_id": report.factor_id,
                "factor_version": report.factor_version,
                "horizons": horizons,
            }
        )
    return {
        "experiment_id": experiment.experiment_id,
        "hypothesis_id": experiment.hypothesis_id,
        "stage": experiment.stage,
        "iteration": experiment.iteration,
        "parent_experiment_id": experiment.parent_experiment_id,
        "verdict": experiment.verdict,
        "gate_checks": [item.model_dump(mode="json") for item in experiment.gate_checks],
        "factor_metrics": factor_metrics,
        "remaining_experiments": remaining,
    }


def evolution_tools(session: EvolutionToolSession):
    """Return the exactly five host-bound evolution tools."""

    def review_context() -> dict[str, Any]:
        """Return the bound optimization request, current factors, Train/Val dates, and prior attempts.

        Locked Holdout dates are intentionally omitted from the returned payload.
        """
        experiments = session.experiments()
        explore_count = sum(1 for item in experiments if item.stage == "explore")
        return {
            "request_id": session.request.request_id,
            "scope": session.scope.model_dump(mode="json"),
            "proposal": session.request.proposal.model_dump(mode="json")
            if session.request.proposal
            else None,
            "current_factors": [item.model_dump(mode="json") for item in session.current_factors],
            "train_start": session.split.train_start.isoformat(),
            "train_end": session.split.train_end.isoformat(),
            "val_start": session.split.val_start.isoformat(),
            "val_end": session.split.val_end.isoformat(),
            "universe_size": len(session.split.universe),
            "remaining_experiments": max(0, session.max_experiments - explore_count),
            "prior_experiments": [
                {
                    "experiment_id": item.experiment_id,
                    "stage": item.stage,
                    "iteration": item.iteration,
                    "verdict": item.verdict,
                }
                for item in experiments
            ],
        }

    def list_available_factors() -> dict[str, Any]:
        """List built-in factor specs plus allowed expression columns, suffixes, and operators."""
        meta = expression_metadata()
        return {
            "built_in_factors": [
                spec.model_dump(mode="json") for spec in DEFAULT_REGISTRY.list_specs()
            ],
            "expression_columns": meta["base_columns"],
            "expression_column_suffixes": meta["column_suffixes"],
            "expression_column_suffix_note": meta["column_suffix_note"],
            "expression_operators": meta["operators"],
        }

    def run_explore_experiment(
        kind: ExperimentKind,
        summary: str,
        rationale: str,
        candidate_factors: Sequence[StrategyFactorBinding] = (),
        expressions: Sequence[ExpressionFactorDraft] = (),
        parent_experiment_id: str | None = None,
        proposed_rule_notes: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Run one Train/Val exploration experiment within round and experiment budgets.

        Args:
            kind: Experiment category (e.g. 'factor_screen', 'factor_binding_change').
            summary: Concise hypothesis summary.
            rationale: Economic rationale for this exploration.
            candidate_factors: Optional built-in factor bindings; defaults to current factors.
            expressions: Optional ad-hoc ExpressionFactorDraft specs evaluated in a cloned registry.
            parent_experiment_id: Optional prior explore experiment ID to advance the round.
            proposed_rule_notes: Optional notes on downstream rule adjustments.

        Rejects duplicate/conflicting factor IDs, exhausted budgets, or post-terminal calls.
        Returns compact metrics, gate checks, lineage fields, and remaining experiment count.
        """
        with session.evolution_store.transaction():
            return _run_explore_experiment(
                kind,
                summary,
                rationale,
                candidate_factors,
                expressions,
                parent_experiment_id,
                proposed_rule_notes,
            )

    def _run_explore_experiment(
        kind: ExperimentKind,
        summary: str,
        rationale: str,
        candidate_factors: Sequence[StrategyFactorBinding],
        expressions: Sequence[ExpressionFactorDraft],
        parent_experiment_id: str | None,
        proposed_rule_notes: Sequence[str],
    ) -> dict[str, Any]:
        session.ensure_open()
        prior = session.evolution_store.list_experiments(
            request_id=session.request.request_id, stage="explore", as_of=session.as_of
        )
        if len(prior) >= session.max_experiments:
            raise ValueError("max_experiments budget exceeded")
        if parent_experiment_id is None:
            iteration = 1
        else:
            parent = session.evolution_store.get_experiment(parent_experiment_id)
            if parent is None or parent.request_id != session.request.request_id:
                raise ValueError("parent experiment does not belong to this request")
            if parent.scope != session.scope:
                raise ValueError("parent experiment scope does not match session scope")
            if parent.stage != "explore":
                raise ValueError("parent experiment must be an explore experiment")
            if parent.evaluated_on > session.as_of:
                raise ValueError("parent experiment evaluated_on exceeds session as_of")
            iteration = parent.iteration + 1
        if iteration > session.max_rounds:
            raise ValueError("max_rounds budget exceeded")

        candidate = (
            tuple(
                item
                if isinstance(item, StrategyFactorBinding)
                else StrategyFactorBinding.model_validate(item)
                for item in candidate_factors
            )
            or session.current_factors
        )
        candidate_ids = [(binding.factor_id, binding.factor_version) for binding in candidate]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("candidate factor IDs must be unique within an experiment")
        drafts = tuple(
            item
            if isinstance(item, ExpressionFactorDraft)
            else ExpressionFactorDraft.model_validate(item)
            for item in expressions
        )
        expression_ids = [(draft.factor_id, draft.factor_version) for draft in drafts]
        if len(expression_ids) != len(set(expression_ids)):
            raise ValueError("expression factor IDs must be unique within an experiment")
        if set(expression_ids) & set(candidate_ids):
            raise ValueError("expression factor IDs must not duplicate candidate factor IDs")
        if not candidate and not drafts:
            raise ValueError("at least one candidate factor or expression is required")
        registry, bindings = _registry_and_bindings(tuple(candidate), drafts)
        for binding in bindings:
            if not registry.has(binding.factor_id, binding.factor_version):
                raise ValueError(
                    f"unknown candidate factor: {binding.factor_id}@{binding.factor_version}"
                )
        session_service = EvolutionService(session.evolution_store, registry=registry)
        hypothesis = session_service.propose_from_review(
            session.request,
            created_on=session.as_of,
            kind=kind,
            summary=summary,
            rationale=rationale,
            candidate_factors=bindings,
            proposed_rule_notes=tuple(proposed_rule_notes),
        )
        service = EvolutionService(session.evolution_store, registry=registry)
        experiment = service.evaluate_hypothesis(
            hypothesis.hypothesis_id,
            evaluated_on=session.as_of,
            train_start=session.split.train_start,
            train_end=session.split.train_end,
            oos_start=session.split.val_start,
            oos_end=session.split.val_end,
            price_panel=session.price_panel.filter(pl.col("trade_date") <= session.split.val_end),
            ctx=session.factor_context,
            dates=tuple(day for day in session.split.all_dates if day <= session.split.val_end),
            universe=session.split.universe,
            horizons=session.horizons,
            gate=session.gate,
            candidate_factors=bindings,
            stage="explore",
            iteration=iteration,
            parent_experiment_id=parent_experiment_id,
            expression_specs=drafts,
        )
        session.experiment_bindings[experiment.experiment_id] = bindings
        remaining = max(0, session.max_experiments - len(session.experiments()))
        return _compact_experiment(experiment, remaining)

    def submit_for_holdout(
        experiment_id: str,
        factor_explanations: Sequence[FactorExplanation] = (),
        style_fit_note: str = "",
        recommended_action: Literal["observe", "reject", "defer"] = "observe",
        summary: str = "",
    ) -> dict[str, Any]:
        """Submit one explore experiment for single-shot Locked Holdout evaluation.

        Args:
            experiment_id: Persisted explore experiment ID from this request and split.
            factor_explanations: FactorExplanation records with invalidation conditions.
            style_fit_note: Assessment of compatibility with the investor's style.
            recommended_action: Advisory recommendation ('observe', 'reject', or 'defer').
            summary: Concise summary for the recorded EvolutionAdvisory.

        Enforces a single-shot terminal lock, validates experiment identity and split bounds,
        persists the holdout experiment and advisory atomically, and enrolls probation only
        when the holdout verdict passes. Returns experiment_id, holdout_verdict, advisory_id,
        probation_id (or None), and attempt_stats.
        """
        with session.evolution_store.transaction():
            if session.terminal():
                raise ValueError("holdout already submitted for this request")
            return _submit_for_holdout(
                experiment_id,
                factor_explanations,
                style_fit_note,
                recommended_action,
                summary,
            )

    def _submit_for_holdout(
        experiment_id: str,
        factor_explanations: Sequence[FactorExplanation],
        style_fit_note: str,
        recommended_action: Literal["observe", "reject", "defer"],
        summary: str,
    ) -> dict[str, Any]:
        session.ensure_open()
        explore = session.evolution_store.get_experiment(experiment_id)
        if explore is None or explore.request_id != session.request.request_id:
            raise ValueError("experiment is not an explore experiment for this request")
        if explore.stage != "explore":
            raise ValueError("experiment is not an explore experiment for this request")
        if explore.scope != session.scope:
            raise ValueError("explore experiment scope does not match session scope")
        if explore.evaluated_on > session.as_of:
            raise ValueError("explore experiment evaluated_on exceeds session as_of")
        if (
            explore.train_start != session.split.train_start
            or explore.train_end != session.split.train_end
            or explore.oos_start != session.split.val_start
            or explore.oos_end != session.split.val_end
        ):
            raise ValueError("explore experiment split boundaries do not match current session")
        hypothesis = session.evolution_store.get_hypothesis(explore.hypothesis_id)
        if hypothesis is None:
            raise ValueError("explore hypothesis is missing")
        if hypothesis.request_id != session.request.request_id or hypothesis.scope != session.scope:
            raise ValueError("explore hypothesis does not match session identity")
        if hypothesis.created_on > session.as_of:
            raise ValueError("explore hypothesis created_on exceeds session as_of")
        bindings = session.experiment_bindings.get(experiment_id)
        if bindings is None:
            expression_ids = {
                (draft.factor_id, draft.factor_version) for draft in explore.expression_specs
            }
            bindings = tuple(
                binding
                for binding in hypothesis.candidate_factors
                if (binding.factor_id, binding.factor_version) not in expression_ids
            ) + tuple(
                StrategyFactorBinding(
                    factor_id=draft.factor_id,
                    factor_version=draft.factor_version,
                    role=draft.role,
                    interpretation=draft.financial_hypothesis,
                )
                for draft in explore.expression_specs
            )
        expression_ids = {
            (draft.factor_id, draft.factor_version) for draft in explore.expression_specs
        }
        base_bindings = tuple(
            binding
            for binding in bindings
            if (binding.factor_id, binding.factor_version) not in expression_ids
        )
        registry, bindings = _registry_and_bindings(base_bindings, explore.expression_specs)
        holdout = EvolutionService(session.evolution_store, registry=registry).evaluate_hypothesis(
            hypothesis.hypothesis_id,
            evaluated_on=session.as_of,
            train_start=session.split.train_start,
            train_end=session.split.train_end,
            oos_start=session.split.holdout_start,
            oos_end=session.split.holdout_end,
            price_panel=session.price_panel.filter(
                pl.col("trade_date") <= session.split.holdout_end
            ),
            ctx=session.factor_context,
            dates=session.split.all_dates,
            universe=session.split.universe,
            horizons=session.horizons,
            gate=session.gate,
            candidate_factors=bindings,
            stage="holdout",
            iteration=explore.iteration,
            parent_experiment_id=explore.experiment_id,
            expression_specs=explore.expression_specs,
        )
        all_experiments = session.experiments()
        explores = [item for item in all_experiments if item.stage == "explore"]
        stats = AttemptStats(
            total_experiments=len(all_experiments),
            val_passed=sum(item.verdict == "pass" for item in explores),
            holdout_passed=int(holdout.verdict == "pass"),
        )
        explanations = tuple(
            item if isinstance(item, FactorExplanation) else FactorExplanation.model_validate(item)
            for item in factor_explanations
        )
        action = recommended_action if holdout.verdict == "pass" else "reject"
        advisory = EvolutionAdvisory(
            advisory_id=evolution_id(
                "adv",
                {"request_id": session.request.request_id, "experiment_id": holdout.experiment_id},
            ),
            request_id=session.request.request_id,
            hypothesis_id=hypothesis.hypothesis_id,
            experiment_id=holdout.experiment_id,
            scope=session.scope,
            created_on=session.as_of,
            factor_explanations=explanations,
            style_fit_note=style_fit_note or "No style-fit note supplied.",
            attempt_stats=stats,
            recommended_action=action,
            summary=summary or holdout.summary,
        )
        probation = None
        session.evolution_store.save_advisory(advisory)
        if holdout.verdict == "pass":
            probation = ProbationRecord(
                probation_id=evolution_id("prob", {"experiment_id": holdout.experiment_id}),
                experiment_id=holdout.experiment_id,
                hypothesis_id=hypothesis.hypothesis_id,
                advisory_id=advisory.advisory_id,
                request_id=session.request.request_id,
                scope=session.scope,
                started_on=session.as_of,
                target_trading_days=default_probation_days(session.scope.investor),
            )
            session.evolution_store.save_probation(probation)
            session.evolution_store.save_probation_event(
                ProbationStatusEvent(
                    event_id=evolution_id(
                        "pev", {"probation_id": probation.probation_id, "status": "observing"}
                    ),
                    probation_id=probation.probation_id,
                    event_date=session.as_of,
                    status="observing",
                    reason="holdout passed; probation started",
                )
            )
        return {
            "experiment_id": holdout.experiment_id,
            "holdout_verdict": holdout.verdict,
            "advisory_id": advisory.advisory_id,
            "probation_id": probation.probation_id if probation else None,
            "attempt_stats": stats.model_dump(mode="json"),
        }

    def record_no_viable_candidate(
        style_fit_note: str,
        summary: str,
        factor_explanations: Sequence[FactorExplanation] = (),
    ) -> dict[str, Any]:
        """Record a terminal rejection advisory when bounded exploration finds no viable candidate.

        Args:
            style_fit_note: Explanation of style-fit considerations.
            summary: Summary of why no candidate passed or fit.
            factor_explanations: Optional FactorExplanation notes from explored factors.

        Enforces single-shot terminal locking and returns advisory_id, recommended_action,
        and attempt_stats.
        """
        with session.evolution_store.transaction():
            return _record_no_viable_candidate(style_fit_note, summary, factor_explanations)

    def _record_no_viable_candidate(
        style_fit_note: str,
        summary: str,
        factor_explanations: Sequence[FactorExplanation],
    ) -> dict[str, Any]:
        session.ensure_open()
        experiments = session.experiments()
        hypothesis = session.evolution_store.list_hypotheses(
            request_id=session.request.request_id, as_of=session.as_of
        )
        stats = AttemptStats(
            total_experiments=len(experiments),
            val_passed=sum(
                item.verdict == "pass" for item in experiments if item.stage == "explore"
            ),
            holdout_passed=0,
        )
        explanations = tuple(
            item if isinstance(item, FactorExplanation) else FactorExplanation.model_validate(item)
            for item in factor_explanations
        )
        advisory = EvolutionAdvisory(
            advisory_id=evolution_id(
                "adv",
                {
                    "request_id": session.request.request_id,
                    "reject": True,
                    "created_on": session.as_of,
                },
            ),
            request_id=session.request.request_id,
            hypothesis_id=hypothesis[0].hypothesis_id if hypothesis else None,
            scope=session.scope,
            created_on=session.as_of,
            factor_explanations=explanations,
            style_fit_note=style_fit_note,
            attempt_stats=stats,
            recommended_action="reject",
            summary=summary,
        )
        session.evolution_store.save_advisory(advisory)
        return {
            "advisory_id": advisory.advisory_id,
            "recommended_action": advisory.recommended_action,
            "attempt_stats": stats.model_dump(mode="json"),
        }

    return (
        review_context,
        list_available_factors,
        run_explore_experiment,
        submit_for_holdout,
        record_no_viable_candidate,
    )
