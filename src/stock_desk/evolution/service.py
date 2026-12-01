"""Object-oriented evolution service orchestrating proposal -> hypothesis -> experiment -> approval."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import polars as pl

from stock_desk.evolution.models import (
    ApprovalAction,
    ApprovalDecision,
    BacktestComparison,
    EvolutionExperiment,
    EvolutionGate,
    EvolutionHypothesis,
    ExperimentKind,
    ExperimentStage,
    ExpressionFactorDraft,
    GateCheckItem,
    GateVerdict,
    ProbationStatusEvent,
    evolution_id,
)
from stock_desk.evolution.store import EvolutionStore
from stock_desk.factors.builtin import DEFAULT_REGISTRY
from stock_desk.factors.evaluator import FactorEvalReport, FactorEvaluator, HorizonMetrics
from stock_desk.factors.models import FactorContext, StrategyFactorBinding
from stock_desk.factors.registry import FactorRegistry
from stock_desk.investor.models import InvestorScope
from stock_desk.router.models import OptimizationRequest


class EvolutionService:
    """Host service driving post-reflection research experiments and review governance.

    Strict domain boundary:
    - Consumes an `OptimizationRequest` that already has a recorded `OptimizationProposal`.
    - Evaluates candidate factors offline via `FactorRegistry` + `FactorEvaluator` using
      strict walk-forward train/OOS splits (`train_end < oos_start <= oos_end <= evaluated_on`).
    - Records append-only `EvolutionHypothesis`, `EvolutionExperiment`, and `ApprovalDecision`.
    - Never mutates active policy rules or investor manifests directly.
    """

    def __init__(
        self,
        store: EvolutionStore,
        registry: FactorRegistry = DEFAULT_REGISTRY,
        evaluator: FactorEvaluator | None = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.evaluator = evaluator or FactorEvaluator()

    def propose_from_review(
        self,
        request: OptimizationRequest,
        *,
        created_on: dt.date,
        kind: ExperimentKind,
        summary: str,
        rationale: str | None = None,
        candidate_factors: Sequence[StrategyFactorBinding] = (),
        proposed_rule_notes: Sequence[str] = (),
        target_strategy_version: str | None = None,
    ) -> EvolutionHypothesis:
        """Create and persist a structured EvolutionHypothesis from a responded review request."""
        if request.proposal is None:
            raise ValueError(
                f"optimization request {request.request_id} has no recorded proposal yet"
            )
        for binding in candidate_factors:
            if not self.registry.has(binding.factor_id, binding.factor_version):
                raise ValueError(
                    f"unknown candidate factor: {binding.factor_id}@{binding.factor_version}"
                )
        scope = InvestorScope(
            investor=request.investor,
            account_id=request.account_id,
            strategy_version=request.strategy_version,
        )
        resolved_rationale = rationale or request.proposal.analysis
        hid = evolution_id(
            "hyp",
            {
                "request_id": request.request_id,
                "scope": scope.model_dump(mode="json"),
                "created_on": created_on.isoformat(),
                "kind": kind,
                "summary": summary,
                "factors": [b.model_dump(mode="json") for b in candidate_factors],
                "target_strategy_version": target_strategy_version,
            },
        )
        hypothesis = EvolutionHypothesis(
            hypothesis_id=hid,
            request_id=request.request_id,
            scope=scope,
            created_on=created_on,
            kind=kind,
            summary=summary,
            rationale=resolved_rationale,
            source_window=request.window,
            candidate_factors=tuple(candidate_factors),
            proposed_rule_notes=tuple(proposed_rule_notes or request.proposal.changes),
            target_strategy_version=target_strategy_version,
        )
        return self.store.save_hypothesis(hypothesis)

    def evaluate_hypothesis(
        self,
        hypothesis_id: str,
        *,
        evaluated_on: dt.date,
        train_start: dt.date,
        train_end: dt.date,
        oos_start: dt.date,
        oos_end: dt.date,
        price_panel: pl.DataFrame,
        factor_panel: pl.DataFrame | None = None,
        ctx: FactorContext | None = None,
        dates: Sequence[dt.date] = (),
        universe: Sequence[str] = (),
        horizons: Sequence[int] = (1, 5, 20),
        gate: EvolutionGate | None = None,
        backtest_comparison: BacktestComparison | None = None,
        candidate_factors: Sequence[StrategyFactorBinding] | None = None,
        stage: ExperimentStage = "holdout",
        iteration: int = 1,
        parent_experiment_id: str | None = None,
        expression_specs: Sequence[ExpressionFactorDraft] = (),
    ) -> EvolutionExperiment:
        """Run deterministic walk-forward evaluation for a hypothesis and persist the report.

        ``candidate_factors`` optionally overrides the hypothesis bindings for this
        evaluation only (used by ``stock-desk evolution evaluate --expression`` to assess
        an ad-hoc ``ExpressionFactor`` without mutating the stored hypothesis).
        ``expression_specs`` records the drafts used in the evaluation.
        """
        hypothesis = self.store.get_hypothesis(hypothesis_id)
        if hypothesis is None:
            raise KeyError(f"unknown hypothesis: {hypothesis_id}")
        bindings = (
            tuple(candidate_factors)
            if candidate_factors is not None
            else hypothesis.candidate_factors
        )
        if not bindings:
            raise ValueError("hypothesis has no candidate factors to evaluate")

        resolved_gate = gate or EvolutionGate()
        if resolved_gate.primary_horizon_days not in horizons:
            horizons = tuple(sorted({*horizons, resolved_gate.primary_horizon_days}))

        panel = factor_panel
        if panel is None:
            if ctx is None or not dates or not universe:
                raise ValueError("either factor_panel or (ctx, dates, universe) must be provided")
            keys = [(b.factor_id, b.factor_version) for b in bindings]
            panel = self.registry.compute_panel(keys, ctx, dates, universe)

        # Restrict panel strictly to [train_start, oos_end] to prevent leakage beyond oos_end
        scoped_panel = (
            panel.with_columns(pl.col("trade_date").cast(pl.Date)).filter(
                (pl.col("trade_date") >= train_start) & (pl.col("trade_date") <= oos_end)
            )
            if not panel.is_empty()
            else panel
        )

        # Evaluate each candidate factor on train and OOS separately, then merge into FactorEvalReport
        reports: list[FactorEvalReport] = []
        for binding in bindings:
            full_report = self.evaluator.evaluate_panel(
                scoped_panel,
                price_panel,
                factor_id=binding.factor_id,
                factor_version=binding.factor_version,
                horizons=horizons,
            )
            # Compute explicit walk-forward train & OOS ICs on the requested date boundaries
            train_panel = (
                scoped_panel.filter(
                    (pl.col("trade_date") >= train_start) & (pl.col("trade_date") <= train_end)
                )
                if not scoped_panel.is_empty()
                else scoped_panel
            )
            oos_panel = (
                scoped_panel.filter(
                    (pl.col("trade_date") >= oos_start) & (pl.col("trade_date") <= oos_end)
                )
                if not scoped_panel.is_empty()
                else scoped_panel
            )
            train_rep = self.evaluator.evaluate_panel(
                train_panel,
                price_panel,
                factor_id=binding.factor_id,
                factor_version=binding.factor_version,
                horizons=horizons,
            )
            oos_rep = self.evaluator.evaluate_panel(
                oos_panel,
                price_panel,
                factor_id=binding.factor_id,
                factor_version=binding.factor_version,
                horizons=horizons,
            )
            train_by_h = {h.horizon_days: h for h in train_rep.horizons}
            oos_by_h = {h.horizon_days: h for h in oos_rep.horizons}
            merged_horizons = tuple(
                HorizonMetrics(
                    horizon_days=h.horizon_days,
                    sample_dates=oos_by_h[h.horizon_days].sample_dates
                    if h.horizon_days in oos_by_h
                    else 0,
                    sample_rows=oos_by_h[h.horizon_days].sample_rows
                    if h.horizon_days in oos_by_h
                    else 0,
                    coverage_ratio=oos_by_h[h.horizon_days].coverage_ratio
                    if h.horizon_days in oos_by_h
                    else 0.0,
                    mean_rank_ic=oos_by_h[h.horizon_days].mean_rank_ic
                    if h.horizon_days in oos_by_h
                    else None,
                    rank_ic_std=oos_by_h[h.horizon_days].rank_ic_std
                    if h.horizon_days in oos_by_h
                    else None,
                    icir=oos_by_h[h.horizon_days].icir if h.horizon_days in oos_by_h else None,
                    quantile_returns=oos_by_h[h.horizon_days].quantile_returns
                    if h.horizon_days in oos_by_h
                    else {},
                    top_minus_bottom=oos_by_h[h.horizon_days].top_minus_bottom
                    if h.horizon_days in oos_by_h
                    else None,
                    in_sample_ic=train_by_h[h.horizon_days].mean_rank_ic
                    if h.horizon_days in train_by_h
                    else None,
                    out_of_sample_ic=oos_by_h[h.horizon_days].mean_rank_ic
                    if h.horizon_days in oos_by_h
                    else None,
                )
                for h in full_report.horizons
            )
            reports.append(full_report.model_copy(update={"horizons": merged_horizons}))

        checks, verdict = self._evaluate_gate(
            reports, resolved_gate, backtest_comparison=backtest_comparison
        )
        summary = self._build_summary(hypothesis, verdict, checks, backtest_comparison)

        drafts = tuple(expression_specs)
        eid = evolution_id(
            "exp",
            {
                "hypothesis_id": hypothesis.hypothesis_id,
                "evaluated_on": evaluated_on.isoformat(),
                "train": [train_start.isoformat(), train_end.isoformat()],
                "oos": [oos_start.isoformat(), oos_end.isoformat()],
                "gate": resolved_gate.model_dump(mode="json"),
                "factors": [[binding.factor_id, binding.factor_version] for binding in bindings],
                "backtest_comparison": (
                    backtest_comparison.model_dump(mode="json")
                    if backtest_comparison is not None
                    else None
                ),
                "verdict": verdict,
                "stage": stage,
                "iteration": iteration,
                "parent_experiment_id": parent_experiment_id,
                "expression_specs": [draft.model_dump(mode="json") for draft in drafts],
            },
        )
        experiment = EvolutionExperiment(
            experiment_id=eid,
            hypothesis_id=hypothesis.hypothesis_id,
            request_id=hypothesis.request_id,
            scope=hypothesis.scope,
            evaluated_on=evaluated_on,
            train_start=train_start,
            train_end=train_end,
            oos_start=oos_start,
            oos_end=oos_end,
            stage=stage,
            iteration=iteration,
            parent_experiment_id=parent_experiment_id,
            expression_specs=drafts,
            gate=resolved_gate,
            factor_reports=tuple(reports),
            backtest_comparison=backtest_comparison,
            gate_checks=tuple(checks),
            verdict=verdict,
            summary=summary,
        )
        return self.store.save_experiment(experiment)

    def decide_promotion(
        self,
        experiment_id: str,
        *,
        decided_on: dt.date,
        reviewer: str,
        action: ApprovalAction,
        rationale: str,
        new_strategy_version: str | None = None,
    ) -> ApprovalDecision:
        """Record an explicit governance decision on an evaluated experiment.

        Only `pass` experiments can be approved for a new strategy version;
        `fail` or `insufficient_data` experiments may only be rejected or deferred.
        Any active probation closes in the same transaction as the decision.
        """
        experiment = self.store.get_experiment(experiment_id)
        if experiment is None:
            raise KeyError(f"unknown experiment: {experiment_id}")
        if decided_on < experiment.evaluated_on:
            raise ValueError("approval decision cannot precede experiment evaluation date")
        if action == "approve" and experiment.verdict != "pass":
            raise ValueError(
                f"cannot approve experiment {experiment_id} with verdict={experiment.verdict!r}"
            )
        did = evolution_id(
            "app",
            {
                "experiment_id": experiment_id,
                "decided_on": decided_on.isoformat(),
                "reviewer": reviewer,
                "action": action,
                "new_strategy_version": new_strategy_version,
            },
        )
        decision = ApprovalDecision(
            decision_id=did,
            experiment_id=experiment.experiment_id,
            hypothesis_id=experiment.hypothesis_id,
            request_id=experiment.request_id,
            scope=experiment.scope,
            decided_on=decided_on,
            reviewer=reviewer,
            action=action,
            rationale=rationale,
            new_strategy_version=new_strategy_version,
        )
        with self.store.transaction():
            probation = self.store.get_probation_by_experiment(experiment_id)
            should_close = False
            if probation is not None:
                events = self.store.list_probation_events(probation.probation_id)
                latest_status = events[-1].status if events else None
                if latest_status != "closed":
                    if decided_on < probation.started_on:
                        raise ValueError("approval decision cannot precede probation start date")
                    if events and decided_on < events[-1].event_date:
                        raise ValueError(
                            "approval decision cannot precede latest probation status event date"
                        )
                    should_close = True
            decision = self.store.save_approval(decision)
            if should_close and probation is not None:
                self.store.save_probation_event(
                    ProbationStatusEvent(
                        event_id=evolution_id(
                            "pev",
                            {
                                "probation_id": probation.probation_id,
                                "decision_id": decision.decision_id,
                                "status": "closed",
                            },
                        ),
                        probation_id=probation.probation_id,
                        event_date=decided_on,
                        status="closed",
                        reason=f"closed by {action}: {rationale}",
                        decision_id=decision.decision_id,
                    )
                )
        return decision

    @staticmethod
    def _evaluate_gate(
        reports: Sequence[FactorEvalReport],
        gate: EvolutionGate,
        *,
        backtest_comparison: BacktestComparison | None,
    ) -> tuple[list[GateCheckItem], GateVerdict]:
        checks: list[GateCheckItem] = []
        if not reports and backtest_comparison is None:
            checks.append(
                GateCheckItem(
                    criterion="evidence.present",
                    passed=None,
                    reason="no candidate factor reports or backtest comparison supplied",
                )
            )
            return checks, "insufficient_data"

        any_insufficient = False
        any_failed = False

        for rep in reports:
            primary = next(
                (h for h in rep.horizons if h.horizon_days == gate.primary_horizon_days), None
            )
            tag = f"{rep.factor_id}@{rep.factor_version}[{gate.primary_horizon_days}d]"
            if primary is None or primary.sample_dates < gate.min_sample_dates:
                any_insufficient = True
                checks.append(
                    GateCheckItem(
                        criterion=f"{tag}.oos_samples",
                        passed=None,
                        observed=primary.sample_dates if primary else 0,
                        threshold=gate.min_sample_dates,
                        reason="insufficient OOS cross-sectional sample dates",
                    )
                )
                continue

            cov_ok = primary.coverage_ratio >= gate.min_coverage_ratio
            if not cov_ok:
                any_failed = True
            checks.append(
                GateCheckItem(
                    criterion=f"{tag}.coverage",
                    passed=cov_ok,
                    observed=primary.coverage_ratio,
                    threshold=gate.min_coverage_ratio,
                    reason="OOS valid factor coverage ratio",
                )
            )

            oos_ic = primary.out_of_sample_ic
            if oos_ic is None:
                any_insufficient = True
                checks.append(
                    GateCheckItem(
                        criterion=f"{tag}.oos_ic",
                        passed=None,
                        observed=None,
                        threshold=gate.min_abs_oos_ic,
                        reason="OOS RankIC unavailable",
                    )
                )
            else:
                ic_ok = abs(oos_ic) >= gate.min_abs_oos_ic
                if not ic_ok:
                    any_failed = True
                checks.append(
                    GateCheckItem(
                        criterion=f"{tag}.oos_ic",
                        passed=ic_ok,
                        observed=oos_ic,
                        threshold=gate.min_abs_oos_ic,
                        reason="OOS |RankIC| meets minimum signal strength",
                    )
                )

            if gate.min_abs_oos_icir is not None:
                oos_icir = primary.icir
                if oos_icir is None:
                    any_insufficient = True
                    checks.append(
                        GateCheckItem(
                            criterion=f"{tag}.oos_icir",
                            passed=None,
                            observed=None,
                            threshold=gate.min_abs_oos_icir,
                            reason="OOS ICIR unavailable",
                        )
                    )
                else:
                    icir_ok = abs(oos_icir) >= gate.min_abs_oos_icir
                    if not icir_ok:
                        any_failed = True
                    checks.append(
                        GateCheckItem(
                            criterion=f"{tag}.oos_icir",
                            passed=icir_ok,
                            observed=oos_icir,
                            threshold=gate.min_abs_oos_icir,
                            reason="OOS |ICIR| meets minimum signal stability",
                        )
                    )

            if gate.require_same_sign_is_oos:
                is_ic = primary.in_sample_ic
                if is_ic is None or oos_ic is None:
                    any_insufficient = True
                    checks.append(
                        GateCheckItem(
                            criterion=f"{tag}.is_oos_sign",
                            passed=None,
                            observed=f"IS={is_ic}, OOS={oos_ic}",
                            threshold="same_sign",
                            reason="missing IS or OOS RankIC for sign consistency check",
                        )
                    )
                else:
                    same_sign = (is_ic * oos_ic) > 0
                    if not same_sign:
                        any_failed = True
                    checks.append(
                        GateCheckItem(
                            criterion=f"{tag}.is_oos_sign",
                            passed=same_sign,
                            observed=f"IS={is_ic}, OOS={oos_ic}",
                            threshold="same_sign",
                            reason="in-sample and out-of-sample RankIC share direction",
                        )
                    )

        if backtest_comparison is not None:
            delta_ok = backtest_comparison.return_delta > 0
            if not delta_ok:
                any_failed = True
            checks.append(
                GateCheckItem(
                    criterion="backtest.return_delta",
                    passed=delta_ok,
                    observed=backtest_comparison.return_delta,
                    threshold="> 0",
                    reason="candidate backtest return improves over baseline",
                )
            )

        if any_failed:
            return checks, "fail"
        if any_insufficient:
            return checks, "insufficient_data"
        return checks, "pass"

    @staticmethod
    def _build_summary(
        hypothesis: EvolutionHypothesis,
        verdict: GateVerdict,
        checks: Sequence[GateCheckItem],
        backtest_comparison: BacktestComparison | None,
    ) -> str:
        passed = sum(1 for c in checks if c.passed is True)
        failed = sum(1 for c in checks if c.passed is False)
        unknown = sum(1 for c in checks if c.passed is None)
        base = (
            f"[{verdict}] {hypothesis.scope.investor}@{hypothesis.scope.strategy_version} "
            f"({hypothesis.kind}): {passed} passed, {failed} failed, {unknown} insufficient"
        )
        if backtest_comparison is not None:
            base += f"; backtest delta={backtest_comparison.return_delta:+.4f}"
        return base
