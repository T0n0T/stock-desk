"""顶层 router 的领域契约；旧 RunReport 继续使用原有版本。"""

from __future__ import annotations

from datetime import date as Date
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import ConfigDict, Field, model_serializer, model_validator

from stock_desk.contracts import Decision, Frozen, RunReport
from stock_desk.investor.models import ActionAudit, ActionCheck, ResearchEvent

if TYPE_CHECKING:
    from stock_desk.evolution.models import (
        EvolutionAdvisory,
        EvolutionExperiment,
        ProbationObservation,
    )

Text = Annotated[str, Field(min_length=1)]
Number = Annotated[float, Field(allow_inf_nan=False)]


class RouterModel(Frozen):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)
    schema_version: Literal[1] = 1


class ReviewPolicy(RouterModel):
    """运维触发条件，不代表策略已被统计验证。收益为小数口径。

    ``window_size`` 表示净值快照之间的估值间隔数，因此 N 个间隔需要 N + 1 个快照。
    """

    window_size: int = Field(default=10, ge=1, le=365)
    max_window_days: int = Field(default=30, ge=1)
    return_threshold: Number = Field(default=0.0, ge=-1)
    cooldown_days: int = Field(default=14, ge=0)


class InvestorDefinition(RouterModel):
    investor: Text
    display_name: Text
    mode: Literal["persona", "strict_rules"] = "persona"
    strategy_version: Text
    account_id: Text
    review_policy: ReviewPolicy = Field(default_factory=ReviewPolicy)
    paused: bool = False


class DailyPlan(RouterModel):
    """由投资人提供的条件预案，与既有研究判断分开记录。"""

    investor: Text
    strategy_version: Text
    trade_date: Date
    run_id: Text
    ts_code: Text
    observation_conditions: tuple[Text, ...] = Field(min_length=1)
    invalidation_conditions: tuple[Text, ...] = Field(min_length=1)


class PerformanceSnapshot(RouterModel):
    """出入金调整后的单位净值由来源负责计算，首阶段只接收记录。"""

    investor: Text
    strategy_version: Text
    account_id: Text
    trade_date: Date
    unit_nav: Number = Field(ge=0)
    cash: Number = Field(ge=0)
    equity: Number = Field(ge=0)
    source: Literal["paper", "backtest"] = "paper"
    source_ref: Text


class PerformanceWindow(RouterModel):
    start_date: Date
    end_date: Date
    intervals: int = Field(ge=1)
    total_return: Number
    source_refs: tuple[Text, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def ordered_dates(self):
        if self.start_date >= self.end_date:
            raise ValueError("window start must precede end")
        if len(self.source_refs) != self.intervals + 1:
            raise ValueError("window needs one source per NAV observation")
        return self


class InvestorStatus(RouterModel):
    state: Literal["insufficient_data", "healthy", "needs_review", "paused"]
    as_of: Date
    reason: Text
    window: PerformanceWindow | None = None

    @model_validator(mode="after")
    def historical_window(self):
        if self.window and self.window.end_date > self.as_of:
            raise ValueError("status contains a future window")
        return self


class OptimizationProposal(RouterModel):
    request_id: Text
    investor: Text
    strategy_version: Text
    account_id: Text
    submitted_on: Date
    analysis: Text
    changes: tuple[Text, ...] = Field(min_length=1)
    validation_plan: Text


class OptimizationRequest(RouterModel):
    request_id: Text
    investor: Text
    strategy_version: Text
    account_id: Text
    created_on: Date
    source_run_id: Text
    window: PerformanceWindow
    questions: tuple[Text, ...] = Field(min_length=1)
    proposal: OptimizationProposal | None = None

    @model_validator(mode="after")
    def consistent_request(self):
        if self.window.end_date > self.created_on:
            raise ValueError("request contains a future window")
        if self.proposal and (
            (
                self.proposal.request_id,
                self.proposal.investor,
                self.proposal.account_id,
                self.proposal.strategy_version,
            )
            != (self.request_id, self.investor, self.account_id, self.strategy_version)
            or self.proposal.submitted_on < self.created_on
        ):
            raise ValueError("proposal does not match request identity/date")
        return self


class InvestorReport(RouterModel):
    definition: InvestorDefinition
    status: InvestorStatus
    decisions: tuple[Decision, ...] = ()
    plans: tuple[DailyPlan, ...] = ()
    latest_snapshot: PerformanceSnapshot | None = None
    requests: tuple[OptimizationRequest, ...] = ()

    tools_available: bool = False
    watchlist: tuple[Text, ...] = ()
    research_events: tuple[ResearchEvent, ...] = ()
    thesis_changes: tuple[ResearchEvent, ...] = ()
    actions: tuple[ActionAudit, ...] = ()
    research_audits: tuple[ActionCheck, ...] = ()
    checker_unavailable: str | None = None


class EvolutionAttemptDigest(RouterModel):
    total_experiments: int = Field(ge=0)
    val_passed: int = Field(ge=0)
    holdout_passed: int = Field(ge=0)


class FactorExplanationDigest(RouterModel):
    factor_id: Text
    factor_version: Text = "1"
    economic_rationale: Text
    suitable_regime: Text
    invalidation_conditions: tuple[Text, ...] = Field(min_length=1)


class HoldoutHorizonDigest(RouterModel):
    horizon_days: int = Field(ge=1)
    sample_dates: int = Field(ge=0)
    sample_rows: int = Field(ge=0)
    coverage_ratio: float = Field(ge=0.0, le=1.0)
    mean_rank_ic: Number | None = None
    rank_ic_std: Number | None = None
    icir: Number | None = None
    quantile_returns: dict[str, Number] = Field(default_factory=dict)
    top_minus_bottom: Number | None = None
    out_of_sample_ic: Number | None = None


class HoldoutMetricDigest(RouterModel):
    factor_id: Text
    factor_version: Text
    horizons: tuple[HoldoutHorizonDigest, ...] = ()


class CounterfactualDiffDigest(RouterModel):
    ts_code: Text
    baseline_action: Text
    candidate_effect: Literal["would_block", "would_highlight", "rank_shift", "aligned"]
    reason: Text
    factor_values: dict[str, Number | None] = Field(default_factory=dict)
    horizon_days: int = Field(default=5, ge=1)
    settled_on: Date | None = None
    realized_return_delta: Number | None = None


class CounterfactualDayDigest(RouterModel):
    observation_id: Text
    probation_id: Text
    trade_date: Date
    baseline_nav: Number | None = None
    evaluated_codes: tuple[Text, ...] = ()
    counterfactual_diffs: tuple[CounterfactualDiffDigest, ...] = ()
    settled_return_delta: Number | None = None
    notes: tuple[Text, ...] = ()

    @classmethod
    def from_observation(cls, observation: ProbationObservation) -> CounterfactualDayDigest:
        return cls(
            observation_id=observation.observation_id,
            probation_id=observation.probation_id,
            trade_date=observation.trade_date,
            baseline_nav=observation.baseline_nav,
            evaluated_codes=observation.evaluated_codes,
            counterfactual_diffs=tuple(
                CounterfactualDiffDigest(
                    ts_code=diff.ts_code,
                    baseline_action=diff.baseline_action,
                    candidate_effect=diff.candidate_effect,
                    reason=diff.reason,
                    factor_values=dict(diff.factor_values),
                    horizon_days=diff.horizon_days,
                    settled_on=diff.settled_on,
                    realized_return_delta=diff.realized_return_delta,
                )
                for diff in observation.counterfactual_diffs
            ),
            settled_return_delta=observation.settled_return_delta,
            notes=observation.notes,
        )


class EvolutionAdvisoryDigest(RouterModel):
    advisory_id: Text
    request_id: Text
    investor: Text
    account_id: Text
    strategy_version: Text
    created_on: Date
    experiment_id: Text | None = None
    attempt_stats: EvolutionAttemptDigest
    factor_explanations: tuple[FactorExplanationDigest, ...] = ()
    holdout_verdict: Literal["pass", "fail", "insufficient_data"] | None = None
    holdout_metrics: tuple[HoldoutMetricDigest, ...] = ()
    recommended_action: Literal["observe", "reject", "defer"]
    style_fit_note: Text
    summary: Text

    @classmethod
    def from_advisory(
        cls, advisory: EvolutionAdvisory, holdout: EvolutionExperiment | None = None
    ) -> EvolutionAdvisoryDigest:
        return cls(
            advisory_id=advisory.advisory_id,
            request_id=advisory.request_id,
            investor=advisory.scope.investor,
            account_id=advisory.scope.account_id,
            strategy_version=advisory.scope.strategy_version,
            created_on=advisory.created_on,
            experiment_id=holdout.experiment_id if holdout else None,
            attempt_stats=EvolutionAttemptDigest(
                total_experiments=advisory.attempt_stats.total_experiments,
                val_passed=advisory.attempt_stats.val_passed,
                holdout_passed=advisory.attempt_stats.holdout_passed,
            ),
            factor_explanations=tuple(
                FactorExplanationDigest(
                    factor_id=item.factor_id,
                    factor_version=item.factor_version,
                    economic_rationale=item.economic_rationale,
                    suitable_regime=item.suitable_regime,
                    invalidation_conditions=item.invalidation_conditions,
                )
                for item in advisory.factor_explanations
            ),
            holdout_verdict=holdout.verdict if holdout else None,
            holdout_metrics=(
                tuple(
                    HoldoutMetricDigest(
                        factor_id=report.factor_id,
                        factor_version=report.factor_version,
                        horizons=tuple(
                            HoldoutHorizonDigest(
                                horizon_days=item.horizon_days,
                                sample_dates=item.sample_dates,
                                sample_rows=item.sample_rows,
                                coverage_ratio=item.coverage_ratio,
                                mean_rank_ic=item.mean_rank_ic,
                                rank_ic_std=item.rank_ic_std,
                                icir=item.icir,
                                quantile_returns=dict(item.quantile_returns),
                                top_minus_bottom=item.top_minus_bottom,
                                out_of_sample_ic=item.out_of_sample_ic,
                            )
                            for item in report.horizons
                        ),
                    )
                    for report in holdout.factor_reports
                )
                if holdout
                else ()
            ),
            recommended_action=advisory.recommended_action,
            style_fit_note=advisory.style_fit_note,
            summary=advisory.summary,
        )


class ProbationReportItem(RouterModel):
    probation_id: Text
    experiment_id: Text
    request_id: Text
    investor: Text
    account_id: Text
    strategy_version: Text
    status: Literal["observing", "ready_for_decision", "flagged_degraded"]
    completed_trading_days: int = Field(ge=0)
    target_trading_days: int = Field(ge=1)
    would_block: int = Field(ge=0)
    would_highlight: int = Field(ge=0)
    settled_return_delta: Number | None = None
    baseline_nav_change: Number | None = None
    counterfactual_details: tuple[CounterfactualDayDigest, ...] = ()
    style_fit_note: Text | None = None
    decide_command: Text | None = None

    @property
    def progress(self) -> str:
        return f"{self.completed_trading_days}/{self.target_trading_days}"

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        result = handler(self)
        if self.status == "observing":
            for field in (
                "baseline_nav_change",
                "counterfactual_details",
                "style_fit_note",
                "decide_command",
            ):
                result.pop(field, None)
        return result


class EvolutionReportSummary(RouterModel):
    recent_advisories: tuple[EvolutionAdvisoryDigest, ...] = ()
    probations: tuple[ProbationReportItem, ...] = ()


class RouterReport(RouterModel):
    schema_version: Literal[2] = 2
    source_run: RunReport
    investors: tuple[InvestorReport, ...]
    preview: bool = False
    router_summary: str | None = None
    evolution_summary: EvolutionReportSummary | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        result = handler(self)
        if self.evolution_summary is None:
            result.pop("evolution_summary", None)
        return result
