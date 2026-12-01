"""Domain contracts for post-reflection strategy & factor evolution.

All evolution records are append-only, immutable Pydantic models tied to a
source `OptimizationProposal` (`request_id`) and an `InvestorScope`.
Recording or evaluating an evolution experiment NEVER activates a new
strategy version or mutates active policy rules; promotion requires an
explicit separate review decision (`ApprovalDecision`).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, field_serializer, field_validator, model_validator

from stock_desk.contracts import Frozen
from stock_desk.factors.evaluator import FactorEvalReport
from stock_desk.factors.models import FactorSpec, StrategyFactorBinding
from stock_desk.investor.models import InvestorScope
from stock_desk.router.models import PerformanceWindow

Text = Annotated[str, Field(min_length=1)]
Number = Annotated[float, Field(allow_inf_nan=False)]

ExperimentKind = Literal[
    "factor_screen",
    "factor_binding_change",
    "threshold_tuning",
    "rule_candidate",
]
GateVerdict = Literal["pass", "fail", "insufficient_data"]
ApprovalAction = Literal["approve", "reject", "defer"]
ExperimentStage = Literal["explore", "holdout"]
AdvisoryAction = Literal["observe", "reject", "defer"]
ProbationStatus = Literal["observing", "flagged_degraded", "ready_for_decision", "closed"]
CounterfactualEffect = Literal["would_block", "would_highlight", "rank_shift", "aligned"]
FactorBindingRole = Literal["hard_gate", "weighted_score", "context_filter", "reference"]

DEFAULT_PROBATION_DAYS: Mapping[str, int] = MappingProxyType(
    {"buffett": 20, "yangjia": 10, "zuoshou": 10}
)


def default_probation_days(investor: str) -> int:
    return DEFAULT_PROBATION_DAYS.get(investor, 10)


def evolution_id(prefix: str, payload: dict) -> str:
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


class EvolutionModel(Frozen):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)
    schema_version: Literal[1] = 1


class EvolutionGate(EvolutionModel):
    """Deterministic acceptance gate evaluated against out-of-sample metrics."""

    min_sample_dates: int = Field(default=5, ge=1)
    min_coverage_ratio: float = Field(default=0.7, ge=0.0, le=1.0)
    min_abs_oos_ic: float = Field(default=0.02, ge=0.0)
    # Optional: when set, OOS |ICIR| must also meet this threshold. Default
    # ``None`` keeps historical gate semantics unchanged.
    min_abs_oos_icir: float | None = Field(default=None, ge=0.0)
    require_same_sign_is_oos: bool = True
    primary_horizon_days: int = Field(default=5, ge=1)


class EvolutionHypothesis(EvolutionModel):
    """Structured research hypothesis derived from an OptimizationProposal."""

    hypothesis_id: Text
    request_id: Text
    scope: InvestorScope
    created_on: dt.date
    kind: ExperimentKind
    summary: Text
    rationale: Text
    source_window: PerformanceWindow
    candidate_factors: tuple[StrategyFactorBinding, ...] = ()
    proposed_rule_notes: tuple[Text, ...] = ()
    target_strategy_version: Text | None = None

    @model_validator(mode="after")
    def _validate_window_and_version(self) -> EvolutionHypothesis:
        if self.source_window.end_date > self.created_on:
            raise ValueError("source_window cannot end after hypothesis created_on")
        if self.target_strategy_version == self.scope.strategy_version:
            raise ValueError("target_strategy_version must differ from current strategy_version")
        return self


class BacktestComparison(EvolutionModel):
    """Optional akquant backtest summary comparing baseline vs candidate."""

    baseline_total_return: Number
    candidate_total_return: Number
    baseline_max_drawdown: Number | None = None
    candidate_max_drawdown: Number | None = None
    baseline_sharpe: Number | None = None
    candidate_sharpe: Number | None = None
    trade_count: int = Field(default=0, ge=0)
    notes: tuple[Text, ...] = ()

    @property
    def return_delta(self) -> float:
        return round(self.candidate_total_return - self.baseline_total_return, 6)


class GateCheckItem(EvolutionModel):
    """One deterministic gate criterion result."""

    criterion: Text
    passed: bool | None  # None indicates insufficient data
    observed: float | str | None = None
    threshold: float | str | None = None
    reason: Text


class ExpressionFactorDraft(EvolutionModel):
    """Persistable constructor arguments for a controlled expression factor."""

    factor_id: Text
    factor_version: Text = "1"
    expression: Text
    financial_hypothesis: str = Field(min_length=4)
    role: FactorBindingRole = "context_filter"


def expression_factor_spec(draft: ExpressionFactorDraft) -> FactorSpec:
    """Build the canonical candidate FactorSpec for an ExpressionFactorDraft."""
    return FactorSpec(
        factor_id=draft.factor_id,
        version=draft.factor_version,
        name=f"受控表达式因子 {draft.factor_id}",
        category="price_volume",
        status="candidate",
        as_of_rule="trade_date <= as_of (受控 akquant 表达式)",
        description=f"进化研究临时表达式：{draft.expression}",
    )


class EvolutionExperiment(EvolutionModel):
    """Reproducible offline evaluation record for one EvolutionHypothesis."""

    experiment_id: Text
    hypothesis_id: Text
    request_id: Text
    scope: InvestorScope
    evaluated_on: dt.date
    train_start: dt.date
    train_end: dt.date
    oos_start: dt.date
    oos_end: dt.date
    stage: ExperimentStage = "holdout"
    iteration: int = Field(default=1, ge=1, le=3)
    parent_experiment_id: Text | None = None
    expression_specs: tuple[ExpressionFactorDraft, ...] = ()
    gate: EvolutionGate = Field(default_factory=EvolutionGate)
    factor_reports: tuple[FactorEvalReport, ...] = ()
    backtest_comparison: BacktestComparison | None = None
    gate_checks: tuple[GateCheckItem, ...] = ()
    verdict: GateVerdict
    summary: Text

    @model_validator(mode="after")
    def _validate_splits(self) -> EvolutionExperiment:
        if self.train_start > self.train_end:
            raise ValueError("train_start must be <= train_end")
        if self.oos_start > self.oos_end:
            raise ValueError("oos_start must be <= oos_end")
        if self.train_end >= self.oos_start:
            raise ValueError("train_end must strictly precede oos_start (walk-forward)")
        if self.oos_end > self.evaluated_on:
            raise ValueError("oos_end cannot exceed evaluated_on")
        return self


class ApprovalDecision(EvolutionModel):
    """Explicit human/independent-review governance decision on an experiment.

    Recording an `approve` decision produces a traceable promotion authorization
    pointing to `new_strategy_version`; it never mutates historical records or
    silently rewrites active code/manifests.
    """

    decision_id: Text
    experiment_id: Text
    hypothesis_id: Text
    request_id: Text
    scope: InvestorScope
    decided_on: dt.date
    reviewer: Text
    action: ApprovalAction
    rationale: Text
    new_strategy_version: Text | None = None

    @model_validator(mode="after")
    def _validate_approval(self) -> ApprovalDecision:
        if self.action == "approve":
            if not self.new_strategy_version:
                raise ValueError("approved decision requires explicit new_strategy_version")
            if self.new_strategy_version == self.scope.strategy_version:
                raise ValueError("new_strategy_version must bump current strategy_version")
        elif self.new_strategy_version is not None:
            raise ValueError("only approved decisions may assign new_strategy_version")
        return self


class FactorExplanation(EvolutionModel):
    """Economic interpretation and operating limits for one candidate factor."""

    factor_id: Text
    factor_version: Text = "1"
    economic_rationale: Text
    suitable_regime: Text
    invalidation_conditions: tuple[Text, ...] = Field(min_length=1)


class AttemptStats(EvolutionModel):
    """Counts of bounded exploration and final holdout attempts."""

    total_experiments: int = Field(ge=0)
    val_passed: int = Field(ge=0)
    holdout_passed: int = Field(ge=0)


class EvolutionAdvisory(EvolutionModel):
    """Researcher's advisory for an evolution request and its investor style."""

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
    """Immutable registration of a passing candidate's forward probation."""

    probation_id: Text
    experiment_id: Text
    hypothesis_id: Text
    advisory_id: Text
    request_id: Text
    scope: InvestorScope
    started_on: dt.date
    target_trading_days: int = Field(ge=1, le=250)


class ProbationStatusEvent(EvolutionModel):
    """Append-only transition in a candidate probation's lifecycle."""

    event_id: Text
    probation_id: Text
    event_date: dt.date
    status: ProbationStatus
    reason: Text
    decision_id: Text | None = None

    @model_validator(mode="after")
    def _validate_decision_reference(self) -> ProbationStatusEvent:
        if self.decision_id is not None and self.status != "closed":
            raise ValueError("decision_id may only be set when status is closed")
        return self


class CounterfactualDiff(EvolutionModel):
    """One candidate-vs-baseline action comparison for a security."""

    ts_code: Text
    baseline_action: Text
    candidate_effect: CounterfactualEffect
    factor_values: Mapping[Text, Number | None] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    reason: Text
    horizon_days: int = Field(default=5, ge=1)
    settled_on: dt.date | None = None
    realized_return_delta: Number | None = None

    @field_validator("factor_values", mode="after")
    @classmethod
    def _freeze_factor_values(cls, value: Mapping[str, float | None]) -> Mapping[str, float | None]:
        return MappingProxyType(dict(value))

    @field_serializer("factor_values")
    def _serialize_factor_values(
        self, value: Mapping[str, float | None]
    ) -> dict[str, float | None]:
        return dict(value)

    @model_validator(mode="after")
    def _validate_settlement_fields(self) -> CounterfactualDiff:
        if (self.settled_on is None) != (self.realized_return_delta is None):
            raise ValueError("settled_on and realized_return_delta must be set together")
        return self


class ProbationObservation(EvolutionModel):
    """Deterministic daily market and counterfactual snapshot during probation."""

    observation_id: Text
    probation_id: Text
    trade_date: dt.date
    evaluated_codes: tuple[Text, ...] = ()
    counterfactual_diffs: tuple[CounterfactualDiff, ...] = ()
    baseline_nav: Number | None = None
    settled_return_delta: Number | None = None
    degradation_flag: bool = False
    notes: tuple[Text, ...] = ()


class ProbationSettlement(EvolutionModel):
    """Delayed outcome for a probation observation after its forward horizon."""

    probation_id: Text
    source_trade_date: dt.date
    ts_code: Text
    horizon_days: int = Field(default=5, ge=1)
    settled_on: dt.date
    realized_return_delta: Number
    note: Text

    @model_validator(mode="after")
    def _validate_settlement_date(self) -> ProbationSettlement:
        if (self.settled_on - self.source_trade_date).days < self.horizon_days:
            raise ValueError(
                f"settled_on must be at least {self.horizon_days} calendar days "
                "after source_trade_date"
            )
        return self
