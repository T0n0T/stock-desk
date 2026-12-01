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
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, model_validator

from stock_desk.contracts import Frozen
from stock_desk.factors.evaluator import FactorEvalReport
from stock_desk.factors.models import StrategyFactorBinding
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
