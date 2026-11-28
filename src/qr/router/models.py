"""顶层 router 的领域契约；旧 RunReport 继续使用原有版本。"""

from __future__ import annotations

from datetime import date as Date
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, model_validator

from qr.contracts import Decision, Frozen, RunReport
from qr.investor.models import ActionAudit, ActionCheck, ResearchEvent

Text = Annotated[str, Field(min_length=1)]
Number = Annotated[float, Field(allow_inf_nan=False)]


class RouterModel(Frozen):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)
    schema_version: Literal[1] = 1


class ReviewPolicy(RouterModel):
    """运维触发条件，不代表策略已被统计验证。收益为小数口径。"""

    window_size: int = Field(default=20, ge=1, le=365)
    max_window_days: int = Field(default=45, ge=1)
    return_threshold: Number = Field(default=0.0, ge=-1)
    cooldown_days: int = Field(default=20, ge=0)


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


class InvestorReportV1(RouterModel):
    definition: InvestorDefinition
    status: InvestorStatus
    decisions: tuple[Decision, ...] = ()
    plans: tuple[DailyPlan, ...] = ()
    latest_snapshot: PerformanceSnapshot | None = None
    requests: tuple[OptimizationRequest, ...] = ()


class RouterReportV1(RouterModel):
    source_run: RunReport
    investors: tuple[InvestorReportV1, ...]
    preview: bool = False


class InvestorReport(InvestorReportV1):
    tools_available: bool = False
    watchlist: tuple[Text, ...] = ()
    research_events: tuple[ResearchEvent, ...] = ()
    thesis_changes: tuple[ResearchEvent, ...] = ()
    actions: tuple[ActionAudit, ...] = ()
    research_audits: tuple[ActionCheck, ...] = ()
    checker_unavailable: str | None = None


class RouterReport(RouterModel):
    schema_version: Literal[2] = 2
    source_run: RunReport
    investors: tuple[InvestorReport, ...]
    preview: bool = False


def parse_router_report(payload: str | bytes | dict) -> RouterReport | RouterReportV1:
    """Read each historical schema explicitly; never relabel old reports."""
    import json

    data = json.loads(payload) if isinstance(payload, (str, bytes)) else payload
    version = data.get("schema_version")
    if version == 1:
        return RouterReportV1.model_validate(data)
    if version == 2:
        return RouterReport.model_validate(data)
    raise ValueError(f"unsupported RouterReport schema version: {version}")
