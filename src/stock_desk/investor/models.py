"""Pydantic contracts for the investor self-check domain.

These models deliberately do not import router models.  A policy check is a
pure calculation over a host-provided, dated evidence package.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

from stock_desk.ledger.models import PositionView

_CODE = re.compile(r"^[0-9]{6}\.(SH|SZ|BJ)$")
Identifier = Annotated[str, Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")]
Text = Annotated[str, Field(min_length=1)]
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class FrozenDict(dict):
    """Serializable immutable container for structured raw evidence."""

    def _immutable(self, *args, **kwargs):
        raise TypeError("evidence is immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = _immutable
    __ior__ = _immutable


def _freeze(value):
    if isinstance(value, BaseModel):
        return _freeze(value.model_dump(mode="python"))
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("evidence object keys must be strings")
        return FrozenDict({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("evidence numbers must be finite")
    if value is None or type(value) in (str, int, float, bool, dt.date):
        return value
    raise ValueError("evidence must be serializable raw values")


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class InvestorScope(Frozen):
    investor: Identifier
    account_id: Identifier
    strategy_version: Identifier


class YearValue(Frozen):
    year: int = Field(strict=True, ge=1900, le=9999)
    value: Number
    available_on: dt.date | None = None


class MoatDimension(Frozen):
    name: Literal["brand", "switching_costs", "network_effects", "scale", "technology"]
    score: Number = Field(ge=0, le=8)
    rationale: Text
    source_refs: tuple[Text, ...] = Field(min_length=1)
    counterevidence: tuple[Text, ...] = Field(min_length=1)


class MoatAssessment(Frozen):
    dimensions: tuple[MoatDimension, ...] = Field(min_length=5, max_length=5)

    @model_validator(mode="after")
    def distinct_dimensions(self) -> MoatAssessment:
        if len({dimension.name for dimension in self.dimensions}) != 5:
            raise ValueError("moat requires five distinct dimensions")
        return self


class ResearchEvent(Frozen):
    event_id: Identifier
    scope: InvestorScope
    ts_code: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    body: str = Field(min_length=1)
    source_refs: tuple[Text, ...] = ()
    business_date: dt.date
    available_on: dt.date
    recorded_at: dt.datetime
    supersedes_id: Identifier | None = None

    @field_validator("ts_code")
    @classmethod
    def valid_code(cls, value: str) -> str:
        if not _CODE.fullmatch(value):
            raise ValueError("invalid security code")
        return value

    @model_validator(mode="after")
    def available_not_before_business_date(self) -> ResearchEvent:
        if self.available_on < self.business_date:
            raise ValueError("available_on cannot precede business_date")
        return self


PlanStatusKind = Literal[
    "active",
    "confirmed",
    "deferred",
    "triggered",
    "invalidated",
    "expired",
    "superseded",
]


class PlanStatusUpdate(Frozen):
    plan_event_id: Identifier
    status: PlanStatusKind
    reason: Text
    next_review_date: dt.date | None = None


class ActivePlanView(Frozen):
    plan_event_id: Identifier
    ts_code: str = Field(min_length=1)
    created_on: dt.date
    status: PlanStatusKind = "active"
    status_updated_on: dt.date
    status_reason: str | None = None
    observation_conditions: tuple[Text, ...] = ()
    invalidation_conditions: tuple[Text, ...] = ()
    next_review_date: dt.date | None = None
    source_refs: tuple[Text, ...] = ()


class RecentDecisionView(Frozen):
    event_id: Identifier
    ts_code: str = Field(min_length=1)
    trade_date: dt.date
    stance: str = Field(min_length=1)
    conviction: int = Field(ge=0, le=100)
    thesis: str = Field(min_length=1)


class ThesisReview(Frozen):
    hypothesis_ref: str = Field(min_length=1)
    status: Literal["成立", "弱化", "受损", "破裂", "supported", "weakened", "damaged", "broken"]
    evidence_refs: tuple[str, ...] = ()
    invalidation_conditions: tuple[str, ...] = ()
    next_review_date: dt.date | None = None


ActionKind = Literal["observe", "buy", "increase", "hold", "reduce", "exit", "cancel"]


class ActionIntent(Frozen):
    action_id: Identifier
    scope: InvestorScope
    ts_code: str = Field(min_length=1)
    as_of: dt.date
    action: ActionKind
    reason: str = Field(min_length=1)
    source_refs: tuple[Text, ...] = ()
    quantity: Number | None = Field(default=None, gt=0)
    limit_price: Number | None = Field(default=None, gt=0)
    stop_price: Number | None = Field(default=None, gt=0)

    @field_validator("ts_code")
    @classmethod
    def valid_code(cls, value: str) -> str:
        if not _CODE.fullmatch(value):
            raise ValueError("invalid security code")
        return value

    @field_validator("quantity", "limit_price", "stop_price")
    @classmethod
    def finite_number(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("number must be finite")
        return value

    @model_validator(mode="after")
    def valid_stop_price(self) -> ActionIntent:
        if self.stop_price is not None:
            if self.action not in {"reduce", "exit"}:
                raise ValueError("stop_price is only supported for reduce or exit actions")
            if self.limit_price is not None and self.limit_price > self.stop_price:
                raise ValueError("sell stop-limit price cannot exceed stop_price")
        return self


class EvidenceFact(Frozen):
    field: str = Field(min_length=1)
    value: Any
    source_ref: str = Field(min_length=1)
    trade_date: dt.date | None = None
    available_on: dt.date | None = None
    source_hash: str | None = None

    @field_validator("value", mode="before")
    @classmethod
    def freeze_value(cls, value):
        return _freeze(value)

    @model_validator(mode="after")
    def valid_value(self) -> EvidenceFact:
        def check(value: Any) -> None:
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("evidence numbers must be finite")
            if isinstance(value, (list, tuple)):
                for item in value:
                    check(item)
            elif isinstance(value, dict):
                for item in value.values():
                    check(item)

        check(self.value)
        if self.available_on and self.trade_date and self.available_on < self.trade_date:
            raise ValueError("evidence available_on cannot precede trade_date")
        return self


class AccountContext(Frozen):
    as_of: dt.date | None = None
    source_refs: tuple[Text, ...] = ()
    paused: bool = Field(default=False, strict=True)
    position_known: bool = Field(default=False, strict=True)
    has_position: bool | None = Field(default=None, strict=True)
    cash_known: bool = Field(default=False, strict=True)
    cash: Number | None = Field(default=None, ge=0)
    nav_known: bool = Field(default=False, strict=True)
    equity: Number | None = Field(default=None, ge=0)
    positions: tuple[PositionView, ...] | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        """Preserve the canonical input of archived v2 audits."""
        payload = handler(self)
        for name in ("equity", "positions"):
            if payload.get(name) is None:
                payload.pop(name, None)
        return payload

    @model_validator(mode="after")
    def consistent(self) -> AccountContext:
        if self.position_known and self.has_position is None:
            raise ValueError("position_known requires has_position")
        if self.cash_known and self.cash is None:
            raise ValueError("cash_known requires cash")
        return self


class PolicyContext(Frozen):
    scope: InvestorScope
    as_of: dt.date
    facts: tuple[EvidenceFact, ...] = ()
    plan_observation: tuple[Text, ...] = ()
    plan_invalidation: tuple[Text, ...] = ()
    account: AccountContext = Field(default_factory=AccountContext)
    assessments: tuple[EvidenceFact, ...] = ()

    @model_validator(mode="after")
    def unique_facts(self) -> PolicyContext:
        keys = [fact.field for fact in (*self.facts, *self.assessments)]
        if len(keys) != len(set(keys)):
            raise ValueError("facts must have one value per field")
        return self


RuleStatus = Literal["pass", "fail", "unknown"]
CheckStatus = Literal["pass", "blocked", "needs_evidence", "review_required"]


class RuleResult(Frozen):
    rule_id: Identifier
    hard: bool = True
    status: RuleStatus
    reason: str = Field(min_length=1)
    evidence_refs: tuple[str, ...] = ()
    remediation: str | None = None


class ActionCheck(Frozen):
    action_id: Identifier
    strategy_version: Identifier
    checker_revision: Identifier
    input_hash: Identifier
    rules_hash: Identifier
    checked_at: dt.date
    status: CheckStatus
    results: tuple[RuleResult, ...] = ()
    not_applicable: tuple[Identifier, ...] = ()


class ActionAudit(Frozen):
    action: ActionIntent
    check: ActionCheck
    recorded_at: dt.datetime
    supersedes_action_id: Identifier | None = None

    @model_validator(mode="after")
    def consistent_action_check(self) -> ActionAudit:
        if (
            self.action.action_id != self.check.action_id
            or self.action.scope.strategy_version != self.check.strategy_version
            or self.action.as_of != self.check.checked_at
        ):
            raise ValueError("action audit check identity/date mismatch")
        return self
