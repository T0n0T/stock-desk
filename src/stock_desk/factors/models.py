"""Core domain objects for the factor library.

All factors share a single canonical long-table schema (`FACTOR_PANEL_SCHEMA`)
and immutable Pydantic contracts so that factor evaluation, investor
explanations, and akquant backtest adapters consume the exact same definitions.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import duckdb
import polars as pl
from pydantic import Field, field_validator, model_validator

from stock_desk.contracts import DbEvidence, Frozen

FactorCategory = Literal["price_volume", "sentiment", "theme", "fundamental"]
FactorStatus = Literal["active", "candidate", "deprecated"]
FactorDirection = Literal["higher_better", "lower_better", "regime"]
FactorScope = Literal["security", "market"]
ObservationStatus = Literal["ok", "missing", "unavailable"]
FactorBindingRole = Literal["hard_gate", "weighted_score", "context_filter", "reference"]
CitationImpact = Literal["support", "oppose", "neutral", "missing"]

MARKET_CODE = "MARKET"

FACTOR_PANEL_SCHEMA: dict[str, pl.DataType] = {
    "ts_code": pl.Utf8,
    "trade_date": pl.Date,
    "available_on": pl.Date,
    "factor_id": pl.Utf8,
    "factor_version": pl.Utf8,
    "value": pl.Float64,
    "label": pl.Utf8,
    "status": pl.Utf8,
}


def empty_factor_panel() -> pl.DataFrame:
    return pl.DataFrame(schema=FACTOR_PANEL_SCHEMA)


def _canonical_hash(payload: Any) -> str:
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    return None


class FactorSpec(Frozen):
    """Immutable identity and semantic definition of a registered factor."""

    factor_id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    version: str = Field(default="1", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,31}$")
    name: str = Field(min_length=1)
    category: FactorCategory
    scope: FactorScope = "security"
    frequency: Literal["daily", "event", "quarterly"] = "daily"
    status: FactorStatus = "active"
    unit: str = ""
    direction: FactorDirection = "higher_better"
    as_of_rule: str = Field(min_length=1)
    description: str = Field(min_length=1)
    evidence_fields: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()

    @property
    def qualified_id(self) -> str:
        return f"{self.factor_id}@{self.version}"

    def encode_label(self, label: str | None) -> float | None:
        if label is None or not self.categories:
            return None
        try:
            return float(self.categories.index(label))
        except ValueError:
            return None


class FactorObservation(Frozen):
    """A single reproducible, dated factor observation for one symbol or MARKET."""

    factor_id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    factor_version: str = Field(min_length=1)
    ts_code: str = Field(min_length=1)
    trade_date: dt.date
    available_on: dt.date
    value: float | None = None
    label: str | None = None
    status: ObservationStatus = "ok"
    unit: str = ""
    source_refs: tuple[str, ...] = ()
    inputs_hash: str = ""

    @field_validator("value")
    @classmethod
    def _value_must_be_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("factor observation value must be finite")
        return value

    @model_validator(mode="after")
    def _validate_status_and_dates(self) -> FactorObservation:
        if self.available_on > self.trade_date:
            raise ValueError("factor observation available_on cannot exceed trade_date")
        if self.status == "ok" and self.value is None and self.label is None:
            raise ValueError("ok observation must provide numeric value or label")
        return self

    @property
    def display_value(self) -> float | str | None:
        if self.label is not None and self.value is None:
            return self.label
        if self.value is not None:
            return self.value
        return self.label

    def matches_observed(self, observed: float | str | bool | None, *, tol: float = 1e-4) -> bool:
        if self.status != "ok":
            return observed is None
        if isinstance(observed, bool):
            if self.label is not None and self.label.lower() in {"true", "false"}:
                return (self.label.lower() == "true") == observed
            if self.value is not None:
                return (self.value != 0.0) == observed
            return False
        if isinstance(observed, (int, float)) and self.value is not None:
            return math.isfinite(float(observed)) and math.isclose(
                float(observed), self.value, rel_tol=tol, abs_tol=tol
            )
        if isinstance(observed, str):
            text = observed.strip()
            if self.label is not None and text == self.label:
                return True
            if self.value is not None:
                try:
                    num = float(text)
                except ValueError:
                    return False
                return math.isfinite(num) and math.isclose(
                    num, self.value, rel_tol=tol, abs_tol=tol
                )
        return False


class StrategyFactorBinding(Frozen):
    """Declarative binding between an investor strategy and a registered factor."""

    factor_id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    factor_version: str = Field(default="1", min_length=1)
    role: FactorBindingRole
    interpretation: str = Field(min_length=1)


class FactorCitation(Frozen):
    """Investor's data-backed factor explanation attached to a decision or intent."""

    factor_id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    factor_version: str = Field(default="1", min_length=1)
    observed_value: float | str | bool | None = None
    stance_impact: CitationImpact
    explanation: str = Field(min_length=2, max_length=400)

    @field_validator("observed_value")
    @classmethod
    def _finite_observed(cls, value: float | str | bool | None) -> float | str | bool | None:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("observed_value must be finite")
        return value


class FactorBundle(Frozen):
    """All strategy-bound factor observations for one security at one date."""

    ts_code: str = Field(min_length=1)
    as_of: dt.date
    observations: tuple[FactorObservation, ...] = ()
    bindings: tuple[StrategyFactorBinding, ...] = ()

    def get(self, factor_id: str, version: str | None = None) -> FactorObservation | None:
        for obs in self.observations:
            if obs.factor_id == factor_id and (version is None or obs.factor_version == version):
                return obs
        return None

    def missing_hard_gates(self, citations: Sequence[FactorCitation]) -> tuple[str, ...]:
        cited = {(c.factor_id, c.factor_version) for c in citations}
        return tuple(
            b.factor_id
            for b in self.bindings
            if b.role == "hard_gate" and (b.factor_id, b.factor_version) not in cited
        )

    def validate_citations(self, citations: Sequence[FactorCitation]) -> tuple[str, ...]:
        """Validate investor factor citations against host-computed observations.

        Raises ValueError on fabricated factor IDs, mismatched numeric/label
        values, or claiming support/oppose on missing factor observations.
        Returns the tuple of uncovered hard_gate factor_ids (for audit warning).
        """
        seen: set[tuple[str, str]] = set()
        for citation in citations:
            key = (citation.factor_id, citation.factor_version)
            if key in seen:
                raise ValueError(
                    f"duplicate factor citation: {citation.factor_id}@{citation.factor_version}"
                )
            seen.add(key)
            obs = self.get(citation.factor_id, citation.factor_version)
            if obs is None:
                raise ValueError(
                    f"factor citation not in host factor bundle: {citation.factor_id}@{citation.factor_version}"
                )
            if obs.status != "ok":
                if citation.stance_impact != "missing" or citation.observed_value is not None:
                    raise ValueError(
                        f"missing factor {citation.factor_id}@{citation.factor_version} "
                        "must use stance_impact='missing' and observed_value=None"
                    )
                continue
            if citation.stance_impact == "missing":
                raise ValueError(
                    f"available factor {citation.factor_id}@{citation.factor_version} "
                    "cannot be marked stance_impact='missing'"
                )
            if not obs.matches_observed(citation.observed_value):
                raise ValueError(
                    f"factor citation value mismatch for {citation.factor_id}@{citation.factor_version}: "
                    f"cited={citation.observed_value!r}, host={obs.display_value!r}"
                )
        return self.missing_hard_gates(citations)

    def to_panel(self) -> pl.DataFrame:
        if not self.observations:
            return empty_factor_panel()
        rows = [
            {
                "ts_code": obs.ts_code,
                "trade_date": obs.trade_date,
                "available_on": obs.available_on,
                "factor_id": obs.factor_id,
                "factor_version": obs.factor_version,
                "value": obs.value,
                "label": obs.label,
                "status": obs.status,
            }
            for obs in self.observations
        ]
        return pl.DataFrame(rows, schema=FACTOR_PANEL_SCHEMA)


@dataclass
class FactorContext:
    """Shared read-only computation context passed to Factor methods."""

    con: duckdb.DuckDBPyConnection | None = None
    evidence: tuple[DbEvidence, ...] = ()
    fundamentals_fetcher: Any = None
    _cache: dict[tuple[Any, ...], Any] | None = None

    def __post_init__(self) -> None:
        if self._cache is None:
            self._cache = {}

    def cached(self, key: tuple[Any, ...], producer) -> Any:
        assert self._cache is not None
        if key not in self._cache:
            self._cache[key] = producer()
        return self._cache[key]

    def evidence_map(self, as_of: dt.date) -> dict[str, DbEvidence]:
        mapping: dict[str, DbEvidence] = {}
        for item in self.evidence:
            if item.trade_date <= as_of:
                mapping[item.field] = item
        return mapping


class Factor(ABC):
    """Base class for all registered factors."""

    spec: FactorSpec

    def __init__(self, spec: FactorSpec) -> None:
        self.spec = spec

    def make_observation(
        self,
        *,
        ts_code: str,
        trade_date: dt.date,
        available_on: dt.date | None = None,
        value: float | None = None,
        label: str | None = None,
        status: ObservationStatus | None = None,
        source_refs: Sequence[str] = (),
        inputs: Any = None,
    ) -> FactorObservation:
        num = _finite_float(value)
        if num is None and label is not None and self.spec.categories:
            num = self.spec.encode_label(label)
        resolved_status: ObservationStatus = (
            status
            if status is not None
            else ("ok" if (num is not None or label is not None) else "missing")
        )
        avail = available_on if available_on is not None else trade_date
        avail = min(avail, trade_date)
        return FactorObservation(
            factor_id=self.spec.factor_id,
            factor_version=self.spec.version,
            ts_code=MARKET_CODE if self.spec.scope == "market" else ts_code,
            trade_date=trade_date,
            available_on=avail,
            value=num,
            label=label,
            status=resolved_status,
            unit=self.spec.unit,
            source_refs=tuple(source_refs),
            inputs_hash=_canonical_hash(
                {
                    "factor": self.spec.qualified_id,
                    "ts_code": ts_code,
                    "trade_date": trade_date.isoformat(),
                    "available_on": avail.isoformat(),
                    "value": num,
                    "label": label,
                    "status": resolved_status,
                    "inputs": inputs,
                }
            ),
        )

    @abstractmethod
    def compute_point(
        self,
        ctx: FactorContext,
        ts_code: str,
        as_of: dt.date,
    ) -> FactorObservation:
        """Compute one reproducible observation for (ts_code, as_of)."""

    def compute_panel(
        self,
        ctx: FactorContext,
        dates: Sequence[dt.date],
        universe: Sequence[str],
    ) -> pl.DataFrame:
        """Compute canonical long-table panel across dates and universe.

        Subclasses can override this with vectorized SQL/Polars batch queries.
        """
        rows: list[dict[str, Any]] = []
        targets: Iterable[str] = (MARKET_CODE,) if self.spec.scope == "market" else universe
        for day in sorted(set(dates)):
            for code in targets:
                obs = self.compute_point(ctx, code, day)
                rows.append(
                    {
                        "ts_code": obs.ts_code,
                        "trade_date": obs.trade_date,
                        "available_on": obs.available_on,
                        "factor_id": obs.factor_id,
                        "factor_version": obs.factor_version,
                        "value": obs.value,
                        "label": obs.label,
                        "status": obs.status,
                    }
                )
        if not rows:
            return empty_factor_panel()
        return pl.DataFrame(rows, schema=FACTOR_PANEL_SCHEMA)
