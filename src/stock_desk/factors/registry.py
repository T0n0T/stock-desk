"""Central factor registry for deterministic lookup and bundle computation."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import polars as pl

from stock_desk.factors.models import (
    FACTOR_PANEL_SCHEMA,
    Factor,
    FactorBundle,
    FactorCategory,
    FactorContext,
    FactorSpec,
    FactorStatus,
    StrategyFactorBinding,
    empty_factor_panel,
)


class FactorRegistry:
    """In-process registry keyed by (factor_id, version)."""

    def __init__(self) -> None:
        self._factors: dict[tuple[str, str], Factor] = {}

    def register(self, factor: Factor, *, replace: bool = False) -> Factor:
        key = (factor.spec.factor_id, factor.spec.version)
        if key in self._factors and not replace:
            raise ValueError(f"factor already registered: {factor.spec.qualified_id}")
        self._factors[key] = factor
        return factor

    def clone(self) -> FactorRegistry:
        """Return an independent registry sharing the same immutable factor objects.

        Used by ad-hoc evolution evaluation to register temporary expression
        factors without mutating the process-wide ``DEFAULT_REGISTRY``.
        """
        clone = FactorRegistry()
        clone._factors = dict(self._factors)
        return clone

    def default_version(self, factor_id: str) -> str | None:
        """Return the newest registered version for ``factor_id``, if any."""
        versions = sorted(version for fid, version in self._factors if fid == factor_id)
        return versions[-1] if versions else None

    def get(self, factor_id: str, version: str = "1") -> Factor:
        key = (factor_id, version)
        if key not in self._factors:
            raise KeyError(f"unknown factor: {factor_id}@{version}")
        return self._factors[key]

    def has(self, factor_id: str, version: str = "1") -> bool:
        return (factor_id, version) in self._factors

    def list_specs(
        self,
        *,
        category: FactorCategory | None = None,
        status: FactorStatus | None = None,
    ) -> tuple[FactorSpec, ...]:
        specs = [
            f.spec
            for _, f in sorted(self._factors.items())
            if (category is None or f.spec.category == category)
            and (status is None or f.spec.status == status)
        ]
        return tuple(specs)

    def compute_bundle(
        self,
        bindings: Sequence[StrategyFactorBinding],
        ctx: FactorContext,
        ts_code: str,
        as_of: dt.date,
    ) -> FactorBundle:
        observations = tuple(
            self.get(b.factor_id, b.factor_version).compute_point(ctx, ts_code, as_of)
            for b in bindings
        )
        return FactorBundle(
            ts_code=ts_code,
            as_of=as_of,
            observations=observations,
            bindings=tuple(bindings),
        )

    def compute_panel(
        self,
        factor_keys: Sequence[tuple[str, str] | str],
        ctx: FactorContext,
        dates: Sequence[dt.date],
        universe: Sequence[str],
    ) -> pl.DataFrame:
        frames: list[pl.DataFrame] = []
        for item in factor_keys:
            factor_id, version = (item, "1") if isinstance(item, str) else item
            frame = self.get(factor_id, version).compute_panel(ctx, dates, universe)
            if not frame.is_empty():
                frames.append(frame)
        if not frames:
            return empty_factor_panel()
        return pl.concat(frames, how="vertical").cast(FACTOR_PANEL_SCHEMA)
