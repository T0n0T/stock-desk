"""Deterministic daily counterfactual evaluation for factor probations."""

from __future__ import annotations

import datetime as dt
import math
from bisect import bisect_right
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import duckdb

from stock_desk.contracts import DbEvidence
from stock_desk.evolution.models import (
    CounterfactualDiff,
    EvolutionExperiment,
    ProbationObservation,
    ProbationRecord,
    ProbationSettlement,
    ProbationStatusEvent,
    evolution_id,
    expression_factor_spec,
)
from stock_desk.evolution.store import EvolutionStore
from stock_desk.factors import DEFAULT_REGISTRY, ExpressionFactor, FactorContext, FactorRegistry
from stock_desk.factors.models import FactorObservation, StrategyFactorBinding
from stock_desk.investor.models import ActionAudit, InvestorScope
from stock_desk.research import stock_cache


def _normalize_weekday_dates(rows: Sequence[tuple[object, ...]]) -> list[dt.date]:
    dates: list[dt.date] = []
    for (value,) in rows:
        day = (
            value.date()
            if isinstance(value, dt.datetime)
            else value
            if isinstance(value, dt.date)
            else dt.date.fromisoformat(str(value)[:10])
        )
        if day.weekday() < 5:
            dates.append(day)
    return dates


@lru_cache(maxsize=4)
def _load_exchange_calendar(
    db_path: str, mtime_ns: int
) -> tuple[frozenset[dt.date], tuple[dt.date, ...]]:
    del mtime_ns
    with stock_cache.connect(Path(db_path)) as con:
        rows = con.execute(
            "SELECT trade_date FROM cache_trade_calendar ORDER BY trade_date"
        ).fetchall()
    unique_sorted = tuple(sorted(set(_normalize_weekday_dates(rows))))
    return frozenset(unique_sorted), unique_sorted


def _default_exchange_calendar() -> tuple[frozenset[dt.date], tuple[dt.date, ...]]:
    path = stock_cache.DB_PATH
    try:
        stat = path.stat()
        return _load_exchange_calendar(str(path), stat.st_mtime_ns)
    except (duckdb.Error, stock_cache.DataLayerError, OSError):
        return frozenset(), ()


class ProbationTracker:
    """Advance candidate factors through a zero-LLM forward probation."""

    def __init__(
        self,
        store: EvolutionStore,
        *,
        settlement_horizon_days: int = 5,
        degradation_threshold: float = -0.02,
        min_degradation_settlements: int = 3,
        registry: FactorRegistry | None = None,
        trading_calendar: Collection[dt.date] | None = None,
    ) -> None:
        if settlement_horizon_days < 1:
            raise ValueError("settlement_horizon_days must be >= 1")
        if min_degradation_settlements < 1:
            raise ValueError("min_degradation_settlements must be >= 1")
        if not math.isfinite(float(degradation_threshold)):
            raise ValueError("degradation_threshold must be finite")
        self.store = store
        self.settlement_horizon_days = settlement_horizon_days
        self.degradation_threshold = float(degradation_threshold)
        self.min_degradation_settlements = min_degradation_settlements
        self.registry = registry or DEFAULT_REGISTRY
        if trading_calendar is not None:
            unique_sorted = tuple(sorted({day for day in trading_calendar if day.weekday() < 5}))
            self._calendar_set: frozenset[dt.date] | None = frozenset(unique_sorted)
            self._calendar_sorted: tuple[dt.date, ...] | None = unique_sorted
        else:
            self._calendar_set = None
            self._calendar_sorted = None

    def _resolve_calendar(self) -> tuple[frozenset[dt.date], tuple[dt.date, ...]]:
        if self._calendar_set is not None and self._calendar_sorted is not None:
            return self._calendar_set, self._calendar_sorted
        return _default_exchange_calendar()

    def _is_trading_day(self, as_of: dt.date, duckdb_con: duckdb.DuckDBPyConnection | None) -> bool:
        if as_of.weekday() >= 5:
            return False
        if duckdb_con is not None:
            row = duckdb_con.execute(
                "SELECT 1 FROM stock_stk_factor_pro WHERE trade_date = ? LIMIT 1",
                [as_of],
            ).fetchone()
            return row is not None
        cal_set, _ = self._resolve_calendar()
        return as_of in cal_set

    def _trading_dates_after(
        self,
        start_exclusive: dt.date,
        end_inclusive: dt.date,
        *,
        duckdb_con: duckdb.DuckDBPyConnection | None,
    ) -> list[dt.date]:
        if duckdb_con is not None:
            rows = duckdb_con.execute(
                "SELECT DISTINCT trade_date FROM stock_stk_factor_pro "
                "WHERE trade_date > ? AND trade_date <= ? ORDER BY trade_date",
                [start_exclusive, end_inclusive],
            ).fetchall()
            return _normalize_weekday_dates(rows)
        _, cal_sorted = self._resolve_calendar()
        lo = bisect_right(cal_sorted, start_exclusive)
        hi = bisect_right(cal_sorted, end_inclusive)
        return list(cal_sorted[lo:hi])

    def advance_day(
        self,
        as_of: dt.date,
        *,
        evidence_by_scope: Mapping[InvestorScope, Mapping[str, Sequence[DbEvidence]]],
        actions_by_scope: Mapping[InvestorScope, Sequence[ActionAudit]],
        nav_by_scope: Mapping[InvestorScope, float | None],
        price_lookup: Callable[[str, dt.date], float | None],
        duckdb_con: duckdb.DuckDBPyConnection | None = None,
        scopes: Collection[InvestorScope] | None = None,
        research_complete_by_scope: Mapping[InvestorScope, bool] | None = None,
    ) -> list[ProbationObservation]:
        if not self._is_trading_day(as_of, duckdb_con):
            return []
        allowed_scopes = frozenset(scopes) if scopes is not None else None
        results: list[ProbationObservation] = []
        for probation in self.store.list_probations(as_of=as_of):
            if probation.started_on >= as_of:
                continue
            if allowed_scopes is not None and probation.scope not in allowed_scopes:
                continue
            with self.store.transaction():
                status = self.store.latest_probation_status(probation.probation_id, as_of=as_of)
                if status == "ready_for_decision":
                    self._settle_ready_probation(
                        probation,
                        as_of,
                        price_lookup=price_lookup,
                        duckdb_con=duckdb_con,
                    )
                    continue
                if status not in {"observing", "flagged_degraded"}:
                    continue
                if research_complete_by_scope is not None and not research_complete_by_scope.get(
                    probation.scope, False
                ):
                    self._settle_ready_probation(
                        probation,
                        as_of,
                        price_lookup=price_lookup,
                        duckdb_con=duckdb_con,
                    )
                    continue
                results.append(
                    self._advance_probation(
                        probation,
                        as_of,
                        evidence_by_scope=evidence_by_scope,
                        actions_by_scope=actions_by_scope,
                        nav_by_scope=nav_by_scope,
                        price_lookup=price_lookup,
                        duckdb_con=duckdb_con,
                    )
                )
        return results

    def _settle_ready_probation(
        self,
        probation: ProbationRecord,
        as_of: dt.date,
        *,
        price_lookup: Callable[[str, dt.date], float | None],
        duckdb_con: duckdb.DuckDBPyConnection | None,
    ) -> None:
        prior = self.store.list_probation_observations(probation.probation_id, as_of=as_of)
        if not prior:
            return
        self._settle_due(
            probation,
            as_of,
            observations=prior,
            price_lookup=price_lookup,
            notes=[],
            duckdb_con=duckdb_con,
        )

    def _advance_probation(
        self,
        probation: ProbationRecord,
        as_of: dt.date,
        *,
        evidence_by_scope: Mapping[InvestorScope, Mapping[str, Sequence[DbEvidence]]],
        actions_by_scope: Mapping[InvestorScope, Sequence[ActionAudit]],
        nav_by_scope: Mapping[InvestorScope, float | None],
        price_lookup: Callable[[str, dt.date], float | None],
        duckdb_con: duckdb.DuckDBPyConnection | None,
    ) -> ProbationObservation:
        prior = self.store.list_probation_observations(probation.probation_id, as_of=as_of)
        existing = next((item for item in prior if item.trade_date == as_of), None)

        notes: list[str] = []
        observation: ProbationObservation
        if existing is None:
            experiment = self.store.get_experiment(probation.experiment_id, as_of=as_of)
            hypothesis = self.store.get_hypothesis(probation.hypothesis_id, as_of=as_of)
            bindings: tuple[StrategyFactorBinding, ...] = ()
            registry = self.registry.clone()
            if experiment is None:
                notes.append(f"experiment {probation.experiment_id} is missing")
            elif hypothesis is None:
                notes.append(f"hypothesis {probation.hypothesis_id} is missing")
            else:
                registry, bindings = self._rebuild_registry(
                    self.registry, hypothesis.candidate_factors, experiment
                )

            actions = self._passing_actions(
                actions_by_scope.get(probation.scope, ()), as_of, probation.scope
            )
            action_by_code = self._actions_by_code(actions)
            evidence = evidence_by_scope.get(probation.scope, {})
            sorted_symbols = sorted(evidence)
            diffs: list[CounterfactualDiff] = []
            evaluated_codes: list[str] = []
            evaluated: dict[
                str,
                tuple[
                    tuple[FactorObservation | None, ...],
                    dict[tuple[str, str], float | None],
                    dict[str, float | None],
                ],
            ] = {}
            id_counts: dict[str, int] = {}
            for binding in bindings:
                id_counts[binding.factor_id] = id_counts.get(binding.factor_id, 0) + 1
            context = FactorContext(con=duckdb_con)
            cross_sectional = self._evaluate_cross_sectional(
                registry, bindings, context, sorted_symbols, as_of, notes
            )
            for code in sorted_symbols:
                evaluated_codes.append(code)
                dated_evidence = tuple(
                    item
                    for item in evidence.get(code, ())
                    if item.trade_date <= as_of
                    and (item.published_at is None or item.published_at <= as_of)
                )
                code_context = FactorContext(
                    con=duckdb_con, evidence=dated_evidence, _cache=context._cache
                )
                observations = self._evaluate_bindings(
                    registry, bindings, code_context, code, as_of, notes, cross_sectional
                )
                binding_values = {
                    (binding.factor_id, binding.factor_version): (
                        observation.value if observation is not None else None
                    )
                    for binding, observation in zip(bindings, observations, strict=True)
                }
                factor_values = {
                    (
                        f"{binding.factor_id}@{binding.factor_version}"
                        if id_counts[binding.factor_id] > 1
                        else binding.factor_id
                    ): (observation.value if observation is not None else None)
                    for binding, observation in zip(bindings, observations, strict=True)
                }
                evaluated[code] = (observations, binding_values, factor_values)

            bought_by_factor = {
                (binding.factor_id, binding.factor_version): tuple(
                    binding_vals.get((binding.factor_id, binding.factor_version))
                    for sym, (_, binding_vals, _) in evaluated.items()
                    if sym in action_by_code
                )
                for binding in bindings
            }
            unbought_by_factor = {
                (binding.factor_id, binding.factor_version): tuple(
                    binding_vals.get((binding.factor_id, binding.factor_version))
                    for sym, (_, binding_vals, _) in evaluated.items()
                    if sym not in action_by_code
                )
                for binding in bindings
            }
            for code in sorted_symbols:
                observations, _, factor_values = evaluated[code]
                effect, reason = self._classify(
                    bindings,
                    observations,
                    action_by_code.get(code),
                    registry,
                    bought_by_factor,
                    unbought_by_factor,
                )
                baseline_action = (
                    action_by_code.get(code).action.action if code in action_by_code else "none"
                )
                diffs.append(
                    CounterfactualDiff(
                        ts_code=code,
                        baseline_action=baseline_action,
                        candidate_effect=effect,
                        factor_values=factor_values,
                        reason=reason,
                        horizon_days=self.settlement_horizon_days,
                    )
                )

            observation = ProbationObservation(
                observation_id=evolution_id(
                    "pobs", {"probation_id": probation.probation_id, "trade_date": as_of}
                ),
                probation_id=probation.probation_id,
                trade_date=as_of,
                evaluated_codes=tuple(evaluated_codes),
                counterfactual_diffs=tuple(diffs),
                baseline_nav=nav_by_scope.get(probation.scope),
                notes=tuple(notes),
            )
        else:
            observation = existing

        all_observations = prior + (() if existing is not None else (observation,))
        self._settle_due(
            probation,
            as_of,
            observations=all_observations,
            price_lookup=price_lookup,
            notes=notes,
            duckdb_con=duckdb_con,
        )
        settlements = self.store.list_probation_settlements(probation.probation_id, as_of=as_of)
        trading_settlements = tuple(
            item for item in settlements if self._is_trading_day(item.settled_on, duckdb_con)
        )
        settled_trading_days = {item.settled_on for item in trading_settlements}
        is_degraded = (
            len(settled_trading_days) >= self.min_degradation_settlements
            and sum(item.realized_return_delta for item in trading_settlements)
            <= self.degradation_threshold
        )
        if existing is None:
            observation = observation.model_copy(
                update={"degradation_flag": is_degraded, "notes": tuple(notes)}
            )
            self.store.save_probation_observation(observation)
        else:
            observation = existing
        trading_observation_count = len(
            {
                item.trade_date
                for item in all_observations
                if self._is_trading_day(item.trade_date, duckdb_con)
            }
        )
        self._transition(probation, as_of, trading_observation_count, is_degraded)
        return observation

    @staticmethod
    def _rebuild_registry(
        base_registry: FactorRegistry,
        candidate_bindings: Sequence[StrategyFactorBinding],
        experiment: EvolutionExperiment,
    ) -> tuple[FactorRegistry, tuple[StrategyFactorBinding, ...]]:
        registry = base_registry.clone()
        # The tracker uses its configured registry in the caller. This helper only
        # supplies the expression construction and binding order.
        bindings = list(candidate_bindings)
        expression_ids = {
            (item.factor_id, item.factor_version) for item in experiment.expression_specs
        }
        bindings = [
            item for item in bindings if (item.factor_id, item.factor_version) not in expression_ids
        ]
        for draft in experiment.expression_specs:
            if registry.has(draft.factor_id, draft.factor_version):
                raise ValueError(
                    f"expression factor conflicts with registry: {draft.factor_id}@{draft.factor_version}"
                )
            registry.register(
                ExpressionFactor(
                    expression_factor_spec(draft), draft.expression, draft.financial_hypothesis
                ),
                replace=False,
            )
            bindings.append(
                StrategyFactorBinding(
                    factor_id=draft.factor_id,
                    factor_version=draft.factor_version,
                    role=draft.role,
                    interpretation=draft.financial_hypothesis,
                )
            )
        return registry, tuple(bindings)

    @staticmethod
    def _passing_actions(
        actions: Sequence[ActionAudit],
        as_of: dt.date,
        scope: InvestorScope,
    ) -> tuple[ActionAudit, ...]:
        return tuple(
            sorted(
                (
                    item
                    for item in actions
                    if item.check.status == "pass"
                    and item.action.scope == scope
                    and item.action.action in {"buy", "increase"}
                    and item.action.as_of == as_of
                    and item.recorded_at.date() <= as_of
                ),
                key=lambda item: item.action.action_id,
            )
        )

    @staticmethod
    def _actions_by_code(actions: Sequence[ActionAudit]) -> dict[str, ActionAudit]:
        result: dict[str, ActionAudit] = {}
        for item in actions:
            result.setdefault(item.action.ts_code, item)
        return result

    @staticmethod
    def _evaluate_cross_sectional(
        registry: FactorRegistry,
        bindings: Sequence[StrategyFactorBinding],
        context: FactorContext,
        symbols: Sequence[str],
        as_of: dt.date,
        notes: list[str],
    ) -> dict[tuple[str, str], dict[str, FactorObservation]]:
        results: dict[tuple[str, str], dict[str, FactorObservation]] = {}
        if not symbols:
            return results
        for binding in bindings:
            key = (binding.factor_id, binding.factor_version)
            if key in results:
                continue
            if not registry.has(binding.factor_id, binding.factor_version):
                continue
            factor = registry.get(binding.factor_id, binding.factor_version)
            if not (isinstance(factor, ExpressionFactor) and factor.uses_cross_section):
                continue
            by_code: dict[str, FactorObservation] = {}
            try:
                panel = factor.compute_panel(context, [as_of], symbols)
                for row in panel.iter_rows(named=True):
                    code = str(row["ts_code"])
                    by_code[code] = factor.make_observation(
                        ts_code=code,
                        trade_date=as_of,
                        available_on=row.get("available_on") or as_of,
                        value=row.get("value"),
                        label=row.get("label"),
                        status=row.get("status"),
                        source_refs=tuple(
                            f"stock_stk_factor_pro:{col}" for col in factor.source_columns
                        ),
                        inputs={
                            "expression": factor.expression,
                            "hypothesis": factor.hypothesis,
                        },
                    )
            except Exception as exc:  # noqa: BLE001
                notes.append(
                    f"factor {binding.factor_id}@{binding.factor_version} panel evaluation failed: {exc}"
                )
            results[key] = by_code
        return results

    @staticmethod
    def _evaluate_bindings(
        registry: FactorRegistry,
        bindings: Sequence[StrategyFactorBinding],
        context: FactorContext,
        code: str,
        as_of: dt.date,
        notes: list[str],
        cross_sectional: Mapping[tuple[str, str], Mapping[str, FactorObservation]],
    ) -> tuple[FactorObservation | None, ...]:
        observations: list[FactorObservation | None] = []
        for binding in bindings:
            try:
                factor = registry.get(binding.factor_id, binding.factor_version)
                key = (binding.factor_id, binding.factor_version)
                if key in cross_sectional:
                    obs = cross_sectional[key].get(code)
                    if obs is None:
                        obs = factor.make_observation(
                            ts_code=code, trade_date=as_of, status="missing"
                        )
                    observations.append(obs)
                else:
                    observations.append(factor.compute_point(context, code, as_of))
            except Exception as exc:  # noqa: BLE001
                notes.append(
                    f"factor {binding.factor_id}@{binding.factor_version} failed for {code}: {exc}"
                )
                observations.append(None)
        return tuple(observations)

    @classmethod
    def _classify(
        cls,
        bindings: Sequence[StrategyFactorBinding],
        observations: Sequence[FactorObservation | None],
        action: ActionAudit | None,
        registry: FactorRegistry,
        bought_by_factor: Mapping[tuple[str, str], Sequence[float | None]],
        unbought_by_factor: Mapping[tuple[str, str], Sequence[float | None]],
    ) -> tuple[str, str]:
        filter_bindings = [
            (binding, observation)
            for binding, observation in zip(bindings, observations, strict=True)
            if binding.role in {"hard_gate", "context_filter"}
        ]
        if (
            any(cls._blocks(registry, observation) for _, observation in filter_bindings)
            and action is not None
        ):
            return (
                "would_block",
                "candidate filter is an extreme adverse signal for a passing buy/increase",
            )
        if action is None and any(
            cls._highlights(registry, observation) for _, observation in filter_bindings
        ):
            return (
                "would_highlight",
                "candidate filter gives a strong favorable signal without a buy/increase action",
            )

        ranked = [
            (binding, observation)
            for binding, observation in zip(bindings, observations, strict=True)
            if binding.role in {"weighted_score", "reference"}
            and observation is not None
            and observation.value is not None
            and math.isfinite(observation.value)
        ]
        if ranked and any(
            cls._rank_diverges(
                registry,
                binding,
                observation,
                action,
                bought_by_factor.get((binding.factor_id, binding.factor_version), ()),
                unbought_by_factor.get((binding.factor_id, binding.factor_version), ()),
            )
            for binding, observation in ranked
        ):
            return "rank_shift", "candidate score diverges from the baseline action or peer ranking"
        return "aligned", "candidate signal does not change the baseline action"

    @staticmethod
    def _blocks(registry: FactorRegistry, observation: FactorObservation | None) -> bool:
        if observation is None:
            return False
        if observation.label in {"block", "blocked", "fail", "reject", "overextended"}:
            return True
        if observation.value is None or not math.isfinite(observation.value):
            return False
        value = observation.value
        factor_id = observation.factor_id
        if factor_id in {"bias_6", "bias_12"}:
            return value > 8.0
        if factor_id in {"rsi_6", "rsi_12"}:
            return value >= 80.0
        if factor_id == "kdj_j":
            return value >= 100.0
        spec = registry.get(observation.factor_id, observation.factor_version).spec
        if spec.unit in {"z", "zscore"}:
            if spec.direction == "higher_better":
                return value <= -2.0
            if spec.direction == "lower_better":
                return value >= 2.0
        return False

    @staticmethod
    def _highlights(registry: FactorRegistry, observation: FactorObservation | None) -> bool:
        if observation is None or observation.value is None or not math.isfinite(observation.value):
            return False
        value = observation.value
        factor_id = observation.factor_id
        if factor_id in {"bias_6", "bias_12"}:
            return value <= -5.0
        if factor_id in {"rsi_6", "rsi_12"}:
            return value <= 25.0
        if factor_id == "kdj_j":
            return value <= 0.0
        spec = registry.get(observation.factor_id, observation.factor_version).spec
        if spec.unit in {"z", "zscore"}:
            if spec.direction == "higher_better":
                return value >= 2.0
            if spec.direction == "lower_better":
                return value <= -2.0
        return False

    @staticmethod
    def _orient_score(direction: str, value: float) -> float | None:
        if direction == "higher_better":
            return value
        if direction == "lower_better":
            return -value
        return None

    @classmethod
    def _rank_diverges(
        cls,
        registry: FactorRegistry,
        binding: StrategyFactorBinding,
        observation: FactorObservation,
        action: ActionAudit | None,
        bought_values: Sequence[float | None],
        unbought_values: Sequence[float | None],
    ) -> bool:
        if observation.value is None or not math.isfinite(observation.value):
            return False
        spec = registry.get(binding.factor_id, binding.factor_version).spec
        oriented = cls._orient_score(spec.direction, float(observation.value))
        if oriented is None:
            return False
        if action is not None:
            unbought_scores = [
                score
                for val in unbought_values
                if val is not None
                and math.isfinite(float(val))
                and (score := cls._orient_score(spec.direction, float(val))) is not None
            ]
            return any(peer > oriented for peer in unbought_scores)
        bought_scores = [
            score
            for val in bought_values
            if val is not None
            and math.isfinite(float(val))
            and (score := cls._orient_score(spec.direction, float(val))) is not None
        ]
        return any(oriented > peer for peer in bought_scores)

    def _settle_due(
        self,
        probation: ProbationRecord,
        as_of: dt.date,
        *,
        observations: Sequence[ProbationObservation],
        price_lookup: Callable[[str, dt.date], float | None],
        notes: list[str],
        duckdb_con: duckdb.DuckDBPyConnection | None = None,
    ) -> None:
        settled_keys = {
            (item.source_trade_date, item.ts_code, item.horizon_days)
            for item in self.store.list_probation_settlements(probation.probation_id, as_of=as_of)
        }
        for observation in observations:
            if observation.trade_date >= as_of:
                continue
            later_dates = self._trading_dates_after(
                observation.trade_date,
                as_of,
                duckdb_con=duckdb_con,
            )
            for diff in observation.counterfactual_diffs:
                if diff.candidate_effect not in {"would_block", "would_highlight"}:
                    continue
                key = (observation.trade_date, diff.ts_code, diff.horizon_days)
                if key in settled_keys:
                    continue
                if len(later_dates) < diff.horizon_days:
                    continue
                source_price = self._finite_price(
                    price_lookup, diff.ts_code, observation.trade_date
                )
                if source_price is None:
                    notes.append(
                        f"price unavailable for {diff.ts_code} settlement from {observation.trade_date}"
                    )
                    continue
                settlement_date: dt.date | None = None
                settlement_price: float | None = None
                for candidate_date in later_dates[diff.horizon_days - 1 :]:
                    if (candidate_date - observation.trade_date).days < diff.horizon_days:
                        continue
                    candidate_price = self._finite_price(price_lookup, diff.ts_code, candidate_date)
                    if candidate_price is not None:
                        settlement_date = candidate_date
                        settlement_price = candidate_price
                        break
                if settlement_date is None or settlement_price is None:
                    notes.append(
                        f"price unavailable for {diff.ts_code} settlement from {observation.trade_date}"
                    )
                    continue
                realized = (settlement_price - source_price) / source_price
                delta = -realized if diff.candidate_effect == "would_block" else realized
                self.store.save_probation_settlement(
                    ProbationSettlement(
                        probation_id=probation.probation_id,
                        source_trade_date=observation.trade_date,
                        ts_code=diff.ts_code,
                        horizon_days=diff.horizon_days,
                        settled_on=settlement_date,
                        realized_return_delta=delta,
                        note=f"{diff.candidate_effect} settlement",
                    )
                )

    @staticmethod
    def _finite_price(
        price_lookup: Callable[[str, dt.date], float | None], code: str, day: dt.date
    ) -> float | None:
        try:
            value = price_lookup(code, day)
            if value is None:
                return None
            numeric = float(value)
        except Exception:  # noqa: BLE001
            return None
        if not math.isfinite(numeric) or numeric <= 0:
            return None
        return numeric

    def _transition(
        self, probation: ProbationRecord, as_of: dt.date, observation_count: int, is_degraded: bool
    ) -> None:
        current = self.store.latest_probation_status(probation.probation_id, as_of=as_of)
        if current not in {"observing", "flagged_degraded"}:
            return
        if observation_count >= probation.target_trading_days:
            target = "ready_for_decision"
            reason = "target probation trading days reached"
        elif is_degraded:
            target = "flagged_degraded"
            reason = "cumulative realized return delta exceeded degradation threshold"
        else:
            return
        if current == target:
            return
        self.store.save_probation_event(
            ProbationStatusEvent(
                event_id=evolution_id(
                    "pev",
                    {"probation_id": probation.probation_id, "event_date": as_of, "status": target},
                ),
                probation_id=probation.probation_id,
                event_date=as_of,
                status=target,
                reason=reason,
            )
        )


__all__ = ["ProbationTracker"]
