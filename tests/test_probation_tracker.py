"""Deterministic tests for the daily counterfactual probation tracker."""

from __future__ import annotations

import datetime as dt
import subprocess
import sys

import duckdb
import pytest

from stock_desk.contracts import DbEvidence
from stock_desk.evolution.models import (
    AttemptStats,
    EvolutionAdvisory,
    EvolutionExperiment,
    EvolutionHypothesis,
    ExpressionFactorDraft,
    ProbationRecord,
    ProbationStatusEvent,
)
from stock_desk.evolution.probation import ProbationTracker, _load_exchange_calendar
from stock_desk.evolution.store import EvolutionStore
from stock_desk.factors.builtin import DEFAULT_REGISTRY
from stock_desk.factors.models import StrategyFactorBinding
from stock_desk.investor.models import ActionAudit, ActionCheck, ActionIntent, InvestorScope
from stock_desk.research import stock_cache
from stock_desk.router.models import PerformanceWindow

DAY0 = dt.date(2026, 11, 25)
CODE = "000001.SZ"
TEST_CALENDAR: tuple[dt.date, ...] = (
    dt.date(2026, 11, 25),
    dt.date(2026, 11, 26),
    dt.date(2026, 11, 27),
    dt.date(2026, 11, 30),
    dt.date(2026, 12, 1),
    dt.date(2026, 12, 2),
    dt.date(2026, 12, 3),
    dt.date(2026, 12, 4),
)


@pytest.fixture(autouse=True)
def _isolate_default_calendar(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(stock_cache, "DB_PATH", tmp_path / "missing-stock-cache.duckdb")
    _load_exchange_calendar.cache_clear()


def _tracker(store: EvolutionStore, **kwargs) -> ProbationTracker:
    kwargs.setdefault("trading_calendar", TEST_CALENDAR)
    return ProbationTracker(store, **kwargs)


def _scope(investor: str = "yangjia") -> InvestorScope:
    return InvestorScope(
        investor=investor,
        account_id=f"{investor}-paper",
        strategy_version="1",
    )


def _action(scope: InvestorScope, day: dt.date, action: str = "buy") -> ActionAudit:
    intent = ActionIntent(
        action_id=f"act_{day.isoformat()}_{CODE}",
        scope=scope,
        ts_code=CODE,
        as_of=day,
        action=action,
        reason="test action",
    )
    check = ActionCheck(
        action_id=intent.action_id,
        strategy_version=scope.strategy_version,
        checker_revision="test",
        input_hash="a" * 16,
        rules_hash="b" * 16,
        checked_at=day,
        status="pass",
    )
    return ActionAudit(
        action=intent,
        check=check,
        recorded_at=dt.datetime.combine(day, dt.time(15, 0), tzinfo=dt.UTC),
    )


def _setup(
    store: EvolutionStore,
    *,
    target_days: int = 3,
    bindings: tuple[StrategyFactorBinding, ...] = (),
    expressions: tuple[ExpressionFactorDraft, ...] = (),
    probation_id: str = "prob_1",
    started_on: dt.date = DAY0,
) -> ProbationRecord:
    scope = _scope()
    enrolled_on = min(DAY0, started_on)
    oos_end = enrolled_on - dt.timedelta(days=5)
    oos_start = enrolled_on - dt.timedelta(days=55)
    train_end = oos_start - dt.timedelta(days=1)
    train_start = train_end - dt.timedelta(days=60)
    window = PerformanceWindow(
        start_date=oos_start,
        end_date=oos_end,
        intervals=2,
        total_return=-0.05,
        source_refs=("nav:1", "nav:2", "nav:3"),
    )
    hypothesis = EvolutionHypothesis(
        hypothesis_id=f"hyp_{probation_id}",
        request_id=f"req_{probation_id}",
        scope=scope,
        created_on=enrolled_on,
        kind="factor_screen",
        summary="candidate factor",
        rationale="test rationale",
        source_window=window,
        candidate_factors=bindings,
    )
    experiment = EvolutionExperiment(
        experiment_id=f"exp_{probation_id}",
        hypothesis_id=hypothesis.hypothesis_id,
        request_id=hypothesis.request_id,
        scope=scope,
        evaluated_on=enrolled_on,
        train_start=train_start,
        train_end=train_end,
        oos_start=oos_start,
        oos_end=oos_end,
        expression_specs=expressions,
        verdict="pass",
        summary="passed",
    )
    advisory = EvolutionAdvisory(
        advisory_id=f"adv_{probation_id}",
        request_id=hypothesis.request_id,
        hypothesis_id=hypothesis.hypothesis_id,
        experiment_id=experiment.experiment_id,
        scope=scope,
        created_on=enrolled_on,
        style_fit_note="test",
        attempt_stats=AttemptStats(total_experiments=1, val_passed=1, holdout_passed=1),
        recommended_action="observe",
        summary="observe",
    )
    for item in (hypothesis, experiment):
        if isinstance(item, EvolutionHypothesis):
            store.save_hypothesis(item)
        else:
            store.save_experiment(item)
    store.save_advisory(advisory)
    probation = ProbationRecord(
        probation_id=probation_id,
        experiment_id=experiment.experiment_id,
        hypothesis_id=hypothesis.hypothesis_id,
        advisory_id=advisory.advisory_id,
        request_id=hypothesis.request_id,
        scope=scope,
        started_on=started_on,
        target_trading_days=target_days,
    )
    store.save_probation(probation)
    store.save_probation_event(
        ProbationStatusEvent(
            event_id=f"event_{probation_id}",
            probation_id=probation_id,
            event_date=started_on,
            status="observing",
            reason="holdout passed",
        )
    )
    return probation


def _evidence(day: dt.date, **values: float) -> tuple[DbEvidence, ...]:
    return tuple(
        DbEvidence(table="stock_stk_factor_pro", field=field, value=value, trade_date=day)
        for field, value in values.items()
    )


def test_daily_advancement_delayed_settlement_and_ready_transition(tmp_path):
    prices = {
        (CODE, dt.date(2026, 11, 26)): 10.0,
        (CODE, dt.date(2026, 11, 27)): 9.8,
        (CODE, dt.date(2026, 11, 30)): 9.6,
    }
    binding = StrategyFactorBinding(
        factor_id="bias_6",
        role="context_filter",
        interpretation="block overextended buys",
    )
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=3, bindings=(binding,))
        tracker = _tracker(store, settlement_horizon_days=2)
        day1 = dt.date(2026, 11, 26)
        result = tracker.advance_day(
            day1,
            evidence_by_scope={probation.scope: {CODE: _evidence(day1, bias_6=12.0)}},
            actions_by_scope={probation.scope: (_action(probation.scope, day1),)},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda code, day: prices.get((code, day)),
        )
        assert result[0].counterfactual_diffs[0].candidate_effect == "would_block"
        assert store.list_probation_settlements(probation.probation_id) == ()

        day2 = dt.date(2026, 11, 27)
        tracker.advance_day(
            day2,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 0.99},
            price_lookup=lambda code, day: prices.get((code, day)),
        )
        assert store.latest_probation_status(probation.probation_id, as_of=day2) == "observing"

        day3 = dt.date(2026, 11, 30)
        tracker.advance_day(
            day3,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 0.98},
            price_lookup=lambda code, day: prices.get((code, day)),
        )
        settlements = store.list_probation_settlements(probation.probation_id, as_of=day3)
        assert len(settlements) == 1
        assert settlements[0].realized_return_delta == pytest.approx(0.04)
        assert (
            store.latest_probation_status(probation.probation_id, as_of=day3)
            == "ready_for_decision"
        )


def test_would_highlight_and_settlement_signs(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6",
        role="context_filter",
        interpretation="highlight oversold names",
    )
    prices = {
        (CODE, dt.date(2026, 11, 26)): 10.0,
        (CODE, dt.date(2026, 11, 27)): 10.5,
        (CODE, dt.date(2026, 11, 30)): 10.6,
    }
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=10, bindings=(binding,))
        tracker = _tracker(store, settlement_horizon_days=2)
        for day, value in (
            (dt.date(2026, 11, 26), -6.0),
            (dt.date(2026, 11, 27), 0.0),
            (dt.date(2026, 11, 30), 0.0),
        ):
            observations = tracker.advance_day(
                day,
                evidence_by_scope={probation.scope: {CODE: _evidence(day, bias_6=value)}},
                actions_by_scope={probation.scope: ()},
                nav_by_scope={probation.scope: 1.0},
                price_lookup=lambda code, current: prices.get((code, current)),
            )
            if day == dt.date(2026, 11, 26):
                assert observations[0].counterfactual_diffs[0].candidate_effect == "would_highlight"
        settlements = store.list_probation_settlements(probation.probation_id)
        assert settlements[0].realized_return_delta == pytest.approx(0.06)


def test_degradation_flags_probation_after_three_bad_settlements(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6", role="context_filter", interpretation="filter"
    )
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=20, bindings=(binding,))
        tracker = _tracker(
            store,
            settlement_horizon_days=1,
            min_degradation_settlements=3,
            degradation_threshold=-0.02,
        )
        prices = {}
        for index, day in enumerate(
            (
                dt.date(2026, 11, 26),
                dt.date(2026, 11, 27),
                dt.date(2026, 11, 30),
                dt.date(2026, 12, 1),
            )
        ):
            prices[(CODE, day)] = 10.0 + index
            observations = tracker.advance_day(
                day,
                evidence_by_scope={probation.scope: {CODE: _evidence(day, bias_6=12.0)}},
                actions_by_scope={probation.scope: (_action(probation.scope, day),)},
                nav_by_scope={probation.scope: 1.0},
                price_lookup=lambda code, current: prices.get((code, current)),
            )
        assert (
            store.latest_probation_status(probation.probation_id, as_of=dt.date(2026, 12, 1))
            == "flagged_degraded"
        )
        assert observations[0].degradation_flag is True


def test_expression_factor_reconstruction_isolated_from_default_registry(tmp_path):
    expression = ExpressionFactorDraft(
        factor_id="candidate_close",
        expression="close",
        financial_hypothesis="price reference",
        role="reference",
    )
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=2, expressions=(expression,))
        con = duckdb.connect(":memory:")
        con.execute(
            "CREATE TABLE stock_stk_factor_pro (ts_code VARCHAR, trade_date DATE, close DOUBLE)"
        )
        day = dt.date(2026, 11, 26)
        con.execute("INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?)", [CODE, day, 12.5])
        tracker = _tracker(store)
        observation = tracker.advance_day(
            day,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda _code, _day: None,
            duckdb_con=con,
        )[0]
        assert observation.counterfactual_diffs[0].factor_values[
            "candidate_close"
        ] == pytest.approx(12.5)
        assert not DEFAULT_REGISTRY.has("candidate_close", "1")


def test_idempotency_skips_closed_ready_and_future_probations(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6", role="context_filter", interpretation="filter"
    )
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=10, bindings=(binding,))
        tracker = _tracker(store)
        day = dt.date(2026, 11, 26)
        kwargs = {
            "evidence_by_scope": {probation.scope: {CODE: _evidence(day, bias_6=12.0)}},
            "actions_by_scope": {probation.scope: (_action(probation.scope, day),)},
            "nav_by_scope": {probation.scope: 1.0},
            "price_lookup": lambda _code, _day: None,
        }
        first = tracker.advance_day(day, **kwargs)[0]
        second = tracker.advance_day(day, **kwargs)[0]
        assert second == first
        assert len(store.list_probation_observations(probation.probation_id)) == 1

        store.save_probation_event(
            ProbationStatusEvent(
                event_id="closed_event",
                probation_id=probation.probation_id,
                event_date=dt.date(2026, 11, 27),
                status="closed",
                reason="rejected",
            )
        )
        ready = _setup(
            store,
            target_days=10,
            bindings=(binding,),
            probation_id="prob_ready",
        )
        store.save_probation_event(
            ProbationStatusEvent(
                event_id="ready_event",
                probation_id=ready.probation_id,
                event_date=dt.date(2026, 11, 26),
                status="ready_for_decision",
                reason="target reached",
            )
        )
        future = _setup(
            store,
            target_days=10,
            bindings=(binding,),
            probation_id="prob_future",
            started_on=dt.date(2026, 12, 1),
        )
        assert tracker.advance_day(dt.date(2026, 11, 30), **kwargs) == []
        assert future.started_on > dt.date(2026, 11, 30)


def test_missing_prices_skip_settlement(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6", role="context_filter", interpretation="filter"
    )
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=10, bindings=(binding,))
        tracker = _tracker(store, settlement_horizon_days=1)
        day1 = dt.date(2026, 11, 26)
        tracker.advance_day(
            day1,
            evidence_by_scope={probation.scope: {CODE: _evidence(day1, bias_6=12.0)}},
            actions_by_scope={probation.scope: (_action(probation.scope, day1),)},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda _code, _day: None,
        )
        day2 = dt.date(2026, 11, 27)
        observation = tracker.advance_day(
            day2,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda _code, _day: None,
        )[0]
        assert store.list_probation_settlements(probation.probation_id) == ()
        assert observation.counterfactual_diffs[0].candidate_effect == "aligned"
        assert any("price unavailable" in note for note in observation.notes)


def test_evolution_tools_fresh_import_has_no_circular_import():
    proc = subprocess.run(
        [sys.executable, "-c", "import stock_desk.tools.evolution_tools"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_cross_sectional_expression_evaluates_across_universe(tmp_path):
    expression = ExpressionFactorDraft(
        factor_id="cs_close_rank",
        expression="cs_rank(close)",
        financial_hypothesis="cross-sectional relative price strength",
        role="reference",
    )
    code_a = "000001.SZ"
    code_b = "000002.SZ"
    day = dt.date(2026, 11, 26)
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=2, expressions=(expression,))
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                "CREATE TABLE stock_stk_factor_pro (ts_code VARCHAR, trade_date DATE, close DOUBLE)"
            )
            con.executemany(
                "INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?)",
                [(code_a, day, 20.0), (code_b, day, 10.0)],
            )
            tracker = _tracker(store)
            observation = tracker.advance_day(
                day,
                evidence_by_scope={probation.scope: {code_a: (), code_b: ()}},
                actions_by_scope={probation.scope: ()},
                nav_by_scope={probation.scope: 1.0},
                price_lookup=lambda _code, _day: None,
                duckdb_con=con,
            )[0]
        finally:
            con.close()
        by_code = {diff.ts_code: diff for diff in observation.counterfactual_diffs}
        assert by_code[code_a].factor_values["cs_close_rank"] == pytest.approx(1.0)
        assert by_code[code_b].factor_values["cs_close_rank"] == pytest.approx(0.5)


def test_unpublished_evidence_excluded_from_historical_observation(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6",
        role="context_filter",
        interpretation="block overextended buys",
    )
    friday = dt.date(2026, 11, 27)
    monday = dt.date(2026, 11, 30)
    unpublished = (
        DbEvidence(
            table="stock_stk_factor_pro",
            field="bias_6",
            value=12.0,
            trade_date=friday,
            published_at=monday,
        ),
    )
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=5, bindings=(binding,))
        tracker = _tracker(store)
        observation = tracker.advance_day(
            friday,
            evidence_by_scope={probation.scope: {CODE: unpublished}},
            actions_by_scope={
                probation.scope: (_action(probation.scope, friday),),
            },
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda _code, _day: None,
        )[0]
        diff = observation.counterfactual_diffs[0]
        assert diff.factor_values["bias_6"] is None
        assert diff.candidate_effect == "aligned"


def test_weighted_score_ranking_agrees_when_bought_symbol_leads(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="macd_hist",
        role="weighted_score",
        interpretation="higher momentum score preferred",
    )
    peer = "000002.SZ"
    day1 = dt.date(2026, 11, 26)
    day2 = dt.date(2026, 11, 27)
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=5, bindings=(binding,))
        tracker = _tracker(store)

        obs_aligned = tracker.advance_day(
            day1,
            evidence_by_scope={
                probation.scope: {
                    CODE: _evidence(day1, macd_hist=2.0),
                    peer: _evidence(day1, macd_hist=1.0),
                }
            },
            actions_by_scope={
                probation.scope: (_action(probation.scope, day1),),
            },
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda _code, _day: None,
        )[0]
        aligned_effects = {d.ts_code: d.candidate_effect for d in obs_aligned.counterfactual_diffs}
        assert aligned_effects == {CODE: "aligned", peer: "aligned"}

        obs_shifted = tracker.advance_day(
            day2,
            evidence_by_scope={
                probation.scope: {
                    CODE: _evidence(day2, macd_hist=1.0),
                    peer: _evidence(day2, macd_hist=2.0),
                }
            },
            actions_by_scope={
                probation.scope: (_action(probation.scope, day2),),
            },
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda _code, _day: None,
        )[0]
        shifted_effects = {d.ts_code: d.candidate_effect for d in obs_shifted.counterfactual_diffs}
        assert shifted_effects == {CODE: "rank_shift", peer: "rank_shift"}


def test_non_trading_dates_do_not_advance_settlement_or_readiness(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6",
        role="context_filter",
        interpretation="block overextended buys",
    )
    friday = dt.date(2026, 11, 27)
    saturday = dt.date(2026, 11, 28)
    monday = dt.date(2026, 11, 30)
    tuesday = dt.date(2026, 12, 1)
    prices = {
        (CODE, friday): 10.0,
        (CODE, monday): 9.7,
        (CODE, tuesday): 9.5,
    }
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=2, bindings=(binding,))
        tracker = _tracker(store, settlement_horizon_days=2)

        tracker.advance_day(
            friday,
            evidence_by_scope={probation.scope: {CODE: _evidence(friday, bias_6=12.0)}},
            actions_by_scope={
                probation.scope: (_action(probation.scope, friday),),
            },
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        # Saturday run is skipped and does not trigger readiness or advance settlement horizon.
        assert (
            tracker.advance_day(
                saturday,
                evidence_by_scope={probation.scope: {CODE: ()}},
                actions_by_scope={probation.scope: ()},
                nav_by_scope={probation.scope: 1.0},
                price_lookup=lambda c, d: prices.get((c, d)),
            )
            == []
        )
        assert store.latest_probation_status(probation.probation_id, as_of=saturday) == "observing"
        assert len(store.list_probation_observations(probation.probation_id)) == 1

        # Monday is only 1 trading day after Friday, so T+2 does not settle yet, while 2-day target is reached.
        tracker.advance_day(
            monday,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 0.99},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert store.list_probation_settlements(probation.probation_id, as_of=monday) == ()
        assert (
            store.latest_probation_status(probation.probation_id, as_of=monday)
            == "ready_for_decision"
        )

        # Separate probation with longer target confirms T+2 settles on Tuesday, not Monday.
        prob2 = _setup(store, target_days=5, bindings=(binding,), probation_id="prob_t2")
        tracker.advance_day(
            friday,
            evidence_by_scope={prob2.scope: {CODE: _evidence(friday, bias_6=12.0)}},
            actions_by_scope={
                prob2.scope: (_action(prob2.scope, friday),),
            },
            nav_by_scope={prob2.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert (
            tracker.advance_day(
                saturday,
                evidence_by_scope={prob2.scope: {CODE: ()}},
                actions_by_scope={prob2.scope: ()},
                nav_by_scope={prob2.scope: 1.0},
                price_lookup=lambda c, d: prices.get((c, d)),
            )
            == []
        )
        tracker.advance_day(
            monday,
            evidence_by_scope={prob2.scope: {CODE: ()}},
            actions_by_scope={prob2.scope: ()},
            nav_by_scope={prob2.scope: 0.99},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert store.list_probation_settlements(prob2.probation_id, as_of=monday) == ()
        tracker.advance_day(
            tuesday,
            evidence_by_scope={prob2.scope: {CODE: ()}},
            actions_by_scope={prob2.scope: ()},
            nav_by_scope={prob2.scope: 0.98},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        stls = store.list_probation_settlements(prob2.probation_id, as_of=tuesday)
        assert len(stls) == 1
        assert stls[0].settled_on == tuesday
        assert stls[0].realized_return_delta == pytest.approx(0.05)


def test_historical_rerun_after_delayed_settlement_does_not_conflict(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6",
        role="context_filter",
        interpretation="block overextended buys",
    )
    friday = dt.date(2026, 11, 27)
    monday = dt.date(2026, 11, 30)
    tuesday = dt.date(2026, 12, 1)
    prices = {
        (CODE, friday): 10.0,
        (CODE, tuesday): 9.4,
    }
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=10, bindings=(binding,))
        tracker = _tracker(store, settlement_horizon_days=1)
        tracker.advance_day(
            friday,
            evidence_by_scope={probation.scope: {CODE: _evidence(friday, bias_6=12.0)}},
            actions_by_scope={
                probation.scope: (_action(probation.scope, friday),),
            },
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        # Monday has missing price -> settlement deferred
        tracker.advance_day(
            monday,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert store.list_probation_settlements(probation.probation_id, as_of=monday) == ()
        # Tuesday settles the Friday diff
        tracker.advance_day(
            tuesday,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        settled = store.list_probation_settlements(probation.probation_id, as_of=tuesday)
        assert len(settled) == 1
        assert settled[0].settled_on == tuesday

        # Rerunning Monday on an as-of replay copy settles Monday without future suppression.
        prices[(CODE, monday)] = 9.0
        with EvolutionStore(tmp_path / "evo_replay.sqlite3") as replay_store:
            store.copy_as_of(replay_store, monday)
            replay_tracker = _tracker(replay_store, settlement_horizon_days=1)
            rerun = replay_tracker.advance_day(
                monday,
                evidence_by_scope={probation.scope: {CODE: ()}},
                actions_by_scope={probation.scope: ()},
                nav_by_scope={probation.scope: 1.0},
                price_lookup=lambda c, d: prices.get((c, d)),
            )
            assert len(rerun) == 1
            replay_settled = replay_store.list_probation_settlements(
                probation.probation_id, as_of=monday
            )
            assert len(replay_settled) == 1
            assert replay_settled[0].settled_on == monday
            assert replay_settled[0].realized_return_delta == pytest.approx(0.10)

        # Attempting to overwrite the live store with a conflicting earlier settlement fails closed.
        with pytest.raises(ValueError, match="settlement conflict"):
            tracker.advance_day(
                monday,
                evidence_by_scope={probation.scope: {CODE: ()}},
                actions_by_scope={probation.scope: ()},
                nav_by_scope={probation.scope: 1.0},
                price_lookup=lambda c, d: prices.get((c, d)),
            )


def test_action_outside_assigned_research_does_not_enter_cross_sectional_panel(tmp_path):
    expression = ExpressionFactorDraft(
        factor_id="cs_close_rank",
        expression="cs_rank(close)",
        financial_hypothesis="cross-sectional relative price strength",
        role="reference",
    )
    assigned = "000001.SZ"
    outside = "000002.SZ"
    day = dt.date(2026, 11, 26)
    outside_intent = ActionIntent(
        action_id=f"act_{day.isoformat()}_{outside}",
        scope=_scope(),
        ts_code=outside,
        as_of=day,
        action="buy",
        reason="outside assigned research",
    )
    outside_check = ActionCheck(
        action_id=outside_intent.action_id,
        strategy_version="1",
        checker_revision="test",
        input_hash="a" * 16,
        rules_hash="b" * 16,
        checked_at=day,
        status="pass",
    )
    outside_action = ActionAudit(
        action=outside_intent,
        check=outside_check,
        recorded_at=dt.datetime.combine(day, dt.time(15, 0), tzinfo=dt.UTC),
    )
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=2, expressions=(expression,))
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                "CREATE TABLE stock_stk_factor_pro (ts_code VARCHAR, trade_date DATE, close DOUBLE)"
            )
            con.executemany(
                "INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?)",
                [(assigned, day, 10.0), (outside, day, 20.0)],
            )
            tracker = _tracker(store)
            observation = tracker.advance_day(
                day,
                evidence_by_scope={probation.scope: {assigned: ()}},
                actions_by_scope={probation.scope: (outside_action,)},
                nav_by_scope={probation.scope: 1.0},
                price_lookup=lambda _code, _day: None,
                duckdb_con=con,
            )[0]
        finally:
            con.close()
        assert observation.evaluated_codes == (assigned,)
        assert len(observation.counterfactual_diffs) == 1
        assert observation.counterfactual_diffs[0].factor_values["cs_close_rank"] == pytest.approx(
            1.0
        )


def test_weighted_score_ranking_handles_negative_and_lower_better_scores(tmp_path):
    macd_binding = StrategyFactorBinding(
        factor_id="macd_hist",
        role="weighted_score",
        interpretation="higher momentum score preferred",
    )
    pe_binding = StrategyFactorBinding(
        factor_id="pe_ttm",
        role="weighted_score",
        interpretation="lower valuation preferred",
    )
    peer = "000002.SZ"
    day1 = dt.date(2026, 11, 26)
    day2 = dt.date(2026, 11, 27)
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        macd_prob = _setup(store, target_days=5, bindings=(macd_binding,), probation_id="prob_macd")
        pe_prob = _setup(store, target_days=5, bindings=(pe_binding,), probation_id="prob_pe")
        tracker = _tracker(store)

        # Negative higher-is-better scores where bought (-1.0) outranks peer (-2.0) -> aligned.
        # Positive lower-is-better scores where bought (10.0) outranks peer (20.0) -> aligned.
        obs_day1 = tracker.advance_day(
            day1,
            evidence_by_scope={
                macd_prob.scope: {
                    CODE: _evidence(day1, macd_hist=-1.0, pe_ttm=10.0),
                    peer: _evidence(day1, macd_hist=-2.0, pe_ttm=20.0),
                }
            },
            actions_by_scope={
                macd_prob.scope: (_action(macd_prob.scope, day1),),
            },
            nav_by_scope={macd_prob.scope: 1.0},
            price_lookup=lambda _code, _day: None,
        )
        by_prob1 = {obs.probation_id: obs for obs in obs_day1}
        assert {
            d.ts_code: d.candidate_effect
            for d in by_prob1[macd_prob.probation_id].counterfactual_diffs
        } == {CODE: "aligned", peer: "aligned"}
        assert {
            d.ts_code: d.candidate_effect
            for d in by_prob1[pe_prob.probation_id].counterfactual_diffs
        } == {CODE: "aligned", peer: "aligned"}

        # Inversions trigger rank_shift for both higher_better and lower_better.
        obs_day2 = tracker.advance_day(
            day2,
            evidence_by_scope={
                macd_prob.scope: {
                    CODE: _evidence(day2, macd_hist=-2.0, pe_ttm=20.0),
                    peer: _evidence(day2, macd_hist=-1.0, pe_ttm=10.0),
                }
            },
            actions_by_scope={
                macd_prob.scope: (_action(macd_prob.scope, day2),),
            },
            nav_by_scope={macd_prob.scope: 1.0},
            price_lookup=lambda _code, _day: None,
        )
        by_prob2 = {obs.probation_id: obs for obs in obs_day2}
        assert {
            d.ts_code: d.candidate_effect
            for d in by_prob2[macd_prob.probation_id].counterfactual_diffs
        } == {CODE: "rank_shift", peer: "rank_shift"}
        assert {
            d.ts_code: d.candidate_effect
            for d in by_prob2[pe_prob.probation_id].counterfactual_diffs
        } == {CODE: "rank_shift", peer: "rank_shift"}


def test_trading_day_accounting_calendar_errors_weekend_history_and_skipped_day_settlement(
    tmp_path,
):
    from stock_desk.evolution.models import ProbationObservation

    binding = StrategyFactorBinding(
        factor_id="bias_6",
        role="context_filter",
        interpretation="block overextended buys",
    )
    friday = dt.date(2026, 11, 27)
    saturday = dt.date(2026, 11, 28)
    monday = dt.date(2026, 11, 30)
    tuesday = dt.date(2026, 12, 1)
    prices = {
        (CODE, friday): 10.0,
        (CODE, tuesday): 9.5,
    }
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        # 1. Missing DuckDB calendar table must raise to the caller and not advance readiness.
        prob_err = _setup(store, target_days=1, bindings=(binding,), probation_id="prob_cal_err")
        empty_con = duckdb.connect(":memory:")
        try:
            tracker = _tracker(store, settlement_horizon_days=2)
            with pytest.raises(duckdb.Error):
                tracker.advance_day(
                    friday,
                    evidence_by_scope={prob_err.scope: {CODE: _evidence(friday, bias_6=12.0)}},
                    actions_by_scope={
                        prob_err.scope: (_action(prob_err.scope, friday),),
                    },
                    nav_by_scope={prob_err.scope: 1.0},
                    price_lookup=lambda c, d: prices.get((c, d)),
                    duckdb_con=empty_con,
                )
            assert store.latest_probation_status(prob_err.probation_id, as_of=friday) == "observing"
        finally:
            empty_con.close()

        # 2. Previously stored Saturday observation must not count toward readiness.
        prob_wknd = _setup(store, target_days=2, bindings=(binding,), probation_id="prob_wknd")
        store.save_probation_observation(
            ProbationObservation(
                observation_id="pobs_legacy_saturday",
                probation_id=prob_wknd.probation_id,
                trade_date=saturday,
                evaluated_codes=(CODE,),
            )
        )
        tracker.advance_day(
            monday,
            evidence_by_scope={prob_wknd.scope: {CODE: ()}},
            actions_by_scope={prob_wknd.scope: ()},
            nav_by_scope={prob_wknd.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert store.latest_probation_status(prob_wknd.probation_id, as_of=monday) == "observing"

        # 3. Skipping Monday's run still settles Friday's T+2 diff on Tuesday via DuckDB calendar.
        prob_skip = _setup(store, target_days=5, bindings=(binding,), probation_id="prob_skip_mon")
        cal_con = duckdb.connect(":memory:")
        try:
            cal_con.execute(
                "CREATE TABLE stock_stk_factor_pro (ts_code VARCHAR, trade_date DATE, close DOUBLE)"
            )
            cal_con.executemany(
                "INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?)",
                [
                    (CODE, friday, 10.0),
                    (CODE, monday, 9.8),
                    (CODE, tuesday, 9.5),
                ],
            )
            tracker.advance_day(
                friday,
                evidence_by_scope={prob_skip.scope: {CODE: _evidence(friday, bias_6=12.0)}},
                actions_by_scope={
                    prob_skip.scope: (_action(prob_skip.scope, friday),),
                },
                nav_by_scope={prob_skip.scope: 1.0},
                price_lookup=lambda c, d: prices.get((c, d)),
                duckdb_con=cal_con,
            )
            # Skip Monday run and advance directly on Tuesday.
            tracker.advance_day(
                tuesday,
                evidence_by_scope={prob_skip.scope: {CODE: ()}},
                actions_by_scope={prob_skip.scope: ()},
                nav_by_scope={prob_skip.scope: 0.99},
                price_lookup=lambda c, d: prices.get((c, d)),
                duckdb_con=cal_con,
            )
            stls = store.list_probation_settlements(prob_skip.probation_id, as_of=tuesday)
            assert len(stls) == 1
            assert stls[0].settled_on == tuesday
            assert stls[0].realized_return_delta == pytest.approx(0.05)
        finally:
            cal_con.close()


def test_degradation_requires_settlements_spanning_three_trading_days(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6", role="context_filter", interpretation="filter"
    )
    codes = ("000001.SZ", "000002.SZ", "000003.SZ")
    day1 = dt.date(2026, 11, 26)
    day2 = dt.date(2026, 11, 27)
    prices = {}
    for code in codes:
        prices[(code, day1)] = 10.0
        prices[(code, day2)] = 10.5

    def _buy(scope: InvestorScope, code: str, day: dt.date) -> ActionAudit:
        intent = ActionIntent(
            action_id=f"act_{day.isoformat()}_{code}",
            scope=scope,
            ts_code=code,
            as_of=day,
            action="buy",
            reason="test buy",
        )
        check = ActionCheck(
            action_id=intent.action_id,
            strategy_version=scope.strategy_version,
            checker_revision="test",
            input_hash="a" * 16,
            rules_hash="b" * 16,
            checked_at=day,
            status="pass",
        )
        return ActionAudit(
            action=intent,
            check=check,
            recorded_at=dt.datetime.combine(day, dt.time(15, 0), tzinfo=dt.UTC),
        )

    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=20, bindings=(binding,))
        tracker = _tracker(
            store,
            settlement_horizon_days=1,
            min_degradation_settlements=3,
            degradation_threshold=-0.02,
        )
        tracker.advance_day(
            day1,
            evidence_by_scope={
                probation.scope: {code: _evidence(day1, bias_6=12.0) for code in codes}
            },
            actions_by_scope={
                probation.scope: tuple(_buy(probation.scope, code, day1) for code in codes)
            },
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        # All 3 negative settlements occur on a single trading day (day2) -> must NOT flag degraded.
        obs2 = tracker.advance_day(
            day2,
            evidence_by_scope={probation.scope: {code: () for code in codes}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )[0]
        assert len(store.list_probation_settlements(probation.probation_id, as_of=day2)) == 3
        assert obs2.degradation_flag is False
        assert store.latest_probation_status(probation.probation_id, as_of=day2) == "observing"


def test_observation_contract_projects_settlements_with_as_of_visibility(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6",
        role="context_filter",
        interpretation="block overextended buys",
    )
    day1 = dt.date(2026, 11, 26)
    day2 = dt.date(2026, 11, 27)
    day3 = dt.date(2026, 11, 30)
    prices = {
        (CODE, day1): 10.0,
        (CODE, day2): 9.8,
        (CODE, day3): 9.6,
    }
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=5, bindings=(binding,))
        tracker = _tracker(store, settlement_horizon_days=2)
        tracker.advance_day(
            day1,
            evidence_by_scope={probation.scope: {CODE: _evidence(day1, bias_6=12.0)}},
            actions_by_scope={
                probation.scope: (_action(probation.scope, day1),),
            },
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        tracker.advance_day(
            day2,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 0.99},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        tracker.advance_day(
            day3,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 0.98},
            price_lookup=lambda c, d: prices.get((c, d)),
        )

        # Point-in-time query before settlement hides settled_on and return deltas.
        before = store.list_probation_observations(probation.probation_id, as_of=day2)
        assert before[0].settled_return_delta is None
        assert before[0].counterfactual_diffs[0].settled_on is None
        assert before[0].counterfactual_diffs[0].realized_return_delta is None

        # Point-in-time query on settlement date projects settled fields onto the observation.
        after = store.list_probation_observations(probation.probation_id, as_of=day3)
        assert after[0].settled_return_delta == pytest.approx(0.04)
        assert after[0].counterfactual_diffs[0].settled_on == day3
        assert after[0].counterfactual_diffs[0].realized_return_delta == pytest.approx(0.04)


def test_missed_settlement_run_prices_at_horizon_date(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6",
        role="context_filter",
        interpretation="block overextended buys",
    )
    friday = dt.date(2026, 11, 27)
    monday = dt.date(2026, 11, 30)
    tuesday = dt.date(2026, 12, 1)
    wednesday = dt.date(2026, 12, 2)
    prices = {
        (CODE, friday): 10.0,
        (CODE, monday): 9.5,
        (CODE, tuesday): 9.0,
        (CODE, wednesday): 11.0,
    }
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE stock_stk_factor_pro (ts_code VARCHAR, trade_date DATE, close DOUBLE)"
        )
        con.executemany(
            "INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?)",
            [
                (CODE, friday, 10.0),
                (CODE, monday, 9.5),
                (CODE, tuesday, 9.0),
                (CODE, wednesday, 11.0),
            ],
        )
        with EvolutionStore(tmp_path / "evo.sqlite3") as store:
            probation = _setup(store, target_days=5, bindings=(binding,))
            tracker = _tracker(store, settlement_horizon_days=2)
            tracker.advance_day(
                friday,
                evidence_by_scope={probation.scope: {CODE: _evidence(friday, bias_6=12.0)}},
                actions_by_scope={
                    probation.scope: (_action(probation.scope, friday),),
                },
                nav_by_scope={probation.scope: 1.0},
                price_lookup=lambda c, d: prices.get((c, d)),
                duckdb_con=con,
            )
            # Skip Monday and Tuesday runs; advance on Wednesday.
            tracker.advance_day(
                wednesday,
                evidence_by_scope={probation.scope: {CODE: ()}},
                actions_by_scope={probation.scope: ()},
                nav_by_scope={probation.scope: 1.0},
                price_lookup=lambda c, d: prices.get((c, d)),
                duckdb_con=con,
            )
            stls = store.list_probation_settlements(probation.probation_id, as_of=wednesday)
            assert len(stls) == 1
            assert stls[0].settled_on == tuesday
            assert stls[0].realized_return_delta == pytest.approx(0.10)
    finally:
        con.close()


def test_store_rejects_prepopulated_observation_settlements_and_strips_legacy_leak(tmp_path):
    from stock_desk.evolution.models import CounterfactualDiff, ProbationObservation

    day1 = dt.date(2026, 11, 26)
    day3 = dt.date(2026, 12, 1)
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=5)
        prepopulated_diff = CounterfactualDiff(
            ts_code=CODE,
            baseline_action="buy",
            candidate_effect="would_block",
            factor_values={"bias_6": 12.0},
            reason="blocked",
            horizon_days=2,
            settled_on=day3,
            realized_return_delta=0.05,
        )
        bad_obs_diff = ProbationObservation(
            observation_id="pobs_bad_diff",
            probation_id=probation.probation_id,
            trade_date=day1,
            evaluated_codes=(CODE,),
            counterfactual_diffs=(prepopulated_diff,),
        )
        with pytest.raises(ValueError, match="pre-populated settlement fields"):
            store.save_probation_observation(bad_obs_diff)

        bad_obs_total = ProbationObservation(
            observation_id="pobs_bad_total",
            probation_id=probation.probation_id,
            trade_date=day1,
            evaluated_codes=(CODE,),
            settled_return_delta=0.05,
        )
        with pytest.raises(ValueError, match="pre-populated settlement fields"):
            store.save_probation_observation(bad_obs_total)

        # Even if a legacy row contains pre-populated settlement fields, as_of query must not leak them.
        legacy_obs = bad_obs_diff.model_copy(update={"settled_return_delta": 0.05})
        store.con.execute(
            "INSERT INTO evolution_probation_observations (id, probation_id, trade_date, payload) "
            "VALUES (?, ?, ?, ?)",
            (
                legacy_obs.observation_id,
                legacy_obs.probation_id,
                legacy_obs.trade_date.isoformat(),
                legacy_obs.model_dump_json(),
            ),
        )
        store.con.commit()
        projected = store.list_probation_observations(probation.probation_id, as_of=day1)
        assert len(projected) == 1
        assert projected[0].settled_return_delta is None
        assert projected[0].counterfactual_diffs[0].settled_on is None
        assert projected[0].counterfactual_diffs[0].realized_return_delta is None


def test_ranking_separates_multiple_versions_of_same_factor_id(tmp_path):
    from stock_desk.factors.models import Factor, FactorContext, FactorObservation, FactorSpec
    from stock_desk.factors.registry import FactorRegistry

    class _StaticFactor(Factor):
        def __init__(self, spec: FactorSpec, values: dict[str, float]) -> None:
            super().__init__(spec)
            self._values = values

        def compute_point(
            self, ctx: FactorContext, ts_code: str, as_of: dt.date
        ) -> FactorObservation:
            return self.make_observation(
                ts_code=ts_code, trade_date=as_of, value=self._values.get(ts_code)
            )

    peer = "000002.SZ"
    day = dt.date(2026, 11, 26)
    reg = FactorRegistry()
    reg.register(
        _StaticFactor(
            FactorSpec(
                factor_id="custom_score",
                version="1",
                name="Custom Score v1",
                category="price_volume",
                direction="higher_better",
                as_of_rule="static",
                description="v1",
            ),
            {CODE: 2.0, peer: 1.0},
        )
    )
    reg.register(
        _StaticFactor(
            FactorSpec(
                factor_id="custom_score",
                version="2",
                name="Custom Score v2",
                category="price_volume",
                direction="higher_better",
                as_of_rule="static",
                description="v2",
            ),
            {CODE: 10.0, peer: 5.0},
        )
    )
    b_v1 = StrategyFactorBinding(
        factor_id="custom_score",
        factor_version="1",
        role="weighted_score",
        interpretation="v1 score",
    )
    b_v2 = StrategyFactorBinding(
        factor_id="custom_score",
        factor_version="2",
        role="weighted_score",
        interpretation="v2 score",
    )
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        prob_a = _setup(store, target_days=5, bindings=(b_v1, b_v2), probation_id="prob_v1_v2")
        prob_b = _setup(store, target_days=5, bindings=(b_v2, b_v1), probation_id="prob_v2_v1")
        tracker = _tracker(store, registry=reg)
        observations = tracker.advance_day(
            day,
            evidence_by_scope={prob_a.scope: {CODE: (), peer: ()}},
            actions_by_scope={
                prob_a.scope: (_action(prob_a.scope, day),),
            },
            nav_by_scope={prob_a.scope: 1.0},
            price_lookup=lambda _c, _d: None,
        )
        by_id = {obs.probation_id: obs for obs in observations}
        for pid in (prob_a.probation_id, prob_b.probation_id):
            diffs = {d.ts_code: d for d in by_id[pid].counterfactual_diffs}
            assert diffs[CODE].candidate_effect == "aligned"
            assert diffs[peer].candidate_effect == "aligned"
            assert diffs[CODE].factor_values == {"custom_score@1": 2.0, "custom_score@2": 10.0}


def test_non_trading_day_settlement_excluded_from_degradation_sum(tmp_path):
    from stock_desk.evolution.models import ProbationSettlement

    binding = StrategyFactorBinding(
        factor_id="bias_6", role="context_filter", interpretation="filter"
    )
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=20, bindings=(binding,))
        # Three valid trading-day settlements totaling +1.5%.
        for src, settled in (
            (dt.date(2026, 11, 25), dt.date(2026, 11, 26)),
            (dt.date(2026, 11, 26), dt.date(2026, 11, 27)),
            (dt.date(2026, 11, 27), dt.date(2026, 11, 30)),
        ):
            store.save_probation_settlement(
                ProbationSettlement(
                    probation_id=probation.probation_id,
                    source_trade_date=src,
                    ts_code=CODE,
                    horizon_days=1,
                    settled_on=settled,
                    realized_return_delta=0.005,
                    note="valid trading-day settlement",
                )
            )
        # A Saturday settlement with -5% must not pollute the degradation sum.
        store.save_probation_settlement(
            ProbationSettlement(
                probation_id=probation.probation_id,
                source_trade_date=dt.date(2026, 11, 25),
                ts_code="000002.SZ",
                horizon_days=1,
                settled_on=dt.date(2026, 11, 28),
                realized_return_delta=-0.05,
                note="saturday settlement",
            )
        )
        tracker = _tracker(
            store,
            settlement_horizon_days=1,
            min_degradation_settlements=3,
            degradation_threshold=-0.02,
        )
        obs = tracker.advance_day(
            dt.date(2026, 12, 1),
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda _c, _d: None,
        )[0]
        assert obs.degradation_flag is False
        assert (
            store.latest_probation_status(probation.probation_id, as_of=dt.date(2026, 12, 1))
            == "observing"
        )


def test_default_calendar_fixture_skips_holiday_and_retries_transient_errors(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    binding = StrategyFactorBinding(
        factor_id="bias_6",
        role="context_filter",
        interpretation="block overextended buys",
    )
    sep29 = dt.date(2026, 9, 29)
    sep30 = dt.date(2026, 9, 30)
    oct01_holiday = dt.date(2026, 10, 1)  # Thursday, Chinese National Day holiday
    oct08 = dt.date(2026, 10, 8)
    oct09 = dt.date(2026, 10, 9)
    prices = {
        (CODE, sep30): 10.0,
        (CODE, oct01_holiday): 9.0,
        (CODE, oct08): 9.5,
        (CODE, oct09): 9.2,
    }
    cal_db = tmp_path / "calendar.duckdb"
    cal_con = duckdb.connect(str(cal_db))
    try:
        cal_con.execute("CREATE TABLE cache_trade_calendar (trade_date DATE PRIMARY KEY)")
        cal_con.executemany(
            "INSERT INTO cache_trade_calendar VALUES (?)",
            [(sep29,), (sep30,), (oct08,), (oct09,)],
        )
    finally:
        cal_con.close()
    monkeypatch.setattr(stock_cache, "DB_PATH", cal_db)
    _load_exchange_calendar.cache_clear()

    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        prob_one_day = _setup(
            store,
            target_days=1,
            bindings=(binding,),
            probation_id="prob_holiday_1d",
            started_on=sep29,
        )
        # Uses default calendar loaded from temporary DuckDB fixture.
        tracker = ProbationTracker(store, settlement_horizon_days=2)

        # Transient DuckDB error must not poison the cache for the same file mtime.
        real_connect = stock_cache.connect
        attempts = {"count": 0}

        def _flaky_connect(*args, **kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise duckdb.IOException("transient lock")
            return real_connect(*args, **kwargs)

        monkeypatch.setattr(stock_cache, "connect", _flaky_connect)
        assert (
            tracker.advance_day(
                sep30,
                evidence_by_scope={prob_one_day.scope: {CODE: _evidence(sep30, bias_6=12.0)}},
                actions_by_scope={prob_one_day.scope: (_action(prob_one_day.scope, sep30),)},
                nav_by_scope={prob_one_day.scope: 1.0},
                price_lookup=lambda c, d: prices.get((c, d)),
            )
            == []
        )
        # Second call with identical file mtime succeeds without clearing cache.
        assert (
            tracker.advance_day(
                oct01_holiday,
                evidence_by_scope={
                    prob_one_day.scope: {CODE: _evidence(oct01_holiday, bias_6=12.0)}
                },
                actions_by_scope={
                    prob_one_day.scope: (_action(prob_one_day.scope, oct01_holiday),),
                },
                nav_by_scope={prob_one_day.scope: 1.0},
                price_lookup=lambda c, d: prices.get((c, d)),
            )
            == []
        )
        assert attempts["count"] == 2
        assert store.list_probation_observations(prob_one_day.probation_id) == ()
        assert (
            store.latest_probation_status(prob_one_day.probation_id, as_of=oct01_holiday)
            == "observing"
        )

        # Settlement horizon skips National Day holidays: Sep 30 -> Oct 8 (T+1) -> Oct 9 (T+2).
        prob_t2 = _setup(
            store,
            target_days=5,
            bindings=(binding,),
            probation_id="prob_holiday_t2",
            started_on=sep29,
        )
        tracker.advance_day(
            sep30,
            evidence_by_scope={prob_t2.scope: {CODE: _evidence(sep30, bias_6=12.0)}},
            actions_by_scope={
                prob_t2.scope: (_action(prob_t2.scope, sep30),),
            },
            nav_by_scope={prob_t2.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        tracker.advance_day(
            oct08,
            evidence_by_scope={prob_t2.scope: {CODE: ()}},
            actions_by_scope={prob_t2.scope: ()},
            nav_by_scope={prob_t2.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert store.list_probation_settlements(prob_t2.probation_id, as_of=oct08) == ()
        tracker.advance_day(
            oct09,
            evidence_by_scope={prob_t2.scope: {CODE: ()}},
            actions_by_scope={prob_t2.scope: ()},
            nav_by_scope={prob_t2.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        stls = store.list_probation_settlements(prob_t2.probation_id, as_of=oct09)
        assert len(stls) == 1
        assert stls[0].settled_on == oct09
        assert stls[0].realized_return_delta == pytest.approx(0.08)

        # Empty authoritative calendar fails closed.
        closed_tracker = ProbationTracker(store, trading_calendar=())
        assert (
            closed_tracker.advance_day(
                oct09,
                evidence_by_scope={prob_t2.scope: {CODE: ()}},
                actions_by_scope={prob_t2.scope: ()},
                nav_by_scope={prob_t2.scope: 1.0},
                price_lookup=lambda c, d: prices.get((c, d)),
            )
            == []
        )


def test_concurrent_close_inside_write_transaction_cannot_be_reopened(tmp_path):
    from contextlib import contextmanager

    db = tmp_path / "evo.sqlite3"
    binding = StrategyFactorBinding(
        factor_id="bias_6", role="context_filter", interpretation="filter"
    )
    day1 = dt.date(2026, 11, 26)
    with EvolutionStore(db) as tracker_store, EvolutionStore(db) as reviewer_store:
        probation = _setup(tracker_store, target_days=1, bindings=(binding,))
        tracker = _tracker(tracker_store)

        # Simulate a reviewer committing `closed` immediately before tracker's BEGIN IMMEDIATE.
        real_transaction = tracker_store.transaction
        closed = False

        @contextmanager
        def _close_before_transaction(*args, **kwargs):
            nonlocal closed
            if not closed:
                closed = True
                reviewer_store.save_probation_event(
                    ProbationStatusEvent(
                        event_id="pev_concurrent_close",
                        probation_id=probation.probation_id,
                        event_date=day1,
                        status="closed",
                        reason="reviewer rejected",
                    )
                )
            with real_transaction(*args, **kwargs):
                yield

        tracker_store.transaction = _close_before_transaction  # type: ignore[method-assign]
        result = tracker.advance_day(
            day1,
            evidence_by_scope={probation.scope: {CODE: _evidence(day1, bias_6=12.0)}},
            actions_by_scope={probation.scope: (_action(probation.scope, day1),)},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda _c, _d: None,
        )
        assert result == []
        assert tracker_store.list_probation_observations(probation.probation_id) == ()
        assert tracker_store.latest_probation_status(probation.probation_id, as_of=day1) == "closed"


def test_ready_for_decision_still_settles_pending_observations(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6", role="context_filter", interpretation="block overextended buys"
    )
    day1 = dt.date(2026, 11, 26)
    day2 = dt.date(2026, 11, 27)
    day3 = dt.date(2026, 11, 30)
    prices = {
        (CODE, day1): 10.0,
        (CODE, day2): 9.5,
        (CODE, day3): 9.0,
    }
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=2, bindings=(binding,))
        tracker = _tracker(store, settlement_horizon_days=1)
        tracker.advance_day(
            day1,
            evidence_by_scope={probation.scope: {CODE: _evidence(day1, bias_6=12.0)}},
            actions_by_scope={probation.scope: (_action(probation.scope, day1),)},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        tracker.advance_day(
            day2,
            evidence_by_scope={probation.scope: {CODE: _evidence(day2, bias_6=12.0)}},
            actions_by_scope={probation.scope: (_action(probation.scope, day2),)},
            nav_by_scope={probation.scope: 0.99},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert (
            store.latest_probation_status(probation.probation_id, as_of=day2)
            == "ready_for_decision"
        )
        stls_day2 = store.list_probation_settlements(probation.probation_id, as_of=day2)
        assert len(stls_day2) == 1
        assert stls_day2[0].source_trade_date == day1

        # Day 3: already ready_for_decision; no new observation is written, but Day 2 settles.
        res_day3 = tracker.advance_day(
            day3,
            evidence_by_scope={probation.scope: {CODE: _evidence(day3, bias_6=12.0)}},
            actions_by_scope={probation.scope: (_action(probation.scope, day3),)},
            nav_by_scope={probation.scope: 0.98},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert res_day3 == []
        assert len(store.list_probation_observations(probation.probation_id)) == 2
        assert (
            store.latest_probation_status(probation.probation_id, as_of=day3)
            == "ready_for_decision"
        )
        stls_day3 = store.list_probation_settlements(probation.probation_id, as_of=day3)
        assert len(stls_day3) == 2
        by_src = {item.source_trade_date: item for item in stls_day3}
        assert by_src[day2].settled_on == day3
        assert by_src[day2].realized_return_delta == pytest.approx((9.5 - 9.0) / 9.5)


def test_late_and_wrong_scope_action_audits_are_ignored(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6", role="context_filter", interpretation="block overextended buys"
    )
    day1 = dt.date(2026, 11, 26)
    day2 = dt.date(2026, 11, 27)
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=5, bindings=(binding,))
        late_audit = _action(probation.scope, day1).model_copy(
            update={"recorded_at": dt.datetime.combine(day2, dt.time(9, 30), tzinfo=dt.UTC)}
        )
        wrong_scope_audit = _action(_scope("buffett"), day1)
        tracker = _tracker(store)
        obs = tracker.advance_day(
            day1,
            evidence_by_scope={probation.scope: {CODE: _evidence(day1, bias_6=12.0)}},
            actions_by_scope={probation.scope: (late_audit, wrong_scope_audit)},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda _c, _d: None,
        )[0]
        assert obs.counterfactual_diffs[0].baseline_action == "none"
        assert obs.counterfactual_diffs[0].candidate_effect == "aligned"


def test_same_day_retry_skips_factor_recomputation_and_still_settles(tmp_path):
    from stock_desk.factors.models import Factor, FactorContext, FactorObservation, FactorSpec
    from stock_desk.factors.registry import FactorRegistry

    calls = {"count": 0}

    class _CountingFactor(Factor):
        def compute_point(
            self, ctx: FactorContext, ts_code: str, as_of: dt.date
        ) -> FactorObservation:
            calls["count"] += 1
            return self.make_observation(ts_code=ts_code, trade_date=as_of, value=12.0)

    spec = FactorSpec(
        factor_id="counting_filter",
        version="1",
        name="Counting Filter",
        category="price_volume",
        unit="zscore",
        direction="lower_better",
        as_of_rule="static",
        description="test",
    )
    reg = FactorRegistry()
    reg.register(_CountingFactor(spec))
    binding = StrategyFactorBinding(
        factor_id="counting_filter",
        factor_version="1",
        role="context_filter",
        interpretation="filter",
    )
    day1 = dt.date(2026, 11, 26)
    day2 = dt.date(2026, 11, 27)
    prices: dict[tuple[str, dt.date], float] = {(CODE, day1): 10.0}
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=5, bindings=(binding,))
        tracker = _tracker(store, settlement_horizon_days=1, registry=reg)
        tracker.advance_day(
            day1,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: (_action(probation.scope, day1),)},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        # Day 2 initial run: price missing -> settlement deferred.
        tracker.advance_day(
            day2,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert calls["count"] == 2
        assert store.list_probation_settlements(probation.probation_id, as_of=day2) == ()

        # Day 2 retry after price arrives: skips factor recomputation and settles Day 1.
        prices[(CODE, day2)] = 9.5
        tracker.advance_day(
            day2,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert calls["count"] == 2
        stls = store.list_probation_settlements(probation.probation_id, as_of=day2)
        assert len(stls) == 1
        assert stls[0].settled_on == day2
        assert stls[0].realized_return_delta == pytest.approx(0.05)


def test_direction_alone_does_not_block_or_highlight_generic_filters(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="pe_ttm",
        role="context_filter",
        interpretation="valuation filter without explicit threshold",
    )
    peer = "000002.SZ"
    day = dt.date(2026, 11, 26)
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=5, bindings=(binding,))
        tracker = _tracker(store)
        obs = tracker.advance_day(
            day,
            evidence_by_scope={
                probation.scope: {
                    CODE: _evidence(day, pe_ttm=15.0),
                    peer: _evidence(day, pe_ttm=12.0),
                }
            },
            actions_by_scope={probation.scope: (_action(probation.scope, day),)},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda _c, _d: None,
        )[0]
        effects = {d.ts_code: d.candidate_effect for d in obs.counterfactual_diffs}
        assert effects == {CODE: "aligned", peer: "aligned"}


def test_save_probation_and_tracker_reject_future_linked_factor_definitions(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6",
        role="context_filter",
        interpretation="block overextended buys",
    )
    future_day = dt.date(2026, 12, 2)
    replay_day = dt.date(2026, 11, 26)
    scope = _scope()
    window = PerformanceWindow(
        start_date=dt.date(2026, 10, 1),
        end_date=dt.date(2026, 11, 20),
        intervals=2,
        total_return=-0.05,
        source_refs=("nav:1", "nav:2", "nav:3"),
    )
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        hyp = store.save_hypothesis(
            EvolutionHypothesis(
                hypothesis_id="hyp_future",
                request_id="req_future",
                scope=scope,
                created_on=future_day,
                kind="factor_screen",
                summary="future hypothesis",
                rationale="future rationale",
                source_window=window,
                candidate_factors=(binding,),
            )
        )
        exp = store.save_experiment(
            EvolutionExperiment(
                experiment_id="exp_future",
                hypothesis_id=hyp.hypothesis_id,
                request_id=hyp.request_id,
                scope=scope,
                evaluated_on=future_day,
                train_start=dt.date(2026, 8, 1),
                train_end=dt.date(2026, 9, 30),
                oos_start=dt.date(2026, 10, 1),
                oos_end=dt.date(2026, 11, 20),
                verdict="pass",
                summary="passed",
            )
        )
        bad_prob = ProbationRecord(
            probation_id="prob_backdated",
            experiment_id=exp.experiment_id,
            hypothesis_id=hyp.hypothesis_id,
            advisory_id="adv_future",
            request_id=hyp.request_id,
            scope=scope,
            started_on=DAY0,
            target_trading_days=5,
        )
        with pytest.raises(ValueError, match="precedes experiment evaluated_on"):
            store.save_probation(bad_prob)

        # Even if a legacy row bypassed save_probation, tracker gates lookups by as_of.
        store.con.execute(
            "INSERT INTO evolution_probations "
            "(id, experiment_id, request_id, investor, account, version, started_on, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                bad_prob.probation_id,
                bad_prob.experiment_id,
                bad_prob.request_id,
                bad_prob.scope.investor,
                bad_prob.scope.account_id,
                bad_prob.scope.strategy_version,
                bad_prob.started_on.isoformat(),
                bad_prob.model_dump_json(),
            ),
        )
        store.con.commit()
        store.save_probation_event(
            ProbationStatusEvent(
                event_id="ev_backdated",
                probation_id=bad_prob.probation_id,
                event_date=DAY0,
                status="observing",
                reason="legacy row",
            )
        )
        tracker = _tracker(store)
        obs = tracker.advance_day(
            replay_day,
            evidence_by_scope={scope: {CODE: _evidence(replay_day, bias_6=12.0)}},
            actions_by_scope={
                scope: (_action(scope, replay_day),),
            },
            nav_by_scope={scope: 1.0},
            price_lookup=lambda _c, _d: None,
        )[0]
        assert obs.counterfactual_diffs[0].candidate_effect == "aligned"
        assert any("missing" in note for note in obs.notes)


def test_enrollment_date_is_not_counted_as_forward_observation(tmp_path):
    binding = StrategyFactorBinding(
        factor_id="bias_6", role="context_filter", interpretation="filter"
    )
    with EvolutionStore(tmp_path / "evo.sqlite3") as store:
        probation = _setup(store, target_days=1, bindings=(binding,), started_on=DAY0)
        tracker = _tracker(store)
        same_day = tracker.advance_day(
            DAY0,
            evidence_by_scope={probation.scope: {CODE: _evidence(DAY0, bias_6=12.0)}},
            actions_by_scope={
                probation.scope: (_action(probation.scope, DAY0),),
            },
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda _c, _d: None,
        )
        assert same_day == []
        assert store.list_probation_observations(probation.probation_id) == ()
        assert store.latest_probation_status(probation.probation_id, as_of=DAY0) == "observing"
