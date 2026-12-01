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
from stock_desk.evolution.probation import ProbationTracker
from stock_desk.evolution.store import EvolutionStore
from stock_desk.factors.builtin import DEFAULT_REGISTRY
from stock_desk.factors.models import StrategyFactorBinding
from stock_desk.investor.models import ActionAudit, ActionCheck, ActionIntent, InvestorScope
from stock_desk.router.models import PerformanceWindow

DAY0 = dt.date(2026, 11, 25)
CODE = "000001.SZ"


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
    window = PerformanceWindow(
        start_date=dt.date(2026, 10, 1),
        end_date=dt.date(2026, 11, 20),
        intervals=2,
        total_return=-0.05,
        source_refs=("nav:1", "nav:2", "nav:3"),
    )
    hypothesis = EvolutionHypothesis(
        hypothesis_id=f"hyp_{probation_id}",
        request_id=f"req_{probation_id}",
        scope=scope,
        created_on=DAY0,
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
        evaluated_on=DAY0,
        train_start=dt.date(2026, 8, 1),
        train_end=dt.date(2026, 9, 30),
        oos_start=dt.date(2026, 10, 1),
        oos_end=dt.date(2026, 11, 20),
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
        created_on=DAY0,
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
        tracker = ProbationTracker(store, settlement_horizon_days=2)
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
        tracker = ProbationTracker(store, settlement_horizon_days=2)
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
        tracker = ProbationTracker(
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
        tracker = ProbationTracker(store)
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
        tracker = ProbationTracker(store)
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
        tracker = ProbationTracker(store, settlement_horizon_days=1)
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
            tracker = ProbationTracker(store)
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
        tracker = ProbationTracker(store)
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
        tracker = ProbationTracker(store)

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
        tracker = ProbationTracker(store, settlement_horizon_days=2)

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
        tracker = ProbationTracker(store, settlement_horizon_days=1)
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

        # Rerunning Monday after prices are backfilled must not raise settlement conflict
        prices[(CODE, monday)] = 9.8
        rerun = tracker.advance_day(
            monday,
            evidence_by_scope={probation.scope: {CODE: ()}},
            actions_by_scope={probation.scope: ()},
            nav_by_scope={probation.scope: 1.0},
            price_lookup=lambda c, d: prices.get((c, d)),
        )
        assert len(rerun) == 1
        all_settled = store.list_probation_settlements(probation.probation_id)
        assert len(all_settled) == 1
        assert all_settled[0].settled_on == tuesday
