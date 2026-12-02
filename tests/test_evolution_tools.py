"""Tests for host-locked evolution windows and probation decisions."""

from __future__ import annotations

import datetime as dt
import sqlite3
from types import SimpleNamespace

import duckdb
import polars as pl
import pytest
from pydantic import ValidationError
from test_evolution import _sample_request, _synthetic_panels

from stock_desk.evolution.models import (
    BacktestComparison,
    EvolutionGate,
    ExpressionFactorDraft,
    FactorExplanation,
    ProbationRecord,
    ProbationStatusEvent,
)
from stock_desk.evolution.service import EvolutionService
from stock_desk.evolution.splits import EvolutionSplit, load_price_panel, resolve_three_way_split
from stock_desk.evolution.store import EvolutionStore
from stock_desk.factors.builtin import DEFAULT_REGISTRY
from stock_desk.factors.models import FactorContext, StrategyFactorBinding
from stock_desk.roles.loader import load_roles
from stock_desk.tools.evolution_tools import evolution_tools


def _make_duckdb(
    path,
    *,
    n_days: int = 100,
    symbols: tuple[str, ...] = tuple(f"00000{i}.SZ" for i in range(1, 7)),
) -> tuple[duckdb.DuckDBPyConnection, list[dt.date]]:
    con = duckdb.connect(str(path))
    con.execute(
        """
        CREATE TABLE stock_stk_factor_pro (
            ts_code VARCHAR,
            trade_date DATE,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            close_qfq DOUBLE,
            vol DOUBLE,
            amount DOUBLE,
            pct_chg DOUBLE,
            turnover_rate DOUBLE,
            bias1_qfq DOUBLE,
            rsi_qfq_6 DOUBLE
        )
        """
    )
    start = dt.date(2026, 7, 1)
    dates = [start + dt.timedelta(days=offset) for offset in range(n_days)]
    rows = []
    for index, code in enumerate(symbols, start=1):
        price = 10.0
        for day in dates:
            rows.append(
                (
                    code,
                    day,
                    price,
                    price * 1.01,
                    price * 0.99,
                    price,
                    price * 2,
                    1000.0 * index,
                    10000.0 * index,
                    0.4 * index,
                    2.0 + 0.5 * index,
                    float(index),
                    40.0 + 5.0 * index,
                )
            )
            price *= 1.0 + 0.004 * index
    con.executemany(
        "INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
    )
    return con, dates


def test_resolve_three_way_split_non_overlapping_and_locked_universe(tmp_path):
    con, dates = _make_duckdb(tmp_path / "splits.duckdb", n_days=10)
    with con:
        as_of = dates[-2]
        con.execute(
            "INSERT INTO stock_stk_factor_pro (ts_code, trade_date, close_qfq) VALUES "
            "('000000.SZ', ?, 10), ('000000.SZ', ?, NULL)",
            [dates[-1], as_of],
        )
        window = _sample_request().window
        split_args = {
            "as_of": as_of,
            "window": window,
            "train_days": 3,
            "val_days": 2,
            "min_holdout_days": 1,
            "max_universe": 2,
        }
        split = resolve_three_way_split(
            con,
            pool_codes=(" 000003.SZ ", "", "000003.SZ", " 000002.SZ", "000001.SZ"),
            **split_args,
        )
        assert split is not None
        assert (
            split.train_start
            <= split.train_end
            < split.val_start
            <= split.val_end
            < split.holdout_start
            <= split.holdout_end
            <= as_of
        )
        assert (split.train_start, split.train_end) == (dates[2], dates[4])
        assert (split.val_start, split.val_end) == (dates[5], dates[6])
        assert (split.holdout_start, split.holdout_end) == (dates[7], dates[8])
        assert split.all_dates == tuple(dates[2:9])
        assert split.universe == ("000003.SZ", "000002.SZ")

        fallback = resolve_three_way_split(con, **split_args)
        assert fallback is not None
        assert fallback.universe == ("000001.SZ", "000002.SZ")
        assert resolve_three_way_split(con, pool_codes=(" ",), **split_args) is None
        assert resolve_three_way_split(con, **(split_args | {"as_of": dates[5]})) is None
        for size in ("train_days", "val_days", "min_holdout_days", "max_universe"):
            with pytest.raises(ValueError, match=size):
                resolve_three_way_split(con, **(split_args | {size: 0}))
        for bad_intervals in (None, 0, -2, True, "10"):
            with pytest.raises(ValueError, match="window.intervals"):
                resolve_three_way_split(
                    con, **(split_args | {"window": SimpleNamespace(intervals=bad_intervals)})
                )

        schema = {"ts_code": pl.Utf8, "trade_date": pl.Date, "close": pl.Float64}
        panel = load_price_panel(con, split.holdout_start, split.holdout_end, split.universe)
        assert panel.schema == schema
        assert panel.select("trade_date", "ts_code").rows() == [
            (day, code) for day in dates[7:9] for code in sorted(split.universe)
        ]
        assert panel["close"][0] == pytest.approx(20 * (1.008**7))
        empty = load_price_panel(con, split.train_start, split.holdout_end, ())
        assert empty.schema == schema
        assert empty.is_empty()


def test_evolution_split_model_validates_dates_and_universe():
    days = tuple(dt.date(2026, 7, day) for day in range(1, 7))
    base = {
        "train_start": days[0],
        "train_end": days[1],
        "val_start": days[2],
        "val_end": days[3],
        "holdout_start": days[4],
        "holdout_end": days[5],
        "all_dates": days,
        "universe": ("000001.SZ",),
    }
    assert EvolutionSplit(**base).universe == ("000001.SZ",)

    # Unordered or duplicate all_dates
    with pytest.raises(ValidationError, match="ordered and unique"):
        EvolutionSplit(
            **(base | {"all_dates": (days[0], days[2], days[1], days[3], days[4], days[5])})
        )
    with pytest.raises(ValidationError, match="ordered and unique"):
        EvolutionSplit(
            **(
                base
                | {"all_dates": (days[0], days[0], days[1], days[2], days[3], days[4], days[5])}
            )
        )

    # Unrelated dates / mismatched endpoints / missing interior endpoint / gap dates
    with pytest.raises(ValidationError, match="endpoints must match"):
        EvolutionSplit(**(base | {"all_dates": (dt.date(2026, 6, 30), *days)}))
    with pytest.raises(ValidationError, match="present in all_dates"):
        EvolutionSplit(**(base | {"all_dates": (days[0], days[1], days[2], days[4], days[5])}))
    with pytest.raises(ValidationError, match="outside the split windows"):
        EvolutionSplit(
            **(
                base
                | {
                    "val_start": days[3],
                    "val_end": days[3],
                    "all_dates": days,
                }
            )
        )

    # Blank / whitespace-only universe entry
    with pytest.raises(ValidationError):
        EvolutionSplit(**(base | {"universe": ("   ",)}))


@pytest.fixture
def evolution_evaluation(tmp_path):
    start = dt.date(2026, 11, 1)
    evaluated_on = dt.date(2026, 11, 20)
    factor_id = "dist_ma5_pct"
    factor_panel, price_panel = _synthetic_panels(start=start, days=18, factor_id=factor_id)
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        service = EvolutionService(store)
        hypothesis = service.propose_from_review(
            _sample_request(),
            created_on=evaluated_on,
            kind="factor_binding_change",
            summary="Evaluate the forward effect of distance from the 5-day average.",
            candidate_factors=(
                StrategyFactorBinding(
                    factor_id=factor_id,
                    factor_version="1",
                    role="weighted_score",
                    interpretation="Test the out-of-sample ranking.",
                ),
            ),
        )
        evaluation_args = {
            "hypothesis_id": hypothesis.hypothesis_id,
            "evaluated_on": evaluated_on,
            "train_start": start,
            "train_end": dt.date(2026, 11, 10),
            "oos_start": dt.date(2026, 11, 11),
            "oos_end": dt.date(2026, 11, 18),
            "price_panel": price_panel,
            "factor_panel": factor_panel,
            "horizons": (1,),
            "gate": EvolutionGate(primary_horizon_days=1),
        }
        yield service, evaluation_args


def test_evaluate_hypothesis_persists_stage_and_lineage_in_experiment_identity(
    evolution_evaluation,
):
    service, evaluation_args = evolution_evaluation
    explore = service.evaluate_hypothesis(**evaluation_args, stage="explore")
    draft = ExpressionFactorDraft(
        factor_id="price_mean_ratio",
        expression="close_qfq / Ts_Mean(close_qfq, 5)",
        financial_hypothesis="Relative prices capture short-term momentum.",
    )
    metadata = {
        "stage": "holdout",
        "iteration": 2,
        "parent_experiment_id": explore.experiment_id,
        "expression_specs": [draft],
    }
    experiment = service.evaluate_hypothesis(**evaluation_args, **metadata)

    assert experiment.stage == "holdout"
    assert experiment.iteration == 2
    assert experiment.parent_experiment_id == explore.experiment_id
    assert experiment.expression_specs == (draft,)
    assert explore.stage == "explore"
    assert service.store.get_experiment(experiment.experiment_id) == experiment
    assert service.evaluate_hypothesis(**evaluation_args, **metadata) == experiment
    experiment_ids = {experiment.experiment_id}
    for field, value in (
        ("stage", "explore"),
        ("iteration", 1),
        ("parent_experiment_id", None),
        ("expression_specs", (draft.model_copy(update={"expression": "close_qfq"}),)),
        (
            "backtest_comparison",
            BacktestComparison(baseline_total_return=0.05, candidate_total_return=0.08),
        ),
    ):
        variant = service.evaluate_hypothesis(**evaluation_args, **(metadata | {field: value}))
        experiment_ids.add(variant.experiment_id)
    second_bt = service.evaluate_hypothesis(
        **evaluation_args,
        **(
            metadata
            | {
                "backtest_comparison": BacktestComparison(
                    baseline_total_return=0.05, candidate_total_return=0.09
                )
            }
        ),
    )
    experiment_ids.add(second_bt.experiment_id)
    assert len(experiment_ids) == 7


def test_decide_promotion_auto_closes_active_probation(evolution_evaluation):
    service, evaluation_args = evolution_evaluation
    store = service.store
    experiment = service.evaluate_hypothesis(**evaluation_args, stage="holdout", iteration=2)
    probation = ProbationRecord(
        probation_id="probation_1",
        experiment_id=experiment.experiment_id,
        hypothesis_id=experiment.hypothesis_id,
        advisory_id="advisory_1",
        request_id=experiment.request_id,
        scope=experiment.scope,
        started_on=experiment.evaluated_on,
        target_trading_days=10,
    )
    store.save_probation(probation)
    store.save_probation_event(
        ProbationStatusEvent(
            event_id="observing_1",
            probation_id=probation.probation_id,
            event_date=probation.started_on,
            status="observing",
            reason="Start the forward observation.",
        )
    )
    store.save_probation_event(
        ProbationStatusEvent(
            event_id="ready_1",
            probation_id=probation.probation_id,
            event_date=dt.date(2026, 11, 21),
            status="ready_for_decision",
            reason="Probation window completed.",
        )
    )
    decided_on = dt.date(2026, 11, 22)
    decision_args = {
        "decided_on": decided_on,
        "reviewer": "independent-reviewer",
        "action": "approve",
        "rationale": "The candidate passed the holdout review.",
        "new_strategy_version": "2",
    }

    with pytest.raises(ValueError, match="latest probation status event date"):
        service.decide_promotion(
            experiment.experiment_id,
            **(decision_args | {"decided_on": probation.started_on}),
        )
    assert store.list_approvals(experiment_id=experiment.experiment_id) == ()
    assert store.latest_probation_status(probation.probation_id) == "ready_for_decision"

    store.con.execute(
        """
        CREATE TEMP TRIGGER fail_probation_close BEFORE INSERT ON evolution_probation_events
        WHEN NEW.status = 'closed' BEGIN
            SELECT RAISE(ABORT, 'test close failure');
        END
        """
    )
    with pytest.raises(sqlite3.IntegrityError, match="test close failure"):
        service.decide_promotion(experiment.experiment_id, **decision_args)
    assert store.list_approvals(experiment_id=experiment.experiment_id) == ()
    assert store.latest_probation_status(probation.probation_id) == "ready_for_decision"
    store.con.execute("DROP TRIGGER fail_probation_close")

    decision = service.decide_promotion(experiment.experiment_id, **decision_args)
    assert store.list_approvals(experiment_id=experiment.experiment_id) == (decision,)
    assert store.latest_probation_status(probation.probation_id, as_of=decided_on) == "closed"
    assert store.latest_probation_status(probation.probation_id, as_of=dt.date(2026, 11, 21)) == (
        "ready_for_decision"
    )
    events = store.list_probation_events(probation.probation_id)
    assert events[-1].decision_id == decision.decision_id
    assert events[-1].reason == f"closed by {decision.action}: {decision.rationale}"

    assert service.decide_promotion(experiment.experiment_id, **decision_args) == decision
    later_decision = service.decide_promotion(
        experiment.experiment_id, **(decision_args | {"decided_on": dt.date(2026, 11, 23)})
    )
    assert later_decision.decision_id != decision.decision_id
    assert store.list_probation_events(probation.probation_id) == events

    # Decision earlier than probation.started_on is also rejected
    delayed_exp = service.evaluate_hypothesis(**evaluation_args, stage="holdout", iteration=3)
    store.save_probation(
        ProbationRecord(
            probation_id="probation_delayed",
            experiment_id=delayed_exp.experiment_id,
            hypothesis_id=delayed_exp.hypothesis_id,
            advisory_id="advisory_delayed",
            request_id=delayed_exp.request_id,
            scope=delayed_exp.scope,
            started_on=dt.date(2026, 11, 25),
            target_trading_days=10,
        )
    )
    with pytest.raises(ValueError, match="probation start date"):
        service.decide_promotion(
            delayed_exp.experiment_id,
            **(decision_args | {"decided_on": dt.date(2026, 11, 24)}),
        )
    assert store.list_approvals(experiment_id=delayed_exp.experiment_id) == ()

    untracked = service.evaluate_hypothesis(**evaluation_args)
    untracked_decision = service.decide_promotion(untracked.experiment_id, **decision_args)
    assert store.list_approvals(experiment_id=untracked.experiment_id) == (untracked_decision,)
    assert store.get_probation_by_experiment(untracked.experiment_id) is None


@pytest.fixture
def evolution_tool_session(tmp_path):
    from stock_desk.tools.evolution_tools import EvolutionToolSession

    con, dates = _make_duckdb(tmp_path / "prices.duckdb", n_days=130)
    selected_dates = tuple(dates[-9:])
    split = EvolutionSplit(
        train_start=selected_dates[0],
        train_end=selected_dates[2],
        val_start=selected_dates[3],
        val_end=selected_dates[5],
        holdout_start=selected_dates[6],
        holdout_end=selected_dates[8],
        all_dates=selected_dates,
        universe=tuple(f"00000{i}.SZ" for i in range(1, 7)),
    )
    request = _sample_request()
    gate = EvolutionGate(
        min_sample_dates=1,
        min_coverage_ratio=0.0,
        min_abs_oos_ic=0.0,
        primary_horizon_days=1,
    )
    store = EvolutionStore(tmp_path / "evolution.sqlite3")
    session = EvolutionToolSession(
        request=request,
        as_of=dates[-1],
        split=split,
        evolution_store=store,
        duckdb_con=con,
        current_factors=(
            StrategyFactorBinding(
                factor_id="bias_6",
                factor_version="1",
                role="weighted_score",
                interpretation="Current baseline factor.",
            ),
        ),
        gate=gate,
        price_panel=load_price_panel(con, split.train_start, split.holdout_end, split.universe),
        factor_context=FactorContext(con=con),
    )
    yield session
    store.con.close()
    con.close()


def test_factor_researcher_role_loads():
    roles = load_roles()
    assert "factor_researcher" in roles
    assert roles["factor_researcher"].kind == "evolution"
    assert roles["factor_researcher"].soul.strip()
    assert roles["factor_researcher"].skill.strip()


def test_evolution_tools_budget_holdout_lock_and_probation_enrollment(
    evolution_tool_session,
):
    session = evolution_tool_session
    tools = evolution_tools(session)
    assert tuple(tool.__name__ for tool in tools) == (
        "review_context",
        "list_available_factors",
        "run_explore_experiment",
        "submit_for_holdout",
        "record_no_viable_candidate",
    )

    tool_map = {tool.__name__: tool for tool in tools}
    context = tool_map["review_context"]()
    assert {
        "request_id",
        "scope",
        "proposal",
        "current_factors",
        "train_start",
        "train_end",
        "val_start",
        "val_end",
        "universe_size",
        "prior_experiments",
    } <= set(context)
    assert "holdout_start" not in context
    assert "holdout_end" not in context
    assert session.split.holdout_start.isoformat() not in str(context)
    assert session.split.holdout_end.isoformat() not in str(context)

    available = tool_map["list_available_factors"]()
    assert "bias_6" in {spec["factor_id"] for spec in available["built_in_factors"]}
    assert "close" in available["expression_columns"]
    assert available["expression_column_suffixes"] == ["_qfq", "_bfq"]
    assert "_qfq" in available["expression_column_suffix_note"]
    assert "_bfq" in available["expression_column_suffix_note"]
    assert "Delay" in available["expression_operators"]

    original_ids = {spec.qualified_id for spec in DEFAULT_REGISTRY.list_specs()}
    first = tool_map["run_explore_experiment"](
        kind="factor_binding_change",
        summary="Test six-day bias as a ranking signal.",
        rationale="The proposal asks whether short-term deviation predicts returns.",
        candidate_factors=(
            StrategyFactorBinding(
                factor_id="bias_6",
                factor_version="1",
                role="weighted_score",
                interpretation="Evaluate short-term price deviation.",
            ),
        ),
    )
    second = tool_map["run_explore_experiment"](
        kind="factor_screen",
        summary="Compare a smoothed price ratio.",
        rationale="A smoothed price ratio may capture trend persistence.",
        expressions=(
            ExpressionFactorDraft(
                factor_id="candidate_price_mean_ratio",
                expression="close_qfq / Ts_Mean(close_qfq, 5)",
                financial_hypothesis="Trend persistence may continue over short horizons.",
            ),
        ),
        parent_experiment_id=first["experiment_id"],
    )
    assert first["stage"] == "explore"
    assert first["iteration"] == 1
    assert second["iteration"] == 2
    assert second["parent_experiment_id"] == first["experiment_id"]
    assert {spec.qualified_id for spec in DEFAULT_REGISTRY.list_specs()} == original_ids

    result = tool_map["submit_for_holdout"](
        experiment_id=second["experiment_id"],
        factor_explanations=(
            FactorExplanation(
                factor_id="candidate_price_mean_ratio",
                factor_version="1",
                economic_rationale="Short-term trend persistence can support continuation.",
                suitable_regime="Directional momentum phases.",
                invalidation_conditions=("Range-bound mean reversion can reverse the signal.",),
            ),
        ),
        style_fit_note="This is a short-term sentiment-style candidate.",
        summary="The locked-period result is ready for forward observation.",
    )
    assert result["holdout_verdict"] == "pass"
    holdout = session.evolution_store.get_experiment(result["experiment_id"])
    assert holdout.expression_specs[0].factor_id == "candidate_price_mean_ratio"
    assert result["attempt_stats"] == {
        "schema_version": 1,
        "total_experiments": 3,
        "val_passed": sum(
            experiment.verdict == "pass"
            for experiment in session.evolution_store.list_experiments(
                request_id=session.request.request_id, stage="explore"
            )
        ),
        "holdout_passed": 1,
    }
    probation = session.evolution_store.get_probation(result["probation_id"])
    assert probation.target_trading_days == 10
    events = session.evolution_store.list_probation_events(probation.probation_id)
    assert len(events) == 1
    assert events[0].status == "observing"

    with pytest.raises(ValueError, match="holdout already submitted"):
        tool_map["submit_for_holdout"](
            experiment_id=first["experiment_id"],
            factor_explanations=(),
            style_fit_note="duplicate",
        )
    with pytest.raises(ValueError, match="terminal"):
        tool_map["run_explore_experiment"](
            kind="factor_screen",
            summary="Late exploration.",
            rationale="This should be blocked after holdout.",
            candidate_factors=session.current_factors,
        )
    with pytest.raises(ValueError, match="terminal"):
        tool_map["record_no_viable_candidate"](
            style_fit_note="Late rejection.", summary="This should be blocked."
        )


def test_evolution_tools_enforce_experiment_and_round_budgets(evolution_tool_session):
    session = evolution_tool_session
    session.max_experiments = 1
    tools = {tool.__name__: tool for tool in evolution_tools(session)}
    first = tools["run_explore_experiment"](
        kind="factor_screen",
        summary="First bounded experiment.",
        rationale="Check a built-in factor.",
        candidate_factors=session.current_factors,
    )
    with pytest.raises(ValueError, match="max_experiments"):
        tools["run_explore_experiment"](
            kind="factor_screen",
            summary="Exceeds experiment budget.",
            rationale="This should be blocked.",
            candidate_factors=session.current_factors,
        )

    session.max_experiments = 6
    session.max_rounds = 1
    with pytest.raises(ValueError, match="max_rounds"):
        tools["run_explore_experiment"](
            kind="factor_screen",
            summary="Exceeds round budget.",
            rationale="The parent is already round one.",
            candidate_factors=session.current_factors,
            parent_experiment_id=first["experiment_id"],
        )


def test_record_no_viable_candidate_saves_rejection_and_terminal_lock(evolution_tool_session):
    session = evolution_tool_session
    tools = {tool.__name__: tool for tool in evolution_tools(session)}
    tools["run_explore_experiment"](
        kind="factor_screen",
        summary="A validation attempt.",
        rationale="Check the baseline factor.",
        candidate_factors=session.current_factors,
    )
    result = tools["record_no_viable_candidate"](
        style_fit_note="No candidate fits this investor style.",
        summary="The bounded search found no viable factor candidate.",
    )
    advisory = session.evolution_store.list_advisories(request_id=session.request.request_id)[0]
    assert advisory.advisory_id == result["advisory_id"]
    assert advisory.recommended_action == "reject"
    assert advisory.attempt_stats.total_experiments == 1
    assert advisory.attempt_stats.holdout_passed == 0
    with pytest.raises(ValueError, match="terminal"):
        tools["record_no_viable_candidate"](
            style_fit_note="Duplicate.", summary="This is another terminal decision."
        )
    with pytest.raises(ValueError, match="terminal"):
        tools["run_explore_experiment"](
            kind="factor_screen",
            summary="Late exploration.",
            rationale="The no-viable decision is terminal.",
            candidate_factors=session.current_factors,
        )


def test_failed_holdout_advisory_does_not_enroll_probation(evolution_tool_session):
    session = evolution_tool_session
    session.gate = EvolutionGate(
        min_sample_dates=1,
        min_coverage_ratio=0.0,
        min_abs_oos_ic=2.0,
        primary_horizon_days=1,
    )
    tools = {tool.__name__: tool for tool in evolution_tools(session)}
    explore = tools["run_explore_experiment"](
        kind="factor_screen",
        summary="Explore a factor under strict validation.",
        rationale="The configured gate requires exceptionally high IC.",
        candidate_factors=session.current_factors,
    )
    result = tools["submit_for_holdout"](
        experiment_id=explore["experiment_id"],
        factor_explanations=(),
        style_fit_note="The factor does not clear the configured gate.",
        recommended_action="observe",
        summary="Do not advance this candidate.",
    )
    assert result["holdout_verdict"] != "pass"
    assert result["probation_id"] is None
    advisory = session.evolution_store.list_advisories(request_id=session.request.request_id)[0]
    assert advisory.recommended_action == "reject"
    assert session.evolution_store.list_probations(request_id=session.request.request_id) == ()


def test_factor_researcher_compiles_with_harness(evolution_tool_session):
    import threading

    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    from stock_desk.harness.factory import CallBudget, compile_role

    class _DummyModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    role = load_roles()["factor_researcher"]
    tools = evolution_tools(evolution_tool_session)
    for tool in tools:
        assert tool.__doc__ and tool.__doc__.strip()
    agent = compile_role(
        role,
        _DummyModel(messages=iter([AIMessage(content="ok")])),
        tools,
        CallBudget(4, threading.Lock()),
    )
    assert agent is not None


def test_evolution_session_rejects_invalid_budget_and_future_request_dates(evolution_tool_session):
    from stock_desk.tools.evolution_tools import EvolutionToolSession

    session = evolution_tool_session
    base_kwargs = {
        "request": session.request,
        "as_of": session.as_of,
        "split": session.split,
        "evolution_store": session.evolution_store,
        "duckdb_con": session.duckdb_con,
        "current_factors": session.current_factors,
        "gate": session.gate,
        "price_panel": session.price_panel,
        "factor_context": session.factor_context,
    }
    for bad_max in (0, 7):
        with pytest.raises(ValueError, match="max_experiments"):
            EvolutionToolSession(**(base_kwargs | {"max_experiments": bad_max}))
    for bad_rounds in (0, 4):
        with pytest.raises(ValueError, match="max_rounds"):
            EvolutionToolSession(**(base_kwargs | {"max_rounds": bad_rounds}))

    future_day = session.as_of + dt.timedelta(days=1)
    with pytest.raises(ValueError, match="created_on"):
        EvolutionToolSession(
            **(
                base_kwargs
                | {"request": session.request.model_copy(update={"created_on": future_day})}
            )
        )
    assert session.request.proposal is not None
    with pytest.raises(ValueError, match="submitted_on"):
        EvolutionToolSession(
            **(
                base_kwargs
                | {
                    "request": session.request.model_copy(
                        update={
                            "proposal": session.request.proposal.model_copy(
                                update={"submitted_on": future_day}
                            )
                        }
                    )
                }
            )
        )
    with pytest.raises(ValueError, match="source window"):
        EvolutionToolSession(
            **(
                base_kwargs
                | {
                    "request": session.request.model_copy(
                        update={
                            "window": session.request.window.model_copy(
                                update={"end_date": future_day}
                            )
                        }
                    )
                }
            )
        )


def test_evolution_tools_reject_duplicate_candidates_and_builtin_expression_conflict(
    evolution_tool_session,
):
    session = evolution_tool_session
    tools = {tool.__name__: tool for tool in evolution_tools(session)}
    dup_binding = StrategyFactorBinding(
        factor_id="bias_6",
        factor_version="1",
        role="weighted_score",
        interpretation="Duplicate candidate binding.",
    )
    with pytest.raises(ValueError, match="candidate factor IDs must be unique"):
        tools["run_explore_experiment"](
            kind="factor_screen",
            summary="Duplicate candidate test.",
            rationale="Should reject duplicate candidate bindings.",
            candidate_factors=(dup_binding, dup_binding),
        )

    with pytest.raises(ValueError, match="conflicts with existing registry factor"):
        tools["run_explore_experiment"](
            kind="factor_screen",
            summary="Built-in ID collision test.",
            rationale="Should reject overriding an existing built-in factor ID.",
            candidate_factors=(),
            expressions=(
                ExpressionFactorDraft(
                    factor_id="rsi_6",
                    factor_version="1",
                    expression="close_qfq / Ts_Mean(close_qfq, 5)",
                    financial_hypothesis="Attempt to shadow a built-in factor ID.",
                ),
            ),
        )


def test_submit_for_holdout_persisted_session_reconstruction_and_validation(evolution_tool_session):
    from stock_desk.tools.evolution_tools import EvolutionToolSession

    session = evolution_tool_session
    tools = {tool.__name__: tool for tool in evolution_tools(session)}
    explore = tools["run_explore_experiment"](
        kind="factor_screen",
        summary="Persist explore with ad-hoc expression.",
        rationale="Verify reconstruction in a fresh host session.",
        expressions=(
            ExpressionFactorDraft(
                factor_id="persisted_price_ratio",
                expression="close_qfq / Ts_Mean(close_qfq, 5)",
                financial_hypothesis="Trend ratio persists across host sessions.",
            ),
        ),
    )

    # Fresh session with mismatched scope must reject persisted explore
    other_request = session.request.model_copy(
        update={
            "investor": "buffett",
            "account_id": "buffett-paper",
            "proposal": session.request.proposal.model_copy(
                update={"investor": "buffett", "account_id": "buffett-paper"}
            )
            if session.request.proposal
            else None,
        }
    )
    mismatched_scope_session = EvolutionToolSession(
        request=other_request,
        as_of=session.as_of,
        split=session.split,
        evolution_store=session.evolution_store,
        duckdb_con=session.duckdb_con,
        current_factors=session.current_factors,
        gate=session.gate,
        price_panel=session.price_panel,
        factor_context=session.factor_context,
    )
    with pytest.raises(ValueError, match="scope does not match"):
        {t.__name__: t for t in evolution_tools(mismatched_scope_session)}["submit_for_holdout"](
            experiment_id=explore["experiment_id"],
            style_fit_note="mismatch",
        )

    # Fresh session with mismatched split boundaries must reject persisted explore
    alt_dates = session.split.all_dates
    alt_split = EvolutionSplit(
        train_start=alt_dates[0],
        train_end=alt_dates[1],
        val_start=alt_dates[2],
        val_end=alt_dates[5],
        holdout_start=alt_dates[6],
        holdout_end=alt_dates[8],
        all_dates=alt_dates,
        universe=session.split.universe,
    )
    mismatched_split_session = EvolutionToolSession(
        request=session.request,
        as_of=session.as_of,
        split=alt_split,
        evolution_store=session.evolution_store,
        duckdb_con=session.duckdb_con,
        current_factors=session.current_factors,
        gate=session.gate,
        price_panel=session.price_panel,
        factor_context=session.factor_context,
    )
    with pytest.raises(ValueError, match="split boundaries do not match"):
        {t.__name__: t for t in evolution_tools(mismatched_split_session)}["submit_for_holdout"](
            experiment_id=explore["experiment_id"],
            style_fit_note="mismatch",
        )

    # Fresh session with matching identity & split reconstructs bindings from store and succeeds
    fresh_session = EvolutionToolSession(
        request=session.request,
        as_of=session.as_of,
        split=session.split,
        evolution_store=session.evolution_store,
        duckdb_con=session.duckdb_con,
        current_factors=session.current_factors,
        gate=session.gate,
        price_panel=session.price_panel,
        factor_context=session.factor_context,
    )
    assert fresh_session.experiment_bindings == {}
    result = {t.__name__: t for t in evolution_tools(fresh_session)}["submit_for_holdout"](
        experiment_id=explore["experiment_id"],
        style_fit_note="Reconstructed cleanly from persisted store.",
        summary="Holdout evaluated in fresh session.",
    )
    assert result["holdout_verdict"] == "pass"
    assert result["attempt_stats"]["total_experiments"] == 2
    assert result["attempt_stats"]["holdout_passed"] == 1


def test_evolution_tools_replay_ignores_future_hypotheses_and_parent_experiments(
    evolution_tool_session,
):
    from stock_desk.tools.evolution_tools import EvolutionToolSession

    session = evolution_tool_session
    future_day = session.as_of + dt.timedelta(days=1)
    future_session = EvolutionToolSession(
        request=session.request,
        as_of=future_day,
        split=session.split,
        evolution_store=session.evolution_store,
        duckdb_con=session.duckdb_con,
        current_factors=session.current_factors,
        gate=session.gate,
        price_panel=session.price_panel,
        factor_context=session.factor_context,
    )
    future_tools = {t.__name__: t for t in evolution_tools(future_session)}
    future_explore = future_tools["run_explore_experiment"](
        kind="factor_screen",
        summary="Future-dated exploration attempt.",
        rationale="Must not leak into earlier replay dates.",
    )

    assert len(session.evolution_store.list_hypotheses(request_id=session.request.request_id)) == 1
    assert (
        session.evolution_store.list_hypotheses(
            request_id=session.request.request_id, as_of=session.as_of
        )
        == ()
    )

    replay_tools = {t.__name__: t for t in evolution_tools(session)}
    with pytest.raises(ValueError, match="parent experiment evaluated_on exceeds session as_of"):
        replay_tools["run_explore_experiment"](
            kind="factor_screen",
            summary="Attempt to branch from a future parent.",
            rationale="Should be blocked by as_of replay guard.",
            parent_experiment_id=future_explore["experiment_id"],
        )

    rejected = replay_tools["record_no_viable_candidate"](
        style_fit_note="No viable factor on replay date.",
        summary="Replay rejection must not attach future hypothesis.",
    )
    advisories = session.evolution_store.list_advisories(
        request_id=session.request.request_id, as_of=session.as_of
    )
    assert len(advisories) == 1
    assert advisories[0].advisory_id == rejected["advisory_id"]
    assert advisories[0].hypothesis_id is None
    assert advisories[0].attempt_stats.total_experiments == 0
