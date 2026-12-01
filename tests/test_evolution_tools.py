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
    ProbationRecord,
    ProbationStatusEvent,
)
from stock_desk.evolution.service import EvolutionService
from stock_desk.evolution.splits import EvolutionSplit, load_price_panel, resolve_three_way_split
from stock_desk.evolution.store import EvolutionStore
from stock_desk.factors.models import StrategyFactorBinding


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
        EvolutionSplit(**(base | {"all_dates": (days[0], days[2], days[1], days[3], days[4], days[5])}))
    with pytest.raises(ValidationError, match="ordered and unique"):
        EvolutionSplit(**(base | {"all_dates": (days[0], days[0], days[1], days[2], days[3], days[4], days[5])}))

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
