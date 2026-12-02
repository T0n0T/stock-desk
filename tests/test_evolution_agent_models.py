"""Contract tests for evolution advisories and probation records."""

from __future__ import annotations

import datetime as dt
import sqlite3

import pytest
from pydantic import ValidationError

from stock_desk.evolution.models import (
    DEFAULT_PROBATION_DAYS,
    AttemptStats,
    CounterfactualDiff,
    EvolutionAdvisory,
    EvolutionExperiment,
    EvolutionHypothesis,
    ExpressionFactorDraft,
    FactorExplanation,
    ProbationObservation,
    ProbationRecord,
    ProbationSettlement,
    ProbationStatusEvent,
    default_probation_days,
)
from stock_desk.evolution.store import EvolutionStore
from stock_desk.investor.models import InvestorScope
from stock_desk.router.models import PerformanceWindow


def _scope(investor: str = "buffett") -> InvestorScope:
    return InvestorScope(
        investor=investor,
        account_id=f"{investor}-paper",
        strategy_version="1",
    )


def test_advisory_rejects_approve_recommendation():
    with pytest.raises(ValidationError):
        EvolutionAdvisory(
            advisory_id="adv_1",
            request_id="req_1",
            scope=_scope(),
            created_on=dt.date(2026, 12, 1),
            style_fit_note="价投短期逆风提醒",
            attempt_stats=AttemptStats(
                total_experiments=2,
                val_passed=1,
                holdout_passed=1,
            ),
            recommended_action="approve",  # type: ignore[arg-type]
            summary="invalid",
        )


def test_experiment_defaults_and_expression_draft():
    draft = ExpressionFactorDraft(
        factor_id="rev_5d",
        expression="-Delta(close, 5) / Delay(close, 5)",
        financial_hypothesis="短线超跌后存在均值回归效应",
        role="context_filter",
    )
    experiment = EvolutionExperiment(
        experiment_id="exp_1",
        hypothesis_id="hyp_1",
        request_id="req_1",
        scope=_scope("yangjia"),
        evaluated_on=dt.date(2026, 12, 1),
        train_start=dt.date(2026, 9, 1),
        train_end=dt.date(2026, 10, 30),
        oos_start=dt.date(2026, 11, 2),
        oos_end=dt.date(2026, 11, 27),
        verdict="pass",
        summary="ok",
        expression_specs=(draft,),
    )

    assert experiment.stage == "holdout"
    assert experiment.iteration == 1
    assert experiment.parent_experiment_id is None
    assert experiment.expression_specs == (draft,)

    legacy_payload = experiment.model_dump(
        exclude={"stage", "iteration", "parent_experiment_id", "expression_specs"}
    )
    legacy_experiment = EvolutionExperiment.model_validate(legacy_payload)
    assert legacy_experiment.stage == "holdout"
    assert legacy_experiment.iteration == 1
    assert legacy_experiment.parent_experiment_id is None
    assert legacy_experiment.expression_specs == ()

    with pytest.raises(ValidationError):
        EvolutionExperiment(
            experiment_id="exp_bad_iter",
            hypothesis_id="hyp_1",
            request_id="req_1",
            scope=_scope("yangjia"),
            evaluated_on=dt.date(2026, 12, 1),
            train_start=dt.date(2026, 9, 1),
            train_end=dt.date(2026, 10, 30),
            oos_start=dt.date(2026, 11, 2),
            oos_end=dt.date(2026, 11, 27),
            iteration=4,
            verdict="pass",
            summary="exceeds 3-round budget",
        )


def test_probation_defaults_and_style_duration():
    assert DEFAULT_PROBATION_DAYS == {"buffett": 20, "yangjia": 10, "zuoshou": 10}
    assert default_probation_days("unknown_style") == 10
    with pytest.raises(TypeError):
        DEFAULT_PROBATION_DAYS["buffett"] = 5  # type: ignore[index]

    record = ProbationRecord(
        probation_id="prob_1",
        experiment_id="exp_1",
        hypothesis_id="hyp_1",
        advisory_id="adv_1",
        request_id="req_1",
        scope=_scope(),
        started_on=dt.date(2026, 12, 1),
        target_trading_days=default_probation_days("buffett"),
    )
    assert record.target_trading_days == 20


def test_probation_status_event_only_allows_decision_when_closed():
    event = ProbationStatusEvent(
        event_id="pev_1",
        probation_id="prob_1",
        event_date=dt.date(2026, 12, 1),
        status="observing",
        reason="holdout passed",
    )
    assert event.decision_id is None

    with pytest.raises(ValidationError):
        ProbationStatusEvent(
            event_id="pev_bad",
            probation_id="prob_1",
            event_date=dt.date(2026, 12, 1),
            status="observing",
            reason="only closed may carry decision_id",
            decision_id="decision_1",
        )

    closed_event = ProbationStatusEvent(
        event_id="pev_closed",
        probation_id="prob_1",
        event_date=dt.date(2026, 12, 2),
        status="closed",
        reason="human decision recorded",
        decision_id="decision_1",
    )
    assert closed_event.decision_id == "decision_1"


def test_probation_observation_and_counterfactual_diff():
    diff = CounterfactualDiff(
        ts_code="600519.SH",
        baseline_action="buy",
        candidate_effect="would_block",
        factor_values={"bias_6": 0.12},
        reason="bias_6 exceeds upper threshold",
    )
    observation = ProbationObservation(
        observation_id="obs_1",
        probation_id="prob_1",
        trade_date=dt.date(2026, 12, 1),
        evaluated_codes=("600519.SH",),
        counterfactual_diffs=(diff,),
    )

    assert observation.degradation_flag is False
    assert observation.counterfactual_diffs == (diff,)
    with pytest.raises(TypeError):
        diff.factor_values["bias_6"] = 0.5  # type: ignore[index]
    assert CounterfactualDiff.model_validate_json(diff.model_dump_json()) == diff

    for bad_value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            CounterfactualDiff(
                ts_code="600519.SH",
                baseline_action="buy",
                candidate_effect="would_block",
                factor_values={"bias_6": bad_value},
                reason="non-finite factor value",
            )


def test_probation_settlement_requires_later_settlement_date():
    with pytest.raises(ValidationError):
        ProbationSettlement(
            probation_id="prob_1",
            source_trade_date=dt.date(2026, 12, 1),
            ts_code="600519.SH",
            settled_on=dt.date(2026, 12, 1),
            realized_return_delta=0.01,
            note="settled on source date",
        )

    with pytest.raises(ValidationError):
        ProbationSettlement(
            probation_id="prob_1",
            source_trade_date=dt.date(2026, 12, 1),
            ts_code="600519.SH",
            horizon_days=20,
            settled_on=dt.date(2026, 12, 2),
            realized_return_delta=0.01,
            note="settled before horizon elapsed",
        )

    with pytest.raises(ValidationError):
        ProbationSettlement(
            probation_id="prob_1",
            source_trade_date=dt.date(2026, 12, 1),
            ts_code="600519.SH",
            horizon_days=10**9,
            settled_on=dt.date(2026, 12, 8),
            realized_return_delta=0.01,
            note="excessive horizon raises ValidationError instead of OverflowError",
        )

    settlement = ProbationSettlement(
        probation_id="prob_1",
        source_trade_date=dt.date(2026, 12, 1),
        ts_code="600519.SH",
        settled_on=dt.date(2026, 12, 8),
        realized_return_delta=0.01,
        note="settled after 5-day horizon",
    )
    assert settlement.horizon_days == 5


def test_factor_explanation_requires_invalidation_condition():
    with pytest.raises(ValidationError):
        FactorExplanation(
            factor_id="bias_6",
            economic_rationale="偏离均值后可能回归",
            suitable_regime="震荡市场",
            invalidation_conditions=(),
        )

    explanation = FactorExplanation(
        factor_id="bias_6",
        economic_rationale="偏离均值后可能回归",
        suitable_regime="震荡市场",
        invalidation_conditions=("趋势行情中持续单边偏离",),
    )
    assert explanation.factor_version == "1"


def test_attempt_stats_accepts_nonnegative_counts():
    stats = AttemptStats(total_experiments=6, val_passed=2, holdout_passed=1)

    assert stats.total_experiments == 6
    assert stats.val_passed == 2
    assert stats.holdout_passed == 1

    with pytest.raises(ValidationError):
        AttemptStats(total_experiments=-1, val_passed=0, holdout_passed=0)


def test_evolution_store_advisory_probation_as_of_and_immutability(tmp_path):
    db = tmp_path / "evolution.sqlite3"
    scope = _scope("buffett")
    window = PerformanceWindow(
        start_date=dt.date(2026, 10, 1),
        end_date=dt.date(2026, 11, 20),
        intervals=2,
        total_return=-0.03,
        source_refs=("p:1", "p:2", "p:3"),
    )
    hyp = EvolutionHypothesis(
        hypothesis_id="hyp_s1",
        request_id="req_s1",
        scope=scope,
        created_on=dt.date(2026, 11, 25),
        kind="factor_screen",
        summary="test",
        rationale="test",
        source_window=window,
    )
    exp = EvolutionExperiment(
        experiment_id="exp_s1",
        hypothesis_id="hyp_s1",
        request_id="req_s1",
        scope=scope,
        evaluated_on=dt.date(2026, 11, 25),
        train_start=dt.date(2026, 8, 1),
        train_end=dt.date(2026, 10, 1),
        oos_start=dt.date(2026, 10, 2),
        oos_end=dt.date(2026, 11, 24),
        verdict="pass",
        summary="passed",
    )
    adv = EvolutionAdvisory(
        advisory_id="adv_s1",
        request_id="req_s1",
        hypothesis_id="hyp_s1",
        experiment_id="exp_s1",
        scope=scope,
        created_on=dt.date(2026, 11, 25),
        style_fit_note="价投短期逆风提醒",
        attempt_stats=AttemptStats(total_experiments=3, val_passed=1, holdout_passed=1),
        recommended_action="observe",
        summary="enter probation",
    )
    prob = ProbationRecord(
        probation_id="prob_s1",
        experiment_id="exp_s1",
        hypothesis_id="hyp_s1",
        advisory_id="adv_s1",
        request_id="req_s1",
        scope=scope,
        started_on=dt.date(2026, 11, 25),
        target_trading_days=20,
    )
    ev1 = ProbationStatusEvent(
        event_id="pev_1",
        probation_id="prob_s1",
        event_date=dt.date(2026, 11, 25),
        status="observing",
        reason="started",
    )
    ev2 = ProbationStatusEvent(
        event_id="pev_2",
        probation_id="prob_s1",
        event_date=dt.date(2026, 12, 2),
        status="ready_for_decision",
        reason="completed",
    )
    obs = ProbationObservation(
        observation_id="pobs_1",
        probation_id="prob_s1",
        trade_date=dt.date(2026, 11, 26),
        evaluated_codes=("600519.SH",),
    )
    stl = ProbationSettlement(
        probation_id="prob_s1",
        source_trade_date=dt.date(2026, 11, 26),
        ts_code="600519.SH",
        horizon_days=5,
        settled_on=dt.date(2026, 12, 3),
        realized_return_delta=0.031,
        note="settled",
    )

    with EvolutionStore(db, threaded=True) as store:
        store.save_hypothesis(hyp)
        store.save_experiment(exp)
        assert store.save_advisory(adv) == adv
        assert store.save_advisory(adv) == adv
        assert store.save_probation(prob) == prob
        assert store.save_probation(prob) == prob
        assert store.save_probation_event(ev1) == ev1
        assert store.save_probation_event(ev1) == ev1
        assert store.save_probation_event(ev2) == ev2
        assert store.save_probation_observation(obs) == obs
        assert store.save_probation_observation(obs) == obs
        assert store.save_probation_settlement(stl) == stl
        assert store.save_probation_settlement(stl) == stl

        with pytest.raises(ValueError, match="advisory conflict"):
            store.save_advisory(adv.model_copy(update={"summary": "changed"}))
        with pytest.raises(ValueError, match="probation conflict"):
            store.save_probation(prob.model_copy(update={"target_trading_days": 10}))
        with pytest.raises(ValueError, match="event conflict"):
            store.save_probation_event(ev1.model_copy(update={"reason": "changed"}))
        with pytest.raises(ValueError, match="observation conflict"):
            store.save_probation_observation(obs.model_copy(update={"notes": ("changed",)}))
        with pytest.raises(ValueError, match="settlement conflict"):
            store.save_probation_settlement(stl.model_copy(update={"note": "changed"}))

        assert store.get_probation("prob_s1") == prob
        assert store.get_probation("prob_s1", as_of=dt.date(2026, 11, 24)) is None
        assert store.get_probation("prob_s1", as_of=dt.date(2026, 11, 25)) == prob
        assert store.get_probation("prob_s1", as_of=dt.date(2026, 11, 26)) == prob
        assert store.get_probation_by_experiment("exp_s1") == prob
        assert store.get_probation_by_experiment("exp_s1", as_of=dt.date(2026, 11, 24)) is None
        assert store.get_probation_by_experiment("exp_s1", as_of=dt.date(2026, 11, 25)) == prob
        assert store.get_probation_by_experiment("exp_s1", as_of=dt.date(2026, 11, 26)) == prob
        assert store.list_advisories(request_id="req_s1") == (adv,)
        assert store.list_probations(request_id="req_s1") == (prob,)
        assert store.list_probation_events("prob_s1") == (ev1, ev2)
        assert store.list_probation_events("prob_s1", as_of=dt.date(2026, 11, 30)) == (ev1,)
        assert store.list_probation_observations("prob_s1") == (obs,)
        assert store.list_probation_settlements("prob_s1") == (stl,)
        assert store.latest_probation_status("prob_s1", as_of=dt.date(2026, 11, 30)) == "observing"
        assert (
            store.latest_probation_status("prob_s1", as_of=dt.date(2026, 12, 2))
            == "ready_for_decision"
        )
        assert store.list_probation_settlements("prob_s1", as_of=dt.date(2026, 12, 2)) == ()
        assert len(store.list_probation_settlements("prob_s1", as_of=dt.date(2026, 12, 3))) == 1
        assert store.list_advisories(investor="buffett", as_of=dt.date(2026, 11, 24)) == ()
        assert len(store.list_advisories(investor="buffett", as_of=dt.date(2026, 11, 25))) == 1
        assert store.list_probations(investor="buffett", as_of=dt.date(2026, 11, 24)) == ()
        assert len(store.list_probations(investor="buffett", as_of=dt.date(2026, 11, 25))) == 1
        assert store.list_probation_observations("prob_s1", as_of=dt.date(2026, 11, 25)) == ()
        assert len(store.list_probation_observations("prob_s1", as_of=dt.date(2026, 11, 26))) == 1
        assert (
            len(
                store.list_experiments(
                    request_id="req_s1", stage="holdout", as_of=dt.date(2026, 11, 25)
                )
            )
            == 1
        )
        assert store.list_experiments(request_id="req_s1", as_of=dt.date(2026, 11, 24)) == ()

        same_day = ProbationStatusEvent(
            event_id="pev_same_day",
            probation_id="prob_s1",
            event_date=dt.date(2026, 12, 2),
            status="closed",
            reason="tie-break",
            decision_id="decision_s1",
        )
        assert store.save_probation_event(same_day) == same_day
        assert store.latest_probation_status("prob_s1", as_of=dt.date(2026, 12, 2)) == "closed"
        store.save_work_event(
            request_id="req_s1",
            scope=scope,
            event_date=dt.date(2026, 11, 25),
            status="queued",
        )

        for table in (
            "evolution_advisories",
            "evolution_probations",
            "evolution_probation_observations",
            "evolution_probation_events",
            "evolution_probation_settlements",
            "evolution_work_events",
        ):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                store.con.execute(f"UPDATE {table} SET payload = payload")
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                store.con.execute(f"DELETE FROM {table}")


def test_evolution_store_upgrades_v1_database(tmp_path):
    db = tmp_path / "legacy-evolution.sqlite3"
    scope = _scope("buffett")
    window = PerformanceWindow(
        start_date=dt.date(2026, 10, 1),
        end_date=dt.date(2026, 11, 20),
        intervals=2,
        total_return=-0.03,
        source_refs=("p:1", "p:2", "p:3"),
    )
    hyp = EvolutionHypothesis(
        hypothesis_id="hyp_v1",
        request_id="req_v1",
        scope=scope,
        created_on=dt.date(2026, 11, 25),
        kind="factor_screen",
        summary="legacy hypothesis",
        rationale="legacy rationale",
        source_window=window,
    )
    exp = EvolutionExperiment(
        experiment_id="exp_v1",
        hypothesis_id="hyp_v1",
        request_id="req_v1",
        scope=scope,
        evaluated_on=dt.date(2026, 11, 25),
        train_start=dt.date(2026, 8, 1),
        train_end=dt.date(2026, 10, 1),
        oos_start=dt.date(2026, 10, 2),
        oos_end=dt.date(2026, 11, 24),
        verdict="pass",
        summary="legacy experiment",
    )
    with sqlite3.connect(db) as con:
        con.executescript(
            """
            CREATE TABLE evolution_metadata (version INTEGER NOT NULL);
            INSERT INTO evolution_metadata VALUES (1);
            CREATE TABLE evolution_hypotheses (
                id TEXT PRIMARY KEY, request_id TEXT NOT NULL, investor TEXT NOT NULL,
                account TEXT NOT NULL, version TEXT NOT NULL, created_on TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE TABLE evolution_experiments (
                id TEXT PRIMARY KEY, hypothesis_id TEXT NOT NULL, request_id TEXT NOT NULL,
                investor TEXT NOT NULL, account TEXT NOT NULL, version TEXT NOT NULL,
                evaluated_on TEXT NOT NULL, verdict TEXT NOT NULL, payload TEXT NOT NULL
            );
            CREATE TABLE evolution_approvals (
                id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, hypothesis_id TEXT NOT NULL,
                request_id TEXT NOT NULL, investor TEXT NOT NULL, decided_on TEXT NOT NULL,
                action TEXT NOT NULL, payload TEXT NOT NULL
            );
            """
        )
        con.execute(
            "INSERT INTO evolution_hypotheses "
            "(id, request_id, investor, account, version, created_on, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                hyp.hypothesis_id,
                hyp.request_id,
                hyp.scope.investor,
                hyp.scope.account_id,
                hyp.scope.strategy_version,
                hyp.created_on.isoformat(),
                hyp.model_dump_json(),
            ),
        )
        con.execute(
            "INSERT INTO evolution_experiments "
            "(id, hypothesis_id, request_id, investor, account, version, "
            "evaluated_on, verdict, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                exp.experiment_id,
                exp.hypothesis_id,
                exp.request_id,
                exp.scope.investor,
                exp.scope.account_id,
                exp.scope.strategy_version,
                exp.evaluated_on.isoformat(),
                exp.verdict,
                exp.model_dump_json(),
            ),
        )
    with EvolutionStore(db, read_only=True) as ro_store:
        assert ro_store.list_hypotheses() == (hyp,)
        assert ro_store.list_experiments() == (exp,)
        assert ro_store.list_advisories() == ()
        assert ro_store.get_probation("prob_v1") is None
        assert ro_store.get_probation_by_experiment("exp_v1") is None
        assert ro_store.list_probations() == ()
        assert ro_store.list_probation_events("prob_v1") == ()
        assert ro_store.latest_probation_status("prob_v1") is None
        assert ro_store.list_probation_observations("prob_v1") == ()
        assert ro_store.list_probation_settlements("prob_v1") == ()

    with EvolutionStore(db) as store:
        tables = {
            row[0] for row in store.con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {
            "evolution_advisories",
            "evolution_probations",
            "evolution_probation_observations",
            "evolution_probation_events",
            "evolution_probation_settlements",
            "evolution_work_events",
        } <= tables
        assert store.con.execute("SELECT version FROM evolution_metadata").fetchone()[0] == 1
        assert store.list_hypotheses() == (hyp,)
        assert store.list_experiments() == (exp,)


def test_copy_as_of_holds_source_read_transaction_and_preserves_probation_event_order(tmp_path):
    from stock_desk.store.sqlite import StateStore

    evo_src_db = tmp_path / "evo_src.sqlite3"
    evo_dst_db = tmp_path / "evo_dst.sqlite3"
    scope = InvestorScope(investor="yangjia", account_id="yangjia-paper", strategy_version="1")
    day = dt.date(2026, 11, 25)
    with EvolutionStore(evo_src_db) as src:
        hyp = src.save_hypothesis(
            EvolutionHypothesis(
                hypothesis_id="hyp_ord",
                request_id="req_ord",
                scope=scope,
                created_on=day,
                kind="factor_screen",
                summary="order test",
                rationale="verify rowid ordering",
                source_window=PerformanceWindow(
                    start_date=dt.date(2026, 10, 1),
                    end_date=dt.date(2026, 11, 20),
                    intervals=2,
                    total_return=-0.03,
                    source_refs=("p:1", "p:2", "p:3"),
                ),
            )
        )
        exp = src.save_experiment(
            EvolutionExperiment(
                experiment_id="exp_ord",
                hypothesis_id=hyp.hypothesis_id,
                request_id=hyp.request_id,
                scope=scope,
                evaluated_on=day,
                train_start=dt.date(2026, 8, 1),
                train_end=dt.date(2026, 9, 30),
                oos_start=dt.date(2026, 10, 1),
                oos_end=dt.date(2026, 11, 18),
                verdict="pass",
                summary="ord",
            )
        )
        prob = src.save_probation(
            ProbationRecord(
                probation_id="prob_ord",
                experiment_id=exp.experiment_id,
                hypothesis_id=hyp.hypothesis_id,
                advisory_id="adv_ord",
                request_id=hyp.request_id,
                scope=scope,
                started_on=day,
                target_trading_days=10,
            )
        )
        for idx, status in enumerate(("observing", "ready_for_decision", "closed"), start=1):
            src.save_probation_event(
                ProbationStatusEvent(
                    event_id=f"pev_ord_{idx}",
                    probation_id=prob.probation_id,
                    event_date=day,
                    status=status,
                    reason=f"step {idx}",
                )
            )

    # Enable SQLite reverse_unordered_selects to prove ORDER BY rowid preserves same-day ties.
    with EvolutionStore(evo_src_db, read_only=True) as src, EvolutionStore(evo_dst_db) as dst:
        in_evo_tx: list[bool] = []
        orig_evo_target_tx = dst.transaction

        def _check_evo_tx(*args, **kwargs):
            in_evo_tx.append(src.con.in_transaction)
            return orig_evo_target_tx(*args, **kwargs)

        dst.transaction = _check_evo_tx  # type: ignore[method-assign]
        src.con.execute("PRAGMA reverse_unordered_selects = ON")
        src.copy_as_of(dst, day)
        assert in_evo_tx == [True]
        assert src.latest_probation_status(prob.probation_id, as_of=day) == "closed"
        assert dst.latest_probation_status(prob.probation_id, as_of=day) == "closed"
        assert dst.list_probation_events(prob.probation_id, as_of=day) == src.list_probation_events(
            prob.probation_id, as_of=day
        )

    # Verify source read transaction is held across StateStore.copy_as_of.
    state_src_db = tmp_path / "state_src.sqlite3"
    state_dst_db = tmp_path / "state_dst.sqlite3"
    with StateStore(state_src_db) as src, StateStore(state_dst_db) as dst:
        in_tx: list[bool] = []
        orig_target_tx = dst.transaction

        def _check_tx(*args, **kwargs):
            in_tx.append(src.con.in_transaction)
            return orig_target_tx(*args, **kwargs)

        dst.transaction = _check_tx  # type: ignore[method-assign]
        src.copy_as_of(dst, day)
        assert in_tx == [True]
