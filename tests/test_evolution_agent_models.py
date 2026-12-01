"""Contract tests for evolution advisories and probation records."""

from __future__ import annotations

import datetime as dt

import pytest
from pydantic import ValidationError

from stock_desk.evolution.models import (
    DEFAULT_PROBATION_DAYS,
    AttemptStats,
    CounterfactualDiff,
    EvolutionAdvisory,
    EvolutionExperiment,
    ExpressionFactorDraft,
    FactorExplanation,
    ProbationObservation,
    ProbationRecord,
    ProbationSettlement,
    ProbationStatusEvent,
    default_probation_days,
)
from stock_desk.investor.models import InvestorScope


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
