"""Deterministic tests for the post-reflection evolution layer."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3

import duckdb
import polars as pl
import pytest

from stock_desk.cli import main as cli_main
from stock_desk.evolution import (
    BacktestComparison,
    EvolutionExperiment,
    EvolutionGate,
    EvolutionService,
    EvolutionStore,
)
from stock_desk.factors import DEFAULT_REGISTRY
from stock_desk.factors.expression import ExpressionFactor
from stock_desk.factors.models import StrategyFactorBinding
from stock_desk.router.models import OptimizationProposal, OptimizationRequest, PerformanceWindow
from stock_desk.store.sqlite import StateStore


def _sample_request(*, with_proposal: bool = True) -> OptimizationRequest:
    window = PerformanceWindow(
        start_date=dt.date(2026, 10, 1),
        end_date=dt.date(2026, 10, 30),
        intervals=2,
        total_return=-0.045,
        source_refs=("paper:1", "paper:2", "paper:3"),
    )
    proposal = (
        OptimizationProposal(
            request_id="req_demo_1",
            investor="yangjia",
            strategy_version="1",
            account_id="yangjia-paper",
            submitted_on=dt.date(2026, 11, 1),
            analysis="退潮期前后距5日线过远的标的回撤较大。",
            changes=("收紧 dist_ma5_pct 偏离容忍度", "增加量比过滤验证"),
            validation_plan="使用近12个交易日做样本内/样本外前推验证。",
        )
        if with_proposal
        else None
    )
    return OptimizationRequest(
        request_id="req_demo_1",
        investor="yangjia",
        strategy_version="1",
        account_id="yangjia-paper",
        created_on=dt.date(2026, 10, 31),
        source_run_id="run:demo",
        window=window,
        questions=("近期弱转强胜率下滑的主要因子归因是什么？",),
        proposal=proposal,
    )


def _synthetic_panels(
    *,
    start: dt.date,
    days: int,
    factor_id: str,
    invert_oos_from: dt.date | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    dates = [start + dt.timedelta(days=i) for i in range(days)]
    symbols = [f"00000{i}.SZ" for i in range(1, 7)]
    factor_rows = []
    price_rows = []
    for s_idx, sym in enumerate(symbols, start=1):
        price = 10.0
        for day in dates:
            f_val = float(s_idx)
            factor_rows.append(
                {
                    "ts_code": sym,
                    "trade_date": day,
                    "available_on": day,
                    "factor_id": factor_id,
                    "factor_version": "1",
                    "value": f_val,
                    "label": None,
                    "status": "ok",
                }
            )
            price_rows.append({"ts_code": sym, "trade_date": day, "close": price})
            if invert_oos_from is not None and day >= invert_oos_from:
                ret = 0.004 * (7 - s_idx)  # negative correlation in OOS
            else:
                ret = 0.004 * s_idx  # positive correlation
            price *= 1.0 + ret
    return pl.DataFrame(factor_rows), pl.DataFrame(price_rows)


def test_evolution_end_to_end_pass_and_approval_immutability(tmp_path):
    db_path = tmp_path / "evolution.sqlite3"
    req = _sample_request(with_proposal=True)
    binding = StrategyFactorBinding(
        factor_id="dist_ma5_pct",
        factor_version="1",
        role="weighted_score",
        interpretation="验证距5日线偏离度的前推区分度。",
    )
    factor_panel, price_panel = _synthetic_panels(
        start=dt.date(2026, 11, 1), days=18, factor_id="dist_ma5_pct"
    )

    with EvolutionStore(db_path) as store:
        service = EvolutionService(store)
        hyp = service.propose_from_review(
            req,
            created_on=dt.date(2026, 11, 20),
            kind="factor_binding_change",
            summary="验证 dist_ma5_pct 在弱转强策略中的前推效果",
            candidate_factors=(binding,),
            target_strategy_version="2",
        )
        # Idempotent re-save returns identical hypothesis
        hyp_again = service.propose_from_review(
            req,
            created_on=dt.date(2026, 11, 20),
            kind="factor_binding_change",
            summary="验证 dist_ma5_pct 在弱转强策略中的前推效果",
            candidate_factors=(binding,),
            target_strategy_version="2",
        )
        assert hyp == hyp_again

        exp = service.evaluate_hypothesis(
            hyp.hypothesis_id,
            evaluated_on=dt.date(2026, 11, 20),
            train_start=dt.date(2026, 11, 1),
            train_end=dt.date(2026, 11, 10),
            oos_start=dt.date(2026, 11, 11),
            oos_end=dt.date(2026, 11, 18),
            price_panel=price_panel,
            factor_panel=factor_panel,
            horizons=(1, 2),
            gate=EvolutionGate(
                min_sample_dates=5,
                min_coverage_ratio=0.9,
                min_abs_oos_ic=0.1,
                primary_horizon_days=1,
            ),
            backtest_comparison=BacktestComparison(
                baseline_total_return=0.02,
                candidate_total_return=0.065,
                trade_count=12,
            ),
        )
        assert exp.verdict == "pass"
        assert exp.factor_reports[0].horizons[0].in_sample_ic > 0.99
        assert exp.factor_reports[0].horizons[0].out_of_sample_ic > 0.99

        decision = service.decide_promotion(
            exp.experiment_id,
            decided_on=dt.date(2026, 11, 21),
            reviewer="human-pm",
            action="approve",
            rationale="样本内外方向一致且回测净值提升，批准进入 v2 规则变更评审。",
            new_strategy_version="2",
        )
        assert decision.action == "approve"
        assert decision.new_strategy_version == "2"

        # Append-only immutability enforced by SQLite triggers
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            store.con.execute(
                "DELETE FROM evolution_experiments WHERE id = ?", (exp.experiment_id,)
            )
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            store.con.execute(
                "UPDATE evolution_approvals SET action = 'reject' WHERE id = ?",
                (decision.decision_id,),
            )

    # CLI list works on the recorded DB
    rc = cli_main(["evolution", "--evolution-db", str(db_path), "list"])
    assert rc == 0


def test_evolution_rejects_unresponded_request_sign_flip_and_unpassed_approval(tmp_path):
    db_path = tmp_path / "evolution_fail.sqlite3"
    unresponded = _sample_request(with_proposal=False)
    responded = _sample_request(with_proposal=True)
    binding = StrategyFactorBinding(
        factor_id="volume_ratio",
        factor_version="1",
        role="context_filter",
        interpretation="验证量比在样本外是否保持同向。",
    )
    # Invert correlation in OOS -> IS > 0, OOS < 0 -> must fail gate
    factor_panel, price_panel = _synthetic_panels(
        start=dt.date(2026, 11, 1),
        days=18,
        factor_id="volume_ratio",
        invert_oos_from=dt.date(2026, 11, 11),
    )

    with EvolutionStore(db_path) as store:
        service = EvolutionService(store)
        with pytest.raises(ValueError, match="no recorded proposal"):
            service.propose_from_review(
                unresponded,
                created_on=dt.date(2026, 11, 20),
                kind="factor_screen",
                summary="未回复的复盘不能发起进化实验",
            )

        hyp = service.propose_from_review(
            responded,
            created_on=dt.date(2026, 11, 20),
            kind="factor_screen",
            summary="量比前推反向失效测试",
            candidate_factors=(binding,),
        )
        exp = service.evaluate_hypothesis(
            hyp.hypothesis_id,
            evaluated_on=dt.date(2026, 11, 20),
            train_start=dt.date(2026, 11, 1),
            train_end=dt.date(2026, 11, 10),
            oos_start=dt.date(2026, 11, 11),
            oos_end=dt.date(2026, 11, 18),
            price_panel=price_panel,
            factor_panel=factor_panel,
            horizons=(1,),
            gate=EvolutionGate(min_sample_dates=5, primary_horizon_days=1),
        )
        assert exp.verdict == "fail"
        sign_check = next(c for c in exp.gate_checks if c.criterion.endswith(".is_oos_sign"))
        assert sign_check.passed is False

        # Cannot approve a failed experiment
        with pytest.raises(ValueError, match="cannot approve"):
            service.decide_promotion(
                exp.experiment_id,
                decided_on=dt.date(2026, 11, 21),
                reviewer="human-pm",
                action="approve",
                rationale="强行批准应被拒绝",
                new_strategy_version="2",
            )

        # Rejecting a failed experiment is valid and recorded
        rej = service.decide_promotion(
            exp.experiment_id,
            decided_on=dt.date(2026, 11, 21),
            reviewer="human-pm",
            action="reject",
            rationale="样本外方向翻转，驳回提案。",
        )
        assert rej.action == "reject"
        assert rej.new_strategy_version is None


def test_evolution_flags_insufficient_oos_samples_and_enforces_walk_forward(tmp_path):
    db_path = tmp_path / "evolution_insuff.sqlite3"
    req = _sample_request(with_proposal=True)
    binding = StrategyFactorBinding(
        factor_id="dist_ma5_pct",
        factor_version="1",
        role="weighted_score",
        interpretation="样本不足检查。",
    )
    factor_panel, price_panel = _synthetic_panels(
        start=dt.date(2026, 11, 1), days=8, factor_id="dist_ma5_pct"
    )

    with EvolutionStore(db_path) as store:
        service = EvolutionService(store)
        hyp = service.propose_from_review(
            req,
            created_on=dt.date(2026, 11, 20),
            kind="factor_screen",
            summary="样本不足测试",
            candidate_factors=(binding,),
        )
        # Overlapping train and OOS must be rejected by walk-forward validator
        with pytest.raises(ValueError, match="walk-forward"):
            service.evaluate_hypothesis(
                hyp.hypothesis_id,
                evaluated_on=dt.date(2026, 11, 20),
                train_start=dt.date(2026, 11, 1),
                train_end=dt.date(2026, 11, 6),
                oos_start=dt.date(2026, 11, 6),
                oos_end=dt.date(2026, 11, 8),
                price_panel=price_panel,
                factor_panel=factor_panel,
                horizons=(1,),
                gate=EvolutionGate(min_sample_dates=5, primary_horizon_days=1),
            )

        # Valid walk-forward but only 2 OOS dates -> verdict must be insufficient_data
        exp = service.evaluate_hypothesis(
            hyp.hypothesis_id,
            evaluated_on=dt.date(2026, 11, 20),
            train_start=dt.date(2026, 11, 1),
            train_end=dt.date(2026, 11, 5),
            oos_start=dt.date(2026, 11, 6),
            oos_end=dt.date(2026, 11, 8),
            price_panel=price_panel,
            factor_panel=factor_panel,
            horizons=(1,),
            gate=EvolutionGate(min_sample_dates=5, primary_horizon_days=1),
        )
        assert exp.verdict == "insufficient_data"


# ── CLI: propose -> evaluate closed loop against a temporary DuckDB ──

TRAIN_START = dt.date(2026, 11, 2)
TRAIN_END = dt.date(2026, 11, 13)
OOS_START = dt.date(2026, 11, 16)
OOS_END = dt.date(2026, 11, 27)
TRADING_DAYS = tuple(TRAIN_START + dt.timedelta(days=offset) for offset in range(26))
FUTURE_DAYS = (dt.date(2026, 11, 30), dt.date(2026, 12, 1))
SYMBOLS = tuple(f"00000{idx}.SZ" for idx in range(1, 7))


def _seed_state_store(path, *, with_proposal: bool) -> OptimizationRequest:
    """Write a review request and optionally its answered proposal."""
    request = _sample_request(with_proposal=False)
    proposal = _sample_request(with_proposal=True).proposal
    with StateStore(path) as store:
        store.create_request(request)
        if with_proposal and proposal is not None:
            store.answer(proposal)
    return request


def _seed_factor_duckdb(path) -> None:
    """Synthetic `stock_stk_factor_pro` with stable cross-sectional ordering.

    Prices rise faster for higher symbol indices while `bias1_qfq` equals the
    symbol index, so `bias_6` has a deterministic +1.0 daily RankIC. Rows after
    ``OOS_END`` are deliberately extreme to prove look-ahead isolation.
    """
    con = duckdb.connect(str(path))
    try:
        con.execute(
            "CREATE TABLE stock_stk_factor_pro ("
            "ts_code VARCHAR, trade_date DATE, close_qfq DOUBLE, bias1_qfq DOUBLE)"
        )
        rows: list[tuple[str, dt.date, float, float]] = []
        for idx, code in enumerate(SYMBOLS, start=1):
            close = 10.0 + idx
            for day in TRADING_DAYS:
                rows.append((code, day, close, float(idx)))
                close *= 1.0 + 0.001 * idx
        for code in SYMBOLS:
            for day in FUTURE_DAYS:
                rows.append((code, day, 999_999.0, 999_999.0))
        con.executemany("INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?, ?)", rows)
    finally:
        con.close()


def _evolution_args(evolution_db) -> list[str]:
    return ["evolution", "--evolution-db", str(evolution_db)]


def _evaluate_args(evolution_db, duckdb_path, hypothesis_id: str) -> list[str]:
    return [
        *_evolution_args(evolution_db),
        "evaluate",
        hypothesis_id,
        "--train-start",
        TRAIN_START.isoformat(),
        "--train-end",
        TRAIN_END.isoformat(),
        "--oos-start",
        OOS_START.isoformat(),
        "--oos-end",
        OOS_END.isoformat(),
        "--duckdb",
        str(duckdb_path),
        "--horizons",
        "1",
        "--min-oos-dates",
        "3",
        "--min-oos-ic",
        "0.01",
        "--primary-horizon",
        "1",
    ]


def test_cli_propose_and_evaluate_registered_candidate_factor(tmp_path, capsys):
    state_db = tmp_path / "state.sqlite3"
    evolution_db = tmp_path / "evolution.sqlite3"
    duckdb_path = tmp_path / "factors.duckdb"
    _seed_state_store(state_db, with_proposal=True)
    _seed_factor_duckdb(duckdb_path)

    rc = cli_main(
        [
            *_evolution_args(evolution_db),
            "propose",
            "req_demo_1",
            "--state-db",
            str(state_db),
            "--summary",
            "验证 bias_6 乖离率对后续收益的横截面区分度",
            "--factor",
            "bias_6",
            "--date",
            "2026-11-20",
        ]
    )
    assert rc == 0
    hypothesis = json.loads(capsys.readouterr().out)
    assert hypothesis["request_id"] == "req_demo_1"
    assert hypothesis["candidate_factors"][0] == {
        "factor_id": "bias_6",
        "factor_version": "1",
        "role": "context_filter",
        "interpretation": "验证 bias_6 乖离率对后续收益的横截面区分度",
    }

    rc = cli_main(_evaluate_args(evolution_db, duckdb_path, hypothesis["hypothesis_id"]))
    assert rc == 0
    experiment = json.loads(capsys.readouterr().out)
    assert experiment["verdict"] == "pass"
    assert experiment["factor_reports"][0]["factor_id"] == "bias_6"
    # 12 OOS dates minus the final date without a forward return.
    assert experiment["factor_reports"][0]["horizons"][0]["sample_dates"] == 11
    # No row after oos_end may influence the evaluation.
    assert experiment["factor_reports"][0]["end_date"] == OOS_END.isoformat()
    assert experiment["oos_end"] == OOS_END.isoformat()

    with EvolutionStore(evolution_db, read_only=True) as store:
        assert store.get_experiment(experiment["experiment_id"]) == (
            EvolutionExperiment.model_validate(experiment)
        )
        # Recording an experiment never activates a strategy rule.
        assert store.list_approvals(experiment_id=experiment["experiment_id"]) == ()

    rc = cli_main([*_evolution_args(evolution_db), "list"])
    assert rc == 0
    listing = capsys.readouterr().out
    assert experiment["experiment_id"] in listing
    assert hypothesis["hypothesis_id"] in listing

    # The process-wide registry keeps the original candidate factor untouched.
    assert DEFAULT_REGISTRY.has("bias_6", "1")
    assert not isinstance(DEFAULT_REGISTRY.get("bias_6", "1"), ExpressionFactor)
    assert DEFAULT_REGISTRY.get("bias_6", "1").spec.status == "candidate"


def test_cli_evaluate_with_expression_factor(tmp_path, capsys):
    state_db = tmp_path / "state.sqlite3"
    evolution_db = tmp_path / "evolution.sqlite3"
    duckdb_path = tmp_path / "factors.duckdb"
    _seed_state_store(state_db, with_proposal=True)
    _seed_factor_duckdb(duckdb_path)

    rc = cli_main(
        [
            *_evolution_args(evolution_db),
            "propose",
            "req_demo_1",
            "--state-db",
            str(state_db),
            "--summary",
            "验证短期均价偏离对后续收益的横截面区分度",
            "--factor",
            "bias_6",
            "--date",
            "2026-11-20",
        ]
    )
    assert rc == 0
    hypothesis = json.loads(capsys.readouterr().out)

    rc = cli_main(
        [
            *_evaluate_args(evolution_db, duckdb_path, hypothesis["hypothesis_id"]),
            "--expression",
            "Ts_Mean(close_qfq, 2) / close_qfq - 1",
            "--expr-factor-id",
            "expr_momentum",
            "--expr-hypothesis",
            "两日均价偏离刻画短线资金承接强度",
            "--universe",
            ",".join(SYMBOLS),
        ]
    )
    assert rc == 0
    experiment = json.loads(capsys.readouterr().out)
    assert experiment["verdict"] == "pass"
    assert experiment["factor_reports"][0]["factor_id"] == "expr_momentum"
    assert experiment["factor_reports"][0]["horizons"][0]["sample_dates"] == 11

    with EvolutionStore(evolution_db, read_only=True) as store:
        assert store.get_experiment(experiment["experiment_id"]) is not None

    # The ad-hoc expression factor must never leak into the global registry.
    assert DEFAULT_REGISTRY.has("expr_momentum", "1") is False
    assert not isinstance(DEFAULT_REGISTRY.get("bias_6", "1"), ExpressionFactor)


def test_cli_propose_rejects_unanswered_request(tmp_path, capsys):
    state_db = tmp_path / "state.sqlite3"
    evolution_db = tmp_path / "evolution.sqlite3"
    _seed_state_store(state_db, with_proposal=False)

    rc = cli_main(
        [
            *_evolution_args(evolution_db),
            "propose",
            "req_demo_1",
            "--state-db",
            str(state_db),
            "--summary",
            "未回复的复盘不能发起进化实验",
            "--factor",
            "bias_6",
        ]
    )
    assert rc == 1
    assert "no recorded proposal" in capsys.readouterr().err
    with EvolutionStore(evolution_db, read_only=True) as store:
        assert store.list_hypotheses() == ()
