"""Deterministic tests for the post-reflection evolution layer."""

from __future__ import annotations

import datetime as dt
import sqlite3

import polars as pl
import pytest

from qr.cli import main as cli_main
from qr.evolution import (
    BacktestComparison,
    EvolutionGate,
    EvolutionService,
    EvolutionStore,
)
from qr.factors.models import StrategyFactorBinding
from qr.router.models import OptimizationProposal, OptimizationRequest, PerformanceWindow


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
            investor="weak_to_strong",
            strategy_version="1",
            account_id="weak_to_strong-paper",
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
        investor="weak_to_strong",
        strategy_version="1",
        account_id="weak_to_strong-paper",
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
