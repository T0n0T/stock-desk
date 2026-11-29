"""Deterministic tests for the factor library, evaluator, akquant adapter, and investor citations."""

from __future__ import annotations

import datetime as dt
import math

import akquant as aq
import duckdb
import pandas as pd
import polars as pl
import pytest

from qr.contracts import DbEvidence, Stance
from qr.factors import (
    DEFAULT_REGISTRY,
    MARKET_CODE,
    AkQuantFactorAdapter,
    FactorCitation,
    FactorContext,
    FactorEvaluator,
    FactorRegistry,
    FactorSpec,
    StrategyFactorBinding,
)
from qr.factors.builtin import _EvidenceOrComputeFactor
from qr.harness.runner import _Run
from qr.roles.loader import load_roles
from qr.store.sqlite import StateStore


def test_default_registry_and_role_factor_bindings_are_valid():
    roles = load_roles()
    specs = DEFAULT_REGISTRY.list_specs()
    assert len(specs) >= 18
    for name in ("buffett", "weak_to_strong"):
        role = roles[name]
        assert role.factors, f"{name} should declare strategy factor bindings"
        for binding in role.factors:
            assert DEFAULT_REGISTRY.has(binding.factor_id, binding.factor_version)


def test_factor_bundle_validates_citations_and_rejects_fabrication():
    day = dt.date(2026, 11, 27)
    evidence = (
        DbEvidence(table="stock_limit_list_ths", field="mkt_phase", value="launch", trade_date=day),
        DbEvidence(
            table="stock_limit_list_ths", field="theme_is_mainline", value=True, trade_date=day
        ),
        DbEvidence(table="stock_limit_list_ths", field="limit_up_t0", value=True, trade_date=day),
        DbEvidence(table="stock_limit_list_ths", field="broken_t1", value=True, trade_date=day),
        DbEvidence(
            table="stock_stk_factor_pro", field="dist_ma5_pct", value=-0.025, trade_date=day
        ),
    )
    role = load_roles()["weak_to_strong"]
    bundle = DEFAULT_REGISTRY.compute_bundle(
        role.factors, FactorContext(evidence=evidence), "000001.SZ", day
    )

    obs_phase = bundle.get("mkt_phase")
    assert obs_phase is not None
    assert obs_phase.status == "ok"
    assert obs_phase.label == "launch"
    assert obs_phase.value == 1.0
    assert obs_phase.ts_code == MARKET_CODE

    # Missing factor must be cited with stance_impact='missing' and observed_value=None
    obs_turnover = bundle.get("turnover_rate")
    assert obs_turnover is not None and obs_turnover.status == "missing"

    good_citations = (
        FactorCitation(
            factor_id="mkt_phase",
            observed_value="launch",
            stance_impact="support",
            explanation="情绪周期处于启动阶段，允许观察弱转强龙头。",
        ),
        FactorCitation(
            factor_id="theme_is_mainline",
            observed_value=True,
            stance_impact="support",
            explanation="命中当日资金合力主线题材。",
        ),
        FactorCitation(
            factor_id="limit_up_t0",
            observed_value=True,
            stance_impact="support",
            explanation="T+0 涨停满足前置时间轴。",
        ),
        FactorCitation(
            factor_id="broken_t1",
            observed_value=True,
            stance_impact="support",
            explanation="T+1 断板，T+2 进入观察日。",
        ),
        FactorCitation(
            factor_id="dist_ma5_pct",
            observed_value=-0.025,
            stance_impact="neutral",
            explanation="距5日线小幅偏离 -2.5%，未触发深度扣分。",
        ),
        FactorCitation(
            factor_id="turnover_rate",
            observed_value=None,
            stance_impact="missing",
            explanation="当日换手率证据缺失，保留未知。",
        ),
    )
    uncovered = bundle.validate_citations(good_citations)
    assert uncovered == ()

    # Fabricated numeric value must be rejected
    with pytest.raises(ValueError, match="mismatch"):
        bundle.validate_citations(
            (
                FactorCitation(
                    factor_id="dist_ma5_pct",
                    observed_value=0.05,
                    stance_impact="support",
                    explanation="编造高于5日线5%。",
                ),
            )
        )

    # Claiming support on a missing factor must be rejected
    with pytest.raises(ValueError, match="missing"):
        bundle.validate_citations(
            (
                FactorCitation(
                    factor_id="turnover_rate",
                    observed_value=8.5,
                    stance_impact="support",
                    explanation="无证据时编造换手率支持。",
                ),
            )
        )

    # Uncovered hard_gate factors are reported
    uncovered_partial = bundle.validate_citations((good_citations[0],))
    assert set(uncovered_partial) == {"theme_is_mainline", "limit_up_t0", "broken_t1"}


def test_factor_evaluator_computes_rank_ic_and_quantiles():
    dates = [dt.date(2026, 11, 2) + dt.timedelta(days=i) for i in range(12)]
    symbols = [f"00000{i}.SZ" for i in range(1, 7)]

    # Construct synthetic prices where higher factor value predicts higher next-day return
    factor_rows = []
    price_rows = []
    for s_idx, sym in enumerate(symbols, start=1):
        price = 10.0
        for d_idx, day in enumerate(dates):
            f_val = float(s_idx) + 0.01 * d_idx
            factor_rows.append(
                {
                    "ts_code": sym,
                    "trade_date": day,
                    "available_on": day,
                    "factor_id": "synthetic_alpha",
                    "factor_version": "1",
                    "value": f_val,
                    "label": None,
                    "status": "ok",
                }
            )
            price_rows.append({"ts_code": sym, "trade_date": day, "close": price})
            price *= 1.0 + 0.005 * s_idx

    factor_panel = pl.DataFrame(factor_rows)
    price_panel = pl.DataFrame(price_rows)

    evaluator = FactorEvaluator(quantiles=3, oos_ratio=0.3)
    report = evaluator.evaluate_panel(
        factor_panel,
        price_panel,
        factor_id="synthetic_alpha",
        horizons=(1, 2),
    )
    assert report.universe_size == 6
    assert len(report.horizons) == 2
    h1 = report.horizons[0]
    assert h1.horizon_days == 1
    assert h1.coverage_ratio == 1.0
    assert h1.mean_rank_ic is not None and h1.mean_rank_ic > 0.99
    assert h1.top_minus_bottom is not None and h1.top_minus_bottom > 0
    assert h1.in_sample_ic is not None and h1.out_of_sample_ic is not None


def test_akquant_factor_adapter_preserves_missingness_and_runs_in_backtest():
    dates = [dt.date(2026, 11, 2) + dt.timedelta(days=i) for i in range(5)]
    ohlcv = pl.DataFrame(
        [
            {
                "date": dt.datetime(d.year, d.month, d.day),
                "symbol": "000001.SZ",
                "open": 10.0 + i,
                "high": 10.5 + i,
                "low": 9.8 + i,
                "close": 10.2 + i,
                "volume": 100000.0,
            }
            for i, d in enumerate(dates)
        ]
    )
    factor_panel = pl.DataFrame(
        [
            # Day 0: ok, Day 1: missing (must NOT look like valid 0.0), Day 2..4: ok
            {
                "ts_code": "000001.SZ",
                "trade_date": dates[0],
                "available_on": dates[0],
                "factor_id": "dist_ma5_pct",
                "factor_version": "1",
                "value": 0.02,
                "label": None,
                "status": "ok",
            },
            {
                "ts_code": "000001.SZ",
                "trade_date": dates[1],
                "available_on": dates[1],
                "factor_id": "dist_ma5_pct",
                "factor_version": "1",
                "value": None,
                "label": None,
                "status": "missing",
            },
            {
                "ts_code": "000001.SZ",
                "trade_date": dates[2],
                "available_on": dates[2],
                "factor_id": "dist_ma5_pct",
                "factor_version": "1",
                "value": -0.01,
                "label": None,
                "status": "ok",
            },
            {
                "ts_code": MARKET_CODE,
                "trade_date": dates[0],
                "available_on": dates[0],
                "factor_id": "mkt_phase",
                "factor_version": "1",
                "value": 1.0,
                "label": "launch",
                "status": "ok",
            },
            {
                "ts_code": MARKET_CODE,
                "trade_date": dates[1],
                "available_on": dates[1],
                "factor_id": "mkt_phase",
                "factor_version": "1",
                "value": 0.0,
                "label": "ebb",
                "status": "ok",
            },
        ]
    )

    adapter = AkQuantFactorAdapter()

    # 1. Bar frame with explicit validity masks
    bar_frame = adapter.to_bar_frame(ohlcv, factor_panel)
    assert "dist_ma5_pct" in bar_frame.columns
    assert "dist_ma5_pct__valid" in bar_frame.columns
    assert "mkt_phase" in bar_frame.columns
    assert "mkt_phase__valid" in bar_frame.columns
    valid_flags = bar_frame["dist_ma5_pct__valid"].to_list()
    assert valid_flags == [1.0, 0.0, 1.0, 0.0, 0.0]

    # Verify akquant ingests bar_frame and exposes both factor and validity mask in bar.extra
    seen_extra: list[tuple[float, float]] = []

    class _ProbeStrategy(aq.Strategy):
        def on_bar(self, bar):
            seen_extra.append(
                (
                    float(bar.extra.get("dist_ma5_pct", -999.0)),
                    float(bar.extra.get("dist_ma5_pct__valid", -1.0)),
                )
            )

    aq.run_backtest(
        data=bar_frame,
        strategy=_ProbeStrategy,
        initial_cash=100_000.0,
        broker_profile="cn_stock_t1_low_fee",
        show_progress=False,
    )
    assert len(seen_extra) == 5
    assert math.isclose(seen_extra[0][0], 0.02) and seen_extra[0][1] == 1.0
    # Day 1 was missing -> akquant turns NaN into 0.0, but validity mask stays 0.0!
    assert seen_extra[1][1] == 0.0

    # 2. PrecomputedIndicator uses pandas `asof` (NaN before first valid date; carries forward)
    indicators = adapter.to_precomputed_indicators(factor_panel, factor_ids=("dist_ma5_pct",))
    ind = indicators["dist_ma5_pct"]
    ts_before = pd.Timestamp(dates[0] - dt.timedelta(days=1), tz="Asia/Shanghai")
    ts0 = pd.Timestamp(dates[0], tz="Asia/Shanghai")
    ts1 = pd.Timestamp(dates[1], tz="Asia/Shanghai")
    ts2 = pd.Timestamp(dates[2], tz="Asia/Shanghai")
    assert math.isnan(ind.get_value("000001.SZ", ts_before))
    assert math.isclose(ind.get_value("000001.SZ", ts0), 0.02)
    assert math.isclose(ind.get_value("000001.SZ", ts1), 0.02)  # asof carries forward prior valid
    assert math.isclose(ind.get_value("000001.SZ", ts2), -0.01)

    # 3. CrossSectionFactorStore supports both security and MARKET factors
    store = adapter.to_cross_section_store(factor_panel)
    assert store.value(dates[0], "000001.SZ", "dist_ma5_pct") == pytest.approx(0.02)
    assert store.value(dates[1], "000001.SZ", "dist_ma5_pct") is None
    assert store.label(dates[0], "000001.SZ", "mkt_phase") == "launch"
    assert store.label(dates[1], "000001.SZ", "mkt_phase") == "ebb"


def test_duckdb_panel_computation_for_price_volume_factors():
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE stock_stk_factor_pro (
            ts_code VARCHAR,
            trade_date DATE,
            close_qfq DOUBLE,
            ma_qfq_5 DOUBLE,
            pe_ttm DOUBLE,
            pb DOUBLE,
            dv_ttm DOUBLE,
            total_mv DOUBLE,
            turnover_rate DOUBLE,
            volume_ratio DOUBLE,
            vol DOUBLE
        )
        """
    )
    day = dt.date(2026, 11, 27)
    con.execute(
        """
        INSERT INTO stock_stk_factor_pro VALUES
        ('000001.SZ', ?, 10.5, 10.0, 12.3, 1.2, 2.5, 100000, 3.2, 1.4, 50000),
        ('600519.SH', ?, 1500.0, 1600.0, 22.0, 7.1, 3.0, 2000000, 0.4, 0.9, 20000)
        """,
        [day, day],
    )
    ctx = FactorContext(con=con)
    panel = DEFAULT_REGISTRY.compute_panel(
        ("dist_ma5_pct", "turnover_rate", "pe_ttm"),
        ctx,
        [day],
        ["000001.SZ", "600519.SH"],
    )
    assert panel.height == 6
    row = panel.filter((pl.col("ts_code") == "000001.SZ") & (pl.col("factor_id") == "dist_ma5_pct"))
    assert row["value"][0] == pytest.approx(0.05)


def test_custom_factor_registration_isolated_registry():
    reg = FactorRegistry()
    spec = FactorSpec(
        factor_id="custom_demo",
        version="2",
        name="演示候选因子",
        category="price_volume",
        status="candidate",
        as_of_rule="trade_date <= as_of",
        description="供 evolution 候选实验测试",
        evidence_fields=("demo_field",),
    )
    reg.register(_EvidenceOrComputeFactor(spec))
    assert reg.has("custom_demo", "2")
    with pytest.raises(ValueError, match="already registered"):
        reg.register(_EvidenceOrComputeFactor(spec))

    day = dt.date(2026, 11, 27)
    binding = StrategyFactorBinding(
        factor_id="custom_demo",
        factor_version="2",
        role="reference",
        interpretation="演示绑定",
    )
    bundle = reg.compute_bundle(
        (binding,),
        FactorContext(
            evidence=(DbEvidence(table="demo", field="demo_field", value=1.25, trade_date=day),)
        ),
        "000001.SZ",
        day,
    )
    obs = bundle.get("custom_demo", "2")
    assert obs is not None and obs.value == pytest.approx(1.25)
    assert Stance.NEUTRAL.value == "neutral"


def test_harness_factor_sheet_and_decision_citation_validation(tmp_path):
    from qr.contracts import AnalysisBrief, FilterHit

    day = dt.date(2026, 11, 27)
    code = "600519.SH"
    roles = load_roles()
    buffett = roles["buffett"]
    db_path = tmp_path / "factor_harness.sqlite3"
    evidence = (
        DbEvidence(table="tushare", field="fund_roe_5y_pass", value=5, trade_date=day),
        DbEvidence(table="tushare", field="fund_fcf", value=1200000000.0, trade_date=day),
        DbEvidence(table="tushare", field="fund_pe_quantile_5y", value=32.5, trade_date=day),
        DbEvidence(table="tushare", field="fund_net_margin", value=48.2, trade_date=day),
    )

    with StateStore(db_path) as store:
        run = _Run(
            model=None,
            roles=roles,
            definitions=[buffett.definition()],
            store=store,
            data=None,
            as_of=day,
            clock=lambda: dt.datetime(2026, 11, 27, 16, 0, tzinfo=dt.UTC),
            max_calls=10,
            dry_run=False,
        )
        brief = AnalysisBrief(
            agent="researcher",
            ts_code=code,
            trade_date=day,
            summary="白酒龙头财务稳健",
            db_evidence=evidence,
            llm_called=True,
        )
        bound = run.investors["buffett"]
        scope = bound.scope
        run._save_analysis(
            brief,
            {buffett.pool: (code, evidence, (FilterHit(condition="mom", passed=True),))},
            (),
        )
        sheet = run._factor_sheet_for(scope, code)
        by_id = {row["factor_id"]: row for row in sheet["factors"]}
        assert by_id["roe_5y_pass_cnt"]["value"] == 5.0
        assert by_id["pe_quantile_5y"]["value"] == 32.5
        assert by_id["debt_to_assets"]["status"] == "missing"

        # Valid citations pass and report uncovered hard gates = []
        res = run._save_decision(
            bound,
            code,
            Stance.BULLISH,
            75,
            "ROE、现金流与估值分位均满足能力圈与安全边际要求。",
            ["行业需求波动"],
            [],
            factor_citations=[
                FactorCitation(
                    factor_id="roe_5y_pass_cnt",
                    observed_value=5.0,
                    stance_impact="support",
                    explanation="近5年ROE全部达标。",
                ),
                FactorCitation(
                    factor_id="fcf_value",
                    observed_value=1200000000.0,
                    stance_impact="support",
                    explanation="自由现金流显著为正。",
                ),
                FactorCitation(
                    factor_id="pe_quantile_5y",
                    observed_value=32.5,
                    stance_impact="support",
                    explanation="5年PE分位32.5%，具备安全边际。",
                ),
            ],
        )
        assert "decision_ref" in res
        assert "uncovered_hard_gate_factors" not in res
        saved = run.decisions[scope, code]
        assert len(saved.factor_citations) == 3

        # Fabricated citation value raises ValueError from host
        with pytest.raises(ValueError, match="mismatch"):
            run._save_decision(
                bound,
                code,
                Stance.BULLISH,
                80,
                "编造分位测试",
                [],
                [],
                factor_citations=[
                    FactorCitation(
                        factor_id="pe_quantile_5y",
                        observed_value=10.0,
                        stance_impact="support",
                        explanation="谎称分位仅10%。",
                    )
                ],
            )


def test_fundamental_factors_consistent_across_snapshot_and_evidence_paths(monkeypatch):
    from qr.research import fundamentals
    from qr.tools.research_tools import ResearchData

    day = dt.date(2026, 11, 27)
    code = "600519.SH"
    snap = fundamentals.Fundamentals(
        ts_code=code,
        as_of=day,
        annual=[
            {"end_date": f"{year}1231", "ann_date": f"{year + 1}0420", "roe": roe}
            for year, roe in (
                (2025, 31.2),
                (2024, 29.8),
                (2023, 28.5),
                (2022, 27.1),
                (2021, 14.0),
            )
        ],
        latest={
            "end_date": "20260930",
            "ann_date": "20261028",
            "roe": 25.0,
            "netprofit_margin": 51.3,
            "debt_to_assets": 18.4,
        },
        fcf=65_000_000_000.0,
        operating_cash_flow=70_000_000_000.0,
        capital_expenditure=5_000_000_000.0,
        dividend_years=5,
        implemented_years=(2021, 2022, 2023, 2024, 2025),
        pe_ttm=21.5,
        pe_quantile_5y=24.6,
    )
    monkeypatch.setattr(fundamentals, "fetch", lambda ts, d: snap)
    monkeypatch.setattr(fundamentals, "pe_history", lambda ts, d, years=5: (24.6, 5))
    monkeypatch.setattr(fundamentals, "pe_quantile", lambda ts, d, years=5: 24.6)

    evidence = ResearchData(day).financials(code)
    buffett_bindings = load_roles()["buffett"].factors
    from_ev = DEFAULT_REGISTRY.compute_bundle(
        buffett_bindings, FactorContext(evidence=evidence), code, day
    )
    from_snap = DEFAULT_REGISTRY.compute_bundle(
        buffett_bindings,
        FactorContext(fundamentals_fetcher=lambda ts, d: snap),
        code,
        day,
    )

    for factor_id, expected in (
        ("roe_5y_pass_cnt", 4.0),
        ("fcf_value", 65_000_000_000.0),
        ("pe_quantile_5y", 24.6),
        ("net_margin", 51.3),
        ("debt_to_assets", 18.4),
        ("dividend_consecutive_years", 5.0),
    ):
        ev_obs = from_ev.get(factor_id)
        snap_obs = from_snap.get(factor_id)
        assert ev_obs is not None and ev_obs.status == "ok", f"evidence path failed for {factor_id}"
        assert snap_obs is not None and snap_obs.status == "ok", (
            f"snapshot path failed for {factor_id}"
        )
        assert ev_obs.value == pytest.approx(expected), factor_id
        assert snap_obs.value == pytest.approx(expected), factor_id
