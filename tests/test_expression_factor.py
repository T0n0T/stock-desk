"""Deterministic tests for controlled akquant expression factors."""

from __future__ import annotations

import datetime as dt

import duckdb
import polars as pl
import pytest

from stock_desk.factors.evaluator import FactorEvalReport, FactorEvaluator
from stock_desk.factors.expression import ExpressionFactor, validate_expression
from stock_desk.factors.models import FACTOR_PANEL_SCHEMA, FactorContext, FactorSpec
from stock_desk.factors.registry import FactorRegistry

DAYS = [dt.date(2026, 11, 2) + dt.timedelta(days=offset) for offset in range(10)]
# Base close and per-day slope chosen so cross-sectional ordering is stable.
SYMBOLS: tuple[tuple[str, float], ...] = (
    ("000001.SZ", 10.0),
    ("600519.SH", 20.0),
    ("300750.SZ", 5.0),
)
CODES = tuple(code for code, _ in SYMBOLS)


def _spec(factor_id: str, *, status: str = "candidate") -> FactorSpec:
    return FactorSpec(
        factor_id=factor_id,
        name="受控表达式演示因子",
        category="price_volume",
        status=status,
        as_of_rule="trade_date <= as_of",
        description="用于确定性测试的受控 akquant 表达式因子",
    )


def _close(code: str, day: dt.date) -> float:
    base = dict(SYMBOLS)[code]
    return base + DAYS.index(day) * 0.5


def _memory_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE stock_stk_factor_pro (
            ts_code VARCHAR,
            trade_date DATE,
            close_qfq DOUBLE,
            open_qfq DOUBLE,
            volume DOUBLE,
            turnover_rate DOUBLE
        )
        """
    )
    rows = [
        (code, day, _close(code, day), _close(code, day) * 0.99, 1000.0, 1.0 + DAYS.index(day))
        for code in CODES
        for day in DAYS
    ]
    con.executemany("INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?, ?, ?, ?)", rows)
    return con


def _panel_values(panel: pl.DataFrame) -> dict[str, float | None]:
    return dict(zip(panel["ts_code"].to_list(), panel["value"].to_list()))


def test_time_series_expression_matches_hand_computation():
    con = _memory_con()
    factor = ExpressionFactor(
        _spec("expr_momentum"),
        "Ts_Mean(close_qfq, 3) / close_qfq - 1",
        hypothesis="短期均线上方且回踩不破的标的更可能延续强势",
    )
    assert factor.spec.status == "candidate"
    panel = factor.compute_panel(FactorContext(con=con), [DAYS[-1]], ["000001.SZ"])

    assert panel.columns == list(FACTOR_PANEL_SCHEMA)
    assert panel.schema["trade_date"] == pl.Date
    assert panel.schema["value"] == pl.Float64
    row = panel.row(0, named=True)
    expected = (
        _close("000001.SZ", DAYS[-2])
        + _close("000001.SZ", DAYS[-3])
        + _close("000001.SZ", DAYS[-1])
    ) / 3 / _close("000001.SZ", DAYS[-1]) - 1
    assert row["factor_id"] == "expr_momentum"
    assert row["status"] == "ok"
    assert row["available_on"] == DAYS[-1]
    assert row["value"] == pytest.approx(expected)


def test_cross_sectional_rank_orders_symbols():
    con = _memory_con()
    factor = ExpressionFactor(
        _spec("expr_cs_rank"),
        "Rank(Ts_Mean(close_qfq, 2))",
        hypothesis="横截面上近期强于同行的标的应获得更高排序",
    )
    panel = factor.compute_panel(FactorContext(con=con), [DAYS[-1]], CODES)
    values = _panel_values(panel)

    assert set(values) == set(CODES)
    assert values["600519.SH"] > values["000001.SZ"] > values["300750.SZ"]
    assert all(value is not None and 0.0 < value <= 1.0 for value in values.values())


def test_nested_cross_section_over_time_series_executes():
    con = _memory_con()
    factor = ExpressionFactor(
        _spec("expr_nested"),
        "Rank(Ts_Mean(close_qfq, 3))",
        hypothesis="先做时序平滑再做横截面排序，可减少单日噪声",
    )
    panel = factor.compute_panel(FactorContext(con=con), DAYS[3:], CODES)
    assert panel.height == len(DAYS[3:]) * len(CODES)
    assert panel.filter(pl.col("status") == "ok").height == panel.height
    last = panel.filter(pl.col("trade_date") == DAYS[-1])
    values = _panel_values(last)
    assert values["600519.SH"] > values["000001.SZ"] > values["300750.SZ"]


@pytest.mark.parametrize(
    "expression",
    [
        "Delay(close_qfq, -1)",
        "Delta(close_qfq, 0)",
        "Ts_Mean(close_qfq, 0)",
        "Ts_Mean(close_qfq, -3)",
        "__import__('os')",
        "x.__class__",
        "close_qfq[0]",
        "(lambda x: x)(close_qfq)",
        "Ts_Mean(close_qfq, n)",
    ],
)
def test_lookahead_and_unsafe_expressions_are_rejected(expression):
    with pytest.raises(ValueError):
        validate_expression(expression)
    with pytest.raises(ValueError):
        ExpressionFactor(
            _spec("expr_bad"),
            expression,
            hypothesis="故意构造的非法表达式",
        )


def test_columns_must_be_whitelisted_and_source_columns_cover_expression():
    assert validate_expression("Ts_Mean(Close_Qfq, 3) / Close_Qfq - 1") == frozenset({"close_qfq"})
    with pytest.raises(ValueError, match="whitelist"):
        validate_expression("Ts_Mean(secret_signal, 3)")
    with pytest.raises(ValueError, match="source_columns"):
        ExpressionFactor(
            _spec("expr_missing_source"),
            "Ts_Mean(close_qfq, 3)",
            hypothesis="测试 source_columns 必须覆盖引用列",
            source_columns=("open_qfq",),
        )


def test_active_spec_is_forced_back_to_candidate():
    factor = ExpressionFactor(
        _spec("expr_active", status="active"),
        "close_qfq / Delay(close_qfq, 1) - 1",
        hypothesis="隔日动量刻画短期资金承接强度",
    )
    assert factor.spec.status == "candidate"


def test_compute_panel_and_point_ignore_future_rows():
    con = _memory_con()
    factor = ExpressionFactor(
        _spec("expr_isolation"),
        "Ts_Mean(close_qfq, 3) / close_qfq - 1",
        hypothesis="时点隔离确保复盘不使用未来行情",
    )
    as_of = DAYS[-2]
    ctx = FactorContext(con=con)

    before_panel = factor.compute_panel(ctx, [as_of], ["000001.SZ"])
    before_point = factor.compute_point(ctx, "000001.SZ", as_of)
    assert before_point.status == "ok"

    future = as_of + dt.timedelta(days=1)
    con.execute(
        "INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?, ?, ?, ?)",
        ["000001.SZ", future, 999_999.0, 999_999.0, 1.0, 1.0],
    )

    after_panel = factor.compute_panel(ctx, [as_of], ["000001.SZ"])
    after_point = factor.compute_point(ctx, "000001.SZ", as_of)

    assert after_panel["value"].to_list() == before_panel["value"].to_list()
    assert after_point.value == pytest.approx(before_point.value)
    assert after_point.status == "ok"


def test_cross_sectional_point_is_unavailable_without_universe():
    con = _memory_con()
    factor = ExpressionFactor(
        _spec("expr_cs_point"),
        "Rank(close_qfq)",
        hypothesis="单标的横截面排名没有意义，必须明确不可用",
    )
    observation = factor.compute_point(FactorContext(con=con), "000001.SZ", DAYS[-1])
    assert observation.status == "unavailable"
    assert observation.value is None


def test_expression_factor_integrates_with_registry_and_evaluator():
    con = _memory_con()
    factor = ExpressionFactor(
        _spec("expr_eval"),
        "Ts_Mean(close_qfq, 3) / close_qfq - 1",
        hypothesis="均线偏离度与随后收益存在横截面相关性",
    )
    registry = FactorRegistry()
    registry.register(factor)
    dates = DAYS[3:]
    panel = registry.compute_panel(["expr_eval"], FactorContext(con=con), dates, CODES)

    price_panel = pl.DataFrame(
        [
            {"ts_code": code, "trade_date": day, "close": _close(code, day)}
            for code in CODES
            for day in dates
        ]
    )
    report = FactorEvaluator(quantiles=2, oos_ratio=0.3).evaluate_panel(
        panel, price_panel, factor_id="expr_eval", horizons=(1,)
    )

    assert isinstance(report, FactorEvalReport)
    assert report.factor_id == "expr_eval"
    assert report.universe_size == len(CODES)
    assert report.horizons[0].coverage_ratio == pytest.approx(1.0)
