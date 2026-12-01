"""Deterministic tests for the semantic technical candidate factor pool.

Covers the three regression risks of wrapping precomputed factor columns:
1. Registration metadata (candidate / price_volume / version 1).
2. Evidence-first resolution plus DuckDB point / panel computation parity.
3. Schema compatibility: cached DBs and test fixtures may only create a subset
   of the real 261-column `stock_stk_factor_pro` table and must not raise.
"""

from __future__ import annotations

import datetime as dt

import duckdb
import polars as pl
import pytest

from stock_desk.contracts import DbEvidence
from stock_desk.factors import DEFAULT_REGISTRY, FactorContext, StrategyFactorBinding

# factor_id -> (raw column, unit, direction, status)
CANDIDATES: dict[str, tuple[str, str, str, str]] = {
    "bias_6": ("bias1_qfq", "pct", "regime", "candidate"),
    "bias_12": ("bias2_qfq", "pct", "regime", "candidate"),
    "macd_hist": ("macd_qfq", "ratio", "higher_better", "candidate"),
    "rsi_6": ("rsi_qfq_6", "pct", "regime", "candidate"),
    "rsi_12": ("rsi_qfq_12", "pct", "regime", "candidate"),
    "kdj_j": ("kdj_qfq", "pct", "regime", "candidate"),
    "dmi_adx": ("dmi_adx_qfq", "pct", "higher_better", "candidate"),
    "mfi_14": ("mfi_qfq", "pct", "regime", "candidate"),
    "vr_26": ("vr_qfq", "pct", "regime", "candidate"),
    "updays": ("updays", "days", "regime", "candidate"),
    "topdays": ("topdays", "days", "regime", "candidate"),
    "boll_pos": ("boll_upper_qfq", "ratio", "regime", "candidate"),
    "atr_pct": ("atr_qfq", "ratio", "lower_better", "candidate"),
}

DERIVED = {"boll_pos", "atr_pct"}

# Full fixture row used for both point and panel assertions.
SAMPLE = {
    "close_qfq": 10.5,
    "bias1_qfq": 2.5,
    "bias2_qfq": 3.5,
    "boll_lower_qfq": 9.0,
    "boll_upper_qfq": 11.0,
    "atr_qfq": 0.42,
    "macd_qfq": 0.12,
    "rsi_qfq_6": 68.0,
    "rsi_qfq_12": 55.0,
    "kdj_qfq": 82.0,
    "dmi_adx_qfq": 28.0,
    "mfi_qfq": 62.0,
    "vr_qfq": 130.0,
    "updays": 3,
    "topdays": 5,
}

SAMPLE_VALUES = {
    **{fid: float(SAMPLE[col]) for fid, (col, *_rest) in CANDIDATES.items() if fid not in DERIVED},
    "boll_pos": 0.75,
    "atr_pct": 0.04,
}

TABLE_COLUMNS = ("ts_code", "trade_date", *SAMPLE)


def _make_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    column_sql = ", ".join(
        f"{name} {'VARCHAR' if name == 'ts_code' else 'DATE' if name == 'trade_date' else 'DOUBLE'}"
        for name in TABLE_COLUMNS
    )
    con.execute(f"CREATE TABLE stock_stk_factor_pro ({column_sql})")
    return con


def _insert_row(con: duckdb.DuckDBPyConnection, ts_code: str, day: dt.date, **overrides) -> None:
    row = {"ts_code": ts_code, "trade_date": day, **SAMPLE, **overrides}
    placeholders = ", ".join("?" for _ in TABLE_COLUMNS)
    con.execute(
        f"INSERT INTO stock_stk_factor_pro VALUES ({placeholders})",
        [row[name] for name in TABLE_COLUMNS],
    )


def test_candidate_specs_are_registered_with_expected_metadata():
    for factor_id, (_col, unit, direction, status) in CANDIDATES.items():
        assert DEFAULT_REGISTRY.has(factor_id, "1"), f"{factor_id} not registered"
        spec = DEFAULT_REGISTRY.get(factor_id, "1").spec
        assert spec.factor_id == factor_id
        assert spec.version == "1"
        assert spec.status == "candidate"
        assert spec.category == "price_volume"
        assert spec.unit == unit
        assert spec.direction == direction
        assert spec.scope == "security"
        assert factor_id in spec.evidence_fields
        assert spec.description
        assert spec.as_of_rule


def test_point_resolution_from_evidence_and_raw_column_fallback():
    day = dt.date(2026, 11, 27)
    code = "000001.SZ"
    for factor_id, value in SAMPLE_VALUES.items():
        # Preferred path: evidence keyed by the factor_id itself.
        binding = StrategyFactorBinding(
            factor_id=factor_id,
            factor_version="1",
            role="reference",
            interpretation="candidate factor test",
        )
        by_id = DEFAULT_REGISTRY.compute_bundle(
            [binding],
            FactorContext(
                evidence=(
                    DbEvidence(
                        table="stock_stk_factor_pro", field=factor_id, value=value, trade_date=day
                    ),
                )
            ),
            code,
            day,
        )
        obs = by_id.get(factor_id)
        assert obs is not None and obs.status == "ok", factor_id
        assert obs.value == pytest.approx(value), factor_id

    # Raw-column fallback: only the underlying column field is present.
    raw = DEFAULT_REGISTRY.get("bias_6", "1").compute_point(
        FactorContext(
            evidence=(
                DbEvidence(
                    table="stock_stk_factor_pro", field="bias1_qfq", value=4.2, trade_date=day
                ),
            )
        ),
        code,
        day,
    )
    assert raw.status == "ok" and raw.value == pytest.approx(4.2)
    assert raw.source_refs == ("stock_stk_factor_pro:bias1_qfq",)


def test_duckdb_point_computation_matches_derived_formulas():
    day = dt.date(2026, 11, 27)
    code = "000001.SZ"
    con = _make_con()
    _insert_row(con, code, day)
    ctx = FactorContext(con=con)

    for factor_id, expected in SAMPLE_VALUES.items():
        obs = DEFAULT_REGISTRY.get(factor_id, "1").compute_point(ctx, code, day)
        assert obs.status == "ok", f"{factor_id} -> {obs.status}"
        assert obs.value == pytest.approx(expected), factor_id
        assert obs.trade_date == day
        assert obs.available_on <= obs.trade_date

    # Bollinger denominator must be positive; degenerate band is missing, not zero.
    con.execute(
        "UPDATE stock_stk_factor_pro SET boll_lower_qfq = 11.0, boll_upper_qfq = 11.0 "
        "WHERE ts_code = ? AND trade_date = ?",
        [code, day],
    )
    degenerate = DEFAULT_REGISTRY.get("boll_pos", "1").compute_point(
        FactorContext(con=con), code, day
    )
    assert degenerate.status == "missing"

    # Non-positive close makes ATR% undefined.
    con.execute(
        "UPDATE stock_stk_factor_pro SET boll_lower_qfq = 9.0, boll_upper_qfq = 11.0, "
        "close_qfq = 0.0 WHERE ts_code = ? AND trade_date = ?",
        [code, day],
    )
    assert (
        DEFAULT_REGISTRY.get("atr_pct", "1").compute_point(FactorContext(con=con), code, day).status
        == "missing"
    )


def test_panel_computation_is_point_in_time_and_schema_aware():
    day0 = dt.date(2026, 11, 26)
    day1 = dt.date(2026, 11, 27)
    con = _make_con()
    _insert_row(con, "000001.SZ", day0, bias1_qfq=1.1, boll_lower_qfq=8.0, boll_upper_qfq=12.0)
    _insert_row(con, "000001.SZ", day1, bias1_qfq=2.5, boll_lower_qfq=9.0, boll_upper_qfq=11.0)
    _insert_row(con, "600519.SH", day1, close_qfq=20.0, bias1_qfq=-0.5, atr_qfq=0.2)

    ctx = FactorContext(con=con)
    factor_ids = list(CANDIDATES)
    panel = DEFAULT_REGISTRY.compute_panel(
        factor_ids, ctx, [day0, day1], ["000001.SZ", "600519.SH"]
    )

    # Only requested dates appear: requesting day1 alone must not leak day0 rows.
    assert panel.filter(pl.col("trade_date") == day0).height == len(factor_ids)
    assert panel.filter(pl.col("trade_date") == day1).height == len(factor_ids) * 2

    def _value(factor_id: str, ts_code: str, day: dt.date) -> float | None:
        subset = panel.filter(
            (pl.col("factor_id") == factor_id)
            & (pl.col("ts_code") == ts_code)
            & (pl.col("trade_date") == day)
        )
        return subset["value"][0]

    assert _value("bias_6", "000001.SZ", day0) == pytest.approx(1.1)
    assert _value("bias_6", "000001.SZ", day1) == pytest.approx(2.5)
    assert _value("bias_6", "600519.SH", day1) == pytest.approx(-0.5)
    # (10.5 - 9.0) / (11.0 - 9.0)
    assert _value("boll_pos", "000001.SZ", day1) == pytest.approx(0.75)
    # (20.0 - 9.0) / (11.0 - 9.0); only close_qfq was overridden.
    assert _value("boll_pos", "600519.SH", day1) == pytest.approx(5.5)
    assert _value("updays", "000001.SZ", day1) == pytest.approx(3.0)
    assert _value("atr_pct", "000001.SZ", day1) == pytest.approx(0.04)
    assert _value("atr_pct", "600519.SH", day1) == pytest.approx(0.01)


def test_missing_columns_degrade_to_missing_without_binder_errors():
    """Lightweight DBs may only have a subset of columns; never raise DuckDB errors."""
    day = dt.date(2026, 11, 27)
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE stock_stk_factor_pro (ts_code VARCHAR, trade_date DATE, close_qfq DOUBLE)"
    )
    con.execute("INSERT INTO stock_stk_factor_pro VALUES ('000001.SZ', ?, 10.5)", [day])
    ctx = FactorContext(con=con)

    for factor_id in CANDIDATES:
        obs = DEFAULT_REGISTRY.get(factor_id, "1").compute_point(ctx, "000001.SZ", day)
        assert obs.status == "missing", factor_id
        panel = DEFAULT_REGISTRY.get(factor_id, "1").compute_panel(ctx, [day], ["000001.SZ"])
        assert panel.is_empty(), factor_id

    # A table that does not exist at all must also degrade quietly.
    empty_ctx = FactorContext(con=duckdb.connect(":memory:"))
    assert (
        DEFAULT_REGISTRY.get("bias_6", "1").compute_point(empty_ctx, "000001.SZ", day).status
        == "missing"
    )
    assert (
        DEFAULT_REGISTRY.get("bias_6", "1")
        .compute_panel(empty_ctx, [day], ["000001.SZ"])
        .is_empty()
    )
