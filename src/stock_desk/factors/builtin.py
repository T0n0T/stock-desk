"""Seed factor implementations wrapping existing deterministic research modules.

Every factor supports two deterministic resolution paths:
1. From host-provided `DbEvidence` inside `FactorContext` (zero extra I/O,
   offline-safe, guaranteed identical to the evidence package audited by policy).
2. Directly from DuckDB (`stock-cache`) / Tushare fundamentals with strict
   `trade_date <= as_of` and `ann_date <= as_of` guards for batch evaluation
   and akquant backtesting.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable, Sequence
from typing import Any

import duckdb
import polars as pl

from stock_desk.factors.models import (
    FACTOR_PANEL_SCHEMA,
    Factor,
    FactorContext,
    FactorObservation,
    FactorSpec,
    empty_factor_panel,
)
from stock_desk.factors.registry import FactorRegistry
from stock_desk.research import fundamentals, sentiment_cycle, stock_cache, themes

MARKET_PHASES: tuple[str, ...] = ("ebb", "launch", "diffuse", "climax")


def _parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    return None


def _parse_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str):
        try:
            num = float(value.strip())
        except ValueError:
            return None
        return num if math.isfinite(num) else None
    return None


class _EvidenceOrComputeFactor(Factor):
    """Factor that resolves from context evidence first, then falls back to DB/provider."""

    def __init__(
        self,
        spec: FactorSpec,
        *,
        compute_from_ctx: Callable[[FactorContext, str, dt.date], FactorObservation] | None = None,
        value_transform: Callable[[Any], tuple[float | None, str | None]] | None = None,
        panel_sql: Callable[[FactorContext, Sequence[dt.date], Sequence[str]], pl.DataFrame]
        | None = None,
    ) -> None:
        super().__init__(spec)
        self._compute_from_ctx = compute_from_ctx
        self._value_transform = value_transform
        self._panel_sql = panel_sql

    def _from_evidence(
        self, ctx: FactorContext, ts_code: str, as_of: dt.date
    ) -> FactorObservation | None:
        if not ctx.evidence or not self.spec.evidence_fields:
            return None
        ev_map = ctx.evidence_map(as_of)
        for field in self.spec.evidence_fields:
            if field not in ev_map:
                continue
            item = ev_map[field]
            raw = item.value
            if raw is None:
                return self.make_observation(
                    ts_code=ts_code,
                    trade_date=as_of,
                    available_on=item.trade_date,
                    status="missing",
                    source_refs=(f"{item.table}:{item.field}",),
                    inputs={"field": field, "raw": None},
                )
            if self._value_transform is not None:
                num, label = self._value_transform(raw)
            else:
                num = _parse_float(raw)
                label = None if num is not None else str(raw)
            if num is None and label is None:
                return self.make_observation(
                    ts_code=ts_code,
                    trade_date=as_of,
                    available_on=item.trade_date,
                    status="missing",
                    source_refs=(f"{item.table}:{item.field}",),
                    inputs={"field": field, "raw": raw},
                )
            return self.make_observation(
                ts_code=ts_code,
                trade_date=as_of,
                available_on=item.trade_date,
                value=num,
                label=label,
                source_refs=(f"{item.table}:{item.field}",),
                inputs={"field": field, "raw": raw},
            )
        return None

    def compute_point(
        self,
        ctx: FactorContext,
        ts_code: str,
        as_of: dt.date,
    ) -> FactorObservation:
        if (obs := self._from_evidence(ctx, ts_code, as_of)) is not None:
            return obs
        if self._compute_from_ctx is not None:
            return self._compute_from_ctx(ctx, ts_code, as_of)
        return self.make_observation(
            ts_code=ts_code,
            trade_date=as_of,
            status="missing",
        )

    def compute_panel(
        self,
        ctx: FactorContext,
        dates: Sequence[dt.date],
        universe: Sequence[str],
    ) -> pl.DataFrame:
        if self._panel_sql is not None and ctx.con is not None:
            return self._panel_sql(ctx, dates, universe)
        return super().compute_panel(ctx, dates, universe)


def _bool_transform(raw: Any) -> tuple[float | None, str | None]:
    flag = _parse_bool(raw)
    if flag is None:
        return None, None
    return (1.0 if flag else 0.0), ("true" if flag else "false")


def _phase_transform(raw: Any) -> tuple[float | None, str | None]:
    text = str(raw).strip().lower()
    if text not in MARKET_PHASES:
        return None, None
    return float(MARKET_PHASES.index(text)), text


# ─────────────────────────── Stock-cache helpers ───────────────────────────


def _daily_pro_row(ctx: FactorContext, ts_code: str, as_of: dt.date) -> dict[str, Any] | None:
    if ctx.con is None:
        return None

    def _fetch():
        cur = ctx.con.execute(
            """
            SELECT close_qfq, ma_qfq_5, pe_ttm, pb, dv_ttm, total_mv, turnover_rate, volume_ratio
            FROM stock_stk_factor_pro
            WHERE ts_code = ? AND trade_date = ?
            LIMIT 1
            """,
            [ts_code, as_of],
        )
        row = cur.fetchone()
        if not row:
            return None
        cols = [d[0] for d in cur.description]
        return dict(zip(cols, row))

    return ctx.cached(("pro_row", ts_code, as_of), _fetch)


def _pro_column_panel(
    spec: FactorSpec,
    column_expr: str,
) -> Callable[[FactorContext, Sequence[dt.date], Sequence[str]], pl.DataFrame]:
    def _runner(
        ctx: FactorContext,
        dates: Sequence[dt.date],
        universe: Sequence[str],
    ) -> pl.DataFrame:
        if ctx.con is None or not dates or not universe:
            return empty_factor_panel()
        date_list = sorted(set(dates))
        sym_list = sorted(set(universe))
        date_ph = ",".join("?" for _ in date_list)
        sym_ph = ",".join("?" for _ in sym_list)
        sql = f"""
            SELECT
                ts_code,
                trade_date,
                CAST({column_expr} AS DOUBLE) AS value
            FROM stock_stk_factor_pro
            WHERE trade_date IN ({date_ph})
              AND ts_code IN ({sym_ph})
        """
        cur = ctx.con.execute(sql, [*date_list, *sym_list])
        rows = cur.fetchall()
        if not rows:
            return empty_factor_panel()
        records = []
        for code, day, val in rows:
            num = _parse_float(val)
            records.append(
                {
                    "ts_code": str(code),
                    "trade_date": day,
                    "available_on": day,
                    "factor_id": spec.factor_id,
                    "factor_version": spec.version,
                    "value": num,
                    "label": None,
                    "status": "ok" if num is not None else "missing",
                }
            )
        return pl.DataFrame(records, schema=FACTOR_PANEL_SCHEMA)

    return _runner


def _ret_20d_panel(
    spec: FactorSpec,
) -> Callable[[FactorContext, Sequence[dt.date], Sequence[str]], pl.DataFrame]:
    def _runner(
        ctx: FactorContext,
        dates: Sequence[dt.date],
        universe: Sequence[str],
    ) -> pl.DataFrame:
        if ctx.con is None or not dates or not universe:
            return empty_factor_panel()
        date_list = sorted(set(dates))
        sym_list = sorted(set(universe))
        min_start = min(date_list) - dt.timedelta(days=60)
        max_end = max(date_list)
        sym_ph = ",".join("?" for _ in sym_list)
        cur = ctx.con.execute(
            f"""
            WITH lagged AS (
                SELECT
                    ts_code,
                    trade_date,
                    close_qfq,
                    LAG(close_qfq, 20) OVER (PARTITION BY ts_code ORDER BY trade_date) AS prev_close
                FROM stock_stk_factor_pro
                WHERE trade_date >= ? AND trade_date <= ?
                  AND ts_code IN ({sym_ph})
                  AND vol > 0
            )
            SELECT ts_code, trade_date,
                   CASE WHEN prev_close > 0 THEN close_qfq / prev_close - 1.0 ELSE NULL END AS value
            FROM lagged
            WHERE trade_date IN ({",".join("?" for _ in date_list)})
            """,
            [min_start, max_end, *sym_list, *date_list],
        )
        rows = cur.fetchall()
        if not rows:
            return empty_factor_panel()
        records = []
        for code, day, val in rows:
            num = _parse_float(val)
            records.append(
                {
                    "ts_code": str(code),
                    "trade_date": day,
                    "available_on": day,
                    "factor_id": spec.factor_id,
                    "factor_version": spec.version,
                    "value": num,
                    "label": None,
                    "status": "ok" if num is not None else "missing",
                }
            )
        return pl.DataFrame(records, schema=FACTOR_PANEL_SCHEMA)

    return _runner


def _cycle_for(ctx: FactorContext, as_of: dt.date) -> sentiment_cycle.MarketCycle | None:
    if ctx.con is None:
        return None
    return ctx.cached(("cycle", as_of), lambda: sentiment_cycle.assess(ctx.con, as_of))


def _theme_for(ctx: FactorContext, ts_code: str, as_of: dt.date) -> themes.ThemeAssessment | None:
    if ctx.con is None:
        return None

    def _fetch():
        try:
            t0 = stock_cache.prev_trade_date(ctx.con, as_of, 2)
        except (duckdb.Error, ValueError, IndexError):
            return None
        return themes.assess(ctx.con, t0, ts_code, rank_day=as_of)

    return ctx.cached(("theme", ts_code, as_of), _fetch)


def _fundamentals_for(
    ctx: FactorContext, ts_code: str, as_of: dt.date
) -> fundamentals.Fundamentals | None:
    fetcher = ctx.fundamentals_fetcher
    if fetcher is None:
        return None

    def _fetch():
        try:
            return fetcher(ts_code, as_of)
        except fundamentals.Unavailable:
            return None

    return ctx.cached(("fundamentals", ts_code, as_of), _fetch)


def _ret_20d_point(spec: FactorSpec) -> Callable[[FactorContext, str, dt.date], FactorObservation]:
    def _compute(ctx: FactorContext, ts_code: str, as_of: dt.date) -> FactorObservation:
        factor = _EvidenceOrComputeFactor(spec)
        if ctx.con is None:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        try:
            t_prev = stock_cache.prev_trade_date(ctx.con, as_of, 20)
        except (duckdb.Error, ValueError, IndexError):
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        row = ctx.con.execute(
            """
            SELECT
                MAX(CASE WHEN trade_date = ? THEN close_qfq END) AS c_now,
                MAX(CASE WHEN trade_date = ? THEN close_qfq END) AS c_prev
            FROM stock_stk_factor_pro
            WHERE ts_code = ? AND trade_date IN (?, ?)
            """,
            [as_of, t_prev, ts_code, as_of, t_prev],
        ).fetchone()
        if not row or row[0] is None or row[1] is None or float(row[1]) <= 0:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        gain = float(row[0]) / float(row[1]) - 1.0
        return factor.make_observation(
            ts_code=ts_code,
            trade_date=as_of,
            value=round(gain, 6),
            source_refs=("stock_stk_factor_pro:close_qfq",),
            inputs={"c_now": float(row[0]), "c_prev": float(row[1]), "t_prev": t_prev.isoformat()},
        )

    return _compute


def _dist_ma5_point(spec: FactorSpec) -> Callable[[FactorContext, str, dt.date], FactorObservation]:
    def _compute(ctx: FactorContext, ts_code: str, as_of: dt.date) -> FactorObservation:
        factor = _EvidenceOrComputeFactor(spec)
        row = _daily_pro_row(ctx, ts_code, as_of)
        if not row or row.get("close_qfq") is None or not row.get("ma_qfq_5"):
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        close_qfq = float(row["close_qfq"])
        ma5 = float(row["ma_qfq_5"])
        if ma5 <= 0:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        return factor.make_observation(
            ts_code=ts_code,
            trade_date=as_of,
            value=round(close_qfq / ma5 - 1.0, 6),
            source_refs=("stock_stk_factor_pro:close_qfq", "stock_stk_factor_pro:ma_qfq_5"),
            inputs={"close_qfq": close_qfq, "ma_qfq_5": ma5},
        )

    return _compute


def _pro_field_point(
    spec: FactorSpec, column: str
) -> Callable[[FactorContext, str, dt.date], FactorObservation]:
    def _compute(ctx: FactorContext, ts_code: str, as_of: dt.date) -> FactorObservation:
        factor = _EvidenceOrComputeFactor(spec)
        row = _daily_pro_row(ctx, ts_code, as_of)
        val = _parse_float(row.get(column)) if row else None
        if val is None:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        return factor.make_observation(
            ts_code=ts_code,
            trade_date=as_of,
            value=val,
            source_refs=(f"stock_stk_factor_pro:{column}",),
            inputs={column: val},
        )

    return _compute


def _pro_table_columns(ctx: FactorContext) -> set[str]:
    """Return the set of columns present on `stock_stk_factor_pro` (cached per context).

    Schema drift is expected: production owns the full 261-column factor table while
    lightweight test fixtures and cached DBs create only a subset. Callers must
    intersect their desired columns with this set to avoid DuckDB binder errors.
    """
    if ctx.con is None:
        return set()

    def _fetch():
        rows = ctx.con.execute(
            "SELECT column_name FROM duckdb_columns() WHERE table_name = 'stock_stk_factor_pro'"
        ).fetchall()
        return {str(row[0]) for row in rows}

    return ctx.cached(("pro_columns",), _fetch)


def _pro_columns_row(
    ctx: FactorContext,
    ts_code: str,
    as_of: dt.date,
    columns: Sequence[str],
) -> dict[str, Any] | None:
    """Fetch selected columns from `stock_stk_factor_pro` for one row, schema-safe."""
    if ctx.con is None:
        return None
    available = _pro_table_columns(ctx)
    wanted = tuple(col for col in columns if col in available)
    if not wanted:
        return None

    def _fetch():
        select_sql = ", ".join(wanted)
        cur = ctx.con.execute(
            f"""
            SELECT {select_sql}
            FROM stock_stk_factor_pro
            WHERE ts_code = ? AND trade_date = ?
            LIMIT 1
            """,
            [ts_code, as_of],
        )
        row = cur.fetchone()
        if not row:
            return None
        return dict(zip(wanted, row))

    return ctx.cached(("pro_columns_row", ts_code, as_of, wanted), _fetch)


def _pro_columns_panel(
    spec: FactorSpec,
    column_expr: str,
    required_columns: Sequence[str],
) -> Callable[[FactorContext, Sequence[dt.date], Sequence[str]], pl.DataFrame]:
    """Panel over precomputed columns, returning empty when the schema lacks them."""

    def _runner(
        ctx: FactorContext,
        dates: Sequence[dt.date],
        universe: Sequence[str],
    ) -> pl.DataFrame:
        if ctx.con is None or not dates or not universe:
            return empty_factor_panel()
        available = _pro_table_columns(ctx)
        if any(col not in available for col in required_columns):
            return empty_factor_panel()
        date_list = sorted(set(dates))
        sym_list = sorted(set(universe))
        date_ph = ",".join("?" for _ in date_list)
        sym_ph = ",".join("?" for _ in sym_list)
        sql = f"""
            SELECT
                ts_code,
                trade_date,
                CAST({column_expr} AS DOUBLE) AS value
            FROM stock_stk_factor_pro
            WHERE trade_date IN ({date_ph})
              AND ts_code IN ({sym_ph})
        """
        cur = ctx.con.execute(sql, [*date_list, *sym_list])
        rows = cur.fetchall()
        if not rows:
            return empty_factor_panel()
        records = []
        for code, day, val in rows:
            num = _parse_float(val)
            records.append(
                {
                    "ts_code": str(code),
                    "trade_date": day,
                    "available_on": day,
                    "factor_id": spec.factor_id,
                    "factor_version": spec.version,
                    "value": num,
                    "label": None,
                    "status": "ok" if num is not None else "missing",
                }
            )
        return pl.DataFrame(records, schema=FACTOR_PANEL_SCHEMA)

    return _runner


def _pro_columns_field_point(
    spec: FactorSpec, column: str
) -> Callable[[FactorContext, str, dt.date], FactorObservation]:
    """Point lookup of a single precomputed column, schema-safe."""

    def _compute(ctx: FactorContext, ts_code: str, as_of: dt.date) -> FactorObservation:
        factor = _EvidenceOrComputeFactor(spec)
        row = _pro_columns_row(ctx, ts_code, as_of, (column,))
        val = _parse_float(row.get(column)) if row else None
        if val is None:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        return factor.make_observation(
            ts_code=ts_code,
            trade_date=as_of,
            value=val,
            source_refs=(f"stock_stk_factor_pro:{column}",),
            inputs={column: val},
        )

    return _compute


def _boll_pos_point(
    spec: FactorSpec,
) -> Callable[[FactorContext, str, dt.date], FactorObservation]:
    """Bollinger band position: 0=lower, 0.5=middle, 1.0=upper."""

    def _compute(ctx: FactorContext, ts_code: str, as_of: dt.date) -> FactorObservation:
        factor = _EvidenceOrComputeFactor(spec)
        row = _pro_columns_row(
            ctx, ts_code, as_of, ("close_qfq", "boll_lower_qfq", "boll_upper_qfq")
        )
        if not row:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        close = _parse_float(row.get("close_qfq"))
        lower = _parse_float(row.get("boll_lower_qfq"))
        upper = _parse_float(row.get("boll_upper_qfq"))
        if close is None or lower is None or upper is None or upper <= lower:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        pos = (close - lower) / (upper - lower)
        return factor.make_observation(
            ts_code=ts_code,
            trade_date=as_of,
            value=round(pos, 6),
            source_refs=(
                "stock_stk_factor_pro:close_qfq",
                "stock_stk_factor_pro:boll_lower_qfq",
                "stock_stk_factor_pro:boll_upper_qfq",
            ),
            inputs={"close_qfq": close, "boll_lower_qfq": lower, "boll_upper_qfq": upper},
        )

    return _compute


def _atr_pct_point(
    spec: FactorSpec,
) -> Callable[[FactorContext, str, dt.date], FactorObservation]:
    """Relative volatility: ATR / close."""

    def _compute(ctx: FactorContext, ts_code: str, as_of: dt.date) -> FactorObservation:
        factor = _EvidenceOrComputeFactor(spec)
        row = _pro_columns_row(ctx, ts_code, as_of, ("atr_qfq", "close_qfq"))
        if not row:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        atr = _parse_float(row.get("atr_qfq"))
        close = _parse_float(row.get("close_qfq"))
        if atr is None or close is None or close <= 0:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        return factor.make_observation(
            ts_code=ts_code,
            trade_date=as_of,
            value=round(atr / close, 6),
            source_refs=("stock_stk_factor_pro:atr_qfq", "stock_stk_factor_pro:close_qfq"),
            inputs={"atr_qfq": atr, "close_qfq": close},
        )

    return _compute


def _cycle_field_point(
    spec: FactorSpec,
    extractor: Callable[[sentiment_cycle.MarketCycle], tuple[float | None, str | None]],
) -> Callable[[FactorContext, str, dt.date], FactorObservation]:
    def _compute(ctx: FactorContext, ts_code: str, as_of: dt.date) -> FactorObservation:
        factor = _EvidenceOrComputeFactor(spec)
        cycle = _cycle_for(ctx, as_of)
        if cycle is None:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        num, label = extractor(cycle)
        return factor.make_observation(
            ts_code=ts_code,
            trade_date=as_of,
            value=num,
            label=label,
            source_refs=("stock_limit_list_ths:tag",),
            inputs={"trade_date": cycle.trade_date.isoformat(), "phase": cycle.phase},
        )

    return _compute


def _theme_mainline_point(
    spec: FactorSpec,
) -> Callable[[FactorContext, str, dt.date], FactorObservation]:
    def _compute(ctx: FactorContext, ts_code: str, as_of: dt.date) -> FactorObservation:
        factor = _EvidenceOrComputeFactor(spec)
        assessment = _theme_for(ctx, ts_code, as_of)
        if assessment is None:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        return factor.make_observation(
            ts_code=ts_code,
            trade_date=as_of,
            value=1.0 if assessment.is_mainline else 0.0,
            label="true" if assessment.is_mainline else "false",
            source_refs=("stock_limit_list_ths:lu_desc",),
            inputs={"matched": list(assessment.matched_mainlines)},
        )

    return _compute


def _fundamental_point(
    spec: FactorSpec,
    extractor: Callable[[fundamentals.Fundamentals], tuple[float | None, str | None]],
) -> Callable[[FactorContext, str, dt.date], FactorObservation]:
    def _compute(ctx: FactorContext, ts_code: str, as_of: dt.date) -> FactorObservation:
        factor = _EvidenceOrComputeFactor(spec)
        snap = _fundamentals_for(ctx, ts_code, as_of)
        if snap is None:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        num, label = extractor(snap)
        if num is None and label is None:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        return factor.make_observation(
            ts_code=ts_code,
            trade_date=as_of,
            value=num,
            label=label,
            source_refs=("tushare.fundamentals",),
            inputs={"as_of": snap.as_of.isoformat()},
        )

    return _compute


def build_default_registry() -> FactorRegistry:
    """Create and populate the built-in deterministic seed factor registry."""
    reg = FactorRegistry()

    # ── Price / Volume / Momentum ──
    ret_20d_spec = FactorSpec(
        factor_id="ret_20d",
        name="20日区间涨幅",
        category="price_volume",
        unit="ratio",
        direction="higher_better",
        as_of_rule="trade_date <= as_of (close_qfq / close_qfq_t-20 - 1)",
        description="前复权收盘价近20个交易日涨幅（小数，如 0.15 表示 +15%）。",
        evidence_fields=("gain_20d", "ret_20d"),
    )
    reg.register(
        _EvidenceOrComputeFactor(
            ret_20d_spec,
            compute_from_ctx=_ret_20d_point(ret_20d_spec),
            panel_sql=_ret_20d_panel(ret_20d_spec),
        )
    )

    dist_ma5_spec = FactorSpec(
        factor_id="dist_ma5_pct",
        name="距5日均线偏离度",
        category="price_volume",
        unit="ratio",
        direction="higher_better",
        as_of_rule="trade_date <= as_of (close_qfq / ma_qfq_5 - 1)",
        description="前复权收盘价相对5日均线的偏离比例（小数，如 -0.03 表示低于MA5 3%）。",
        evidence_fields=("dist_ma5_pct",),
    )
    reg.register(
        _EvidenceOrComputeFactor(
            dist_ma5_spec,
            compute_from_ctx=_dist_ma5_point(dist_ma5_spec),
            panel_sql=_pro_column_panel(
                dist_ma5_spec,
                "CASE WHEN ma_qfq_5 > 0 THEN close_qfq / ma_qfq_5 - 1.0 ELSE NULL END",
            ),
        )
    )

    turnover_spec = FactorSpec(
        factor_id="turnover_rate",
        name="当日换手率",
        category="price_volume",
        unit="pct",
        direction="regime",
        as_of_rule="trade_date <= as_of (stock_stk_factor_pro.turnover_rate)",
        description="当日成交换手率（百分比）。",
        evidence_fields=("turnover_rate",),
    )
    reg.register(
        _EvidenceOrComputeFactor(
            turnover_spec,
            compute_from_ctx=_pro_field_point(turnover_spec, "turnover_rate"),
            panel_sql=_pro_column_panel(turnover_spec, "turnover_rate"),
        )
    )

    vol_ratio_spec = FactorSpec(
        factor_id="volume_ratio",
        name="量比",
        category="price_volume",
        unit="ratio",
        direction="regime",
        as_of_rule="trade_date <= as_of (stock_stk_factor_pro.volume_ratio)",
        description="当日成交量相对近期均量的比值。",
        evidence_fields=("volume_ratio",),
    )
    reg.register(
        _EvidenceOrComputeFactor(
            vol_ratio_spec,
            compute_from_ctx=_pro_field_point(vol_ratio_spec, "volume_ratio"),
            panel_sql=_pro_column_panel(vol_ratio_spec, "volume_ratio"),
        )
    )

    # ── Semantic Technical Indicators (candidate) ──
    # High-interpretability precomputed indicators for A-share reflection / screening.
    # Registered as candidates so evolution experiments must promote them explicitly.
    for fid, name, column, unit, direction, desc in (
        (
            "bias_6",
            "6日乖离率",
            "bias1_qfq",
            "pct",
            "regime",
            "收盘价相对6日均线的乖离率，衡量短线超买/超卖与追高风险。",
        ),
        (
            "bias_12",
            "12日乖离率",
            "bias2_qfq",
            "pct",
            "regime",
            "收盘价相对12日均线的乖离率，衡量中期偏离与均值回归空间。",
        ),
        (
            "macd_hist",
            "MACD柱状线",
            "macd_qfq",
            "ratio",
            "higher_better",
            "MACD 柱状线（DIF-DEA），正值走强、负值走弱，衡量动能方向。",
        ),
        (
            "rsi_6",
            "6日相对强弱指标",
            "rsi_qfq_6",
            "pct",
            "regime",
            "RSI(6) 短线相对强弱，超买（>80）与超卖（<20）区间提示反转风险。",
        ),
        (
            "rsi_12",
            "12日相对强弱指标",
            "rsi_qfq_12",
            "pct",
            "regime",
            "RSI(12) 中期相对强弱，用于确认超买超卖与动能强弱。",
        ),
        (
            "kdj_j",
            "KDJ-J值",
            "kdj_qfq",
            "pct",
            "regime",
            "KDJ 的 J 值，超买超卖灵敏度高，用于识别短线极值与拐点。",
        ),
        (
            "dmi_adx",
            "趋向指标ADX",
            "dmi_adx_qfq",
            "pct",
            "higher_better",
            "ADX 衡量趋势强度，数值越高代表单边趋势越明确。",
        ),
        (
            "mfi_14",
            "资金流量指标MFI",
            "mfi_qfq",
            "pct",
            "regime",
            "MFI 结合价格与成交量衡量资金流入强度与超买超卖。",
        ),
        (
            "vr_26",
            "成交量比率VR",
            "vr_qfq",
            "pct",
            "regime",
            "VR 衡量26日量能强弱，反映资金参与度与量价配合。",
        ),
        (
            "updays",
            "连涨天数",
            "updays",
            "days",
            "regime",
            "连续上涨天数，衡量短线强度与过热风险。",
        ),
        (
            "topdays",
            "高位持续天数",
            "topdays",
            "days",
            "regime",
            "创近期新高后的持续天数，衡量高位强势与见顶风险。",
        ),
    ):
        spec = FactorSpec(
            factor_id=fid,
            name=name,
            category="price_volume",
            status="candidate",
            unit=unit,
            direction=direction,
            as_of_rule=f"trade_date <= as_of (stock_stk_factor_pro.{column})",
            description=desc,
            evidence_fields=(fid, column),
        )
        reg.register(
            _EvidenceOrComputeFactor(
                spec,
                compute_from_ctx=_pro_columns_field_point(spec, column),
                panel_sql=_pro_columns_panel(spec, column, (column,)),
            )
        )

    boll_pos_spec = FactorSpec(
        factor_id="boll_pos",
        name="布林带位置",
        category="price_volume",
        status="candidate",
        unit="ratio",
        direction="regime",
        as_of_rule=(
            "trade_date <= as_of ((close_qfq - boll_lower_qfq) / (boll_upper_qfq - boll_lower_qfq))"
        ),
        description="收盘价在布林带中的相对位置：0=下轨，0.5=中轨，1.0=上轨。",
        evidence_fields=("boll_pos", "close_qfq", "boll_lower_qfq", "boll_upper_qfq"),
    )
    reg.register(
        _EvidenceOrComputeFactor(
            boll_pos_spec,
            compute_from_ctx=_boll_pos_point(boll_pos_spec),
            panel_sql=_pro_columns_panel(
                boll_pos_spec,
                "CASE WHEN boll_upper_qfq > boll_lower_qfq "
                "THEN (close_qfq - boll_lower_qfq) / (boll_upper_qfq - boll_lower_qfq) "
                "ELSE NULL END",
                ("close_qfq", "boll_lower_qfq", "boll_upper_qfq"),
            ),
        )
    )

    atr_pct_spec = FactorSpec(
        factor_id="atr_pct",
        name="相对波动率ATR%",
        category="price_volume",
        status="candidate",
        unit="ratio",
        direction="lower_better",
        as_of_rule="trade_date <= as_of (atr_qfq / close_qfq)",
        description="日均真实波幅占股价比例（ATR/收盘价），衡量个股相对波动风险。",
        evidence_fields=("atr_pct", "atr_qfq", "close_qfq"),
    )
    reg.register(
        _EvidenceOrComputeFactor(
            atr_pct_spec,
            compute_from_ctx=_atr_pct_point(atr_pct_spec),
            panel_sql=_pro_columns_panel(
                atr_pct_spec,
                "CASE WHEN close_qfq > 0 THEN atr_qfq / close_qfq ELSE NULL END",
                ("atr_qfq", "close_qfq"),
            ),
        )
    )

    # ── Market Sentiment Cycle ──
    mkt_phase_spec = FactorSpec(
        factor_id="mkt_phase",
        name="市场情绪周期阶段",
        category="sentiment",
        scope="market",
        unit="enum",
        direction="regime",
        as_of_rule="trade_date <= as_of (stock_limit_list_ths)",
        description="情绪周期四阶段：ebb(0)/launch(1)/diffuse(2)/climax(3)。",
        evidence_fields=("mkt_phase",),
        categories=MARKET_PHASES,
    )
    reg.register(
        _EvidenceOrComputeFactor(
            mkt_phase_spec,
            compute_from_ctx=_cycle_field_point(
                mkt_phase_spec,
                lambda c: (float(MARKET_PHASES.index(c.phase)), c.phase),
            ),
            value_transform=_phase_transform,
        )
    )

    mkt_lu_spec = FactorSpec(
        factor_id="mkt_limit_up_count",
        name="全市场涨停家数",
        category="sentiment",
        scope="market",
        unit="count",
        direction="regime",
        as_of_rule="trade_date <= as_of (stock_limit_list_ths)",
        description="当日全市场涨停股数量。",
        evidence_fields=("mkt_limit_up_count",),
    )
    reg.register(
        _EvidenceOrComputeFactor(
            mkt_lu_spec,
            compute_from_ctx=_cycle_field_point(
                mkt_lu_spec, lambda c: (float(c.limit_up_count), None)
            ),
        )
    )

    mkt_board_spec = FactorSpec(
        factor_id="mkt_max_board",
        name="全市场最高连板高度",
        category="sentiment",
        scope="market",
        unit="boards",
        direction="regime",
        as_of_rule="trade_date <= as_of (stock_limit_list_ths)",
        description="当日全市场最高连板数。",
        evidence_fields=("mkt_max_board",),
    )
    reg.register(
        _EvidenceOrComputeFactor(
            mkt_board_spec,
            compute_from_ctx=_cycle_field_point(
                mkt_board_spec, lambda c: (float(c.max_board), None)
            ),
        )
    )

    # ── Theme Mainline ──
    theme_mainline_spec = FactorSpec(
        factor_id="theme_is_mainline",
        name="是否命中市场主线题材",
        category="theme",
        unit="bool",
        direction="higher_better",
        as_of_rule="trade_date <= as_of (T+0题材标签 vs 当日涨停主线)",
        description="标的所属题材是否命中当日涨停资金合力主线。",
        evidence_fields=("theme_is_mainline",),
        categories=("false", "true"),
    )
    reg.register(
        _EvidenceOrComputeFactor(
            theme_mainline_spec,
            compute_from_ctx=_theme_mainline_point(theme_mainline_spec),
            value_transform=_bool_transform,
        )
    )

    # ── Short-term Leader & Multi-day Rebound Factors (Yangjia / Zuoshou) ──
    rebound_spec = FactorSpec(
        factor_id="rebound_confirmed",
        name="多日弱转强反包确认",
        category="price_volume",
        unit="bool",
        direction="higher_better",
        as_of_rule="trade_date <= as_of (close_qfq >= prior break_open)",
        description="当日收盘价是否反包前期分歧断板阴线开盘价并收阳走强（作手新一核心信号）。",
        evidence_fields=("rebound_confirmed",),
        categories=("false", "true"),
    )
    reg.register(_EvidenceOrComputeFactor(rebound_spec, value_transform=_bool_transform))

    for fid, name, cat, unit, direction, desc, ev_fields in (
        (
            "board_height",
            "连板高度",
            "sentiment",
            "boards",
            "higher_better",
            "标的高辨识度连板高度（来自同花顺涨停池 tag）。",
            ("board_height", "max_board"),
        ),
        (
            "recent_lu_count",
            "近期涨停次数",
            "sentiment",
            "count",
            "higher_better",
            "近窗口内涨停次数，用于识别高人气龙头基因。",
            ("recent_lu_count",),
        ),
        (
            "rebound_over_break_pct",
            "反包断板开盘价幅度",
            "price_volume",
            "pct",
            "higher_better",
            "当日收盘价高于前期分歧断板阴线开盘价的百分比。",
            ("rebound_over_break_pct",),
        ),
        (
            "pct_chg",
            "当日涨跌幅",
            "price_volume",
            "pct",
            "regime",
            "标的当日涨跌幅（百分比）。",
            ("pct_chg",),
        ),
        (
            "pb",
            "市净率 PB",
            "fundamental",
            "x",
            "lower_better",
            "当日市净率 PB，用于金融/周期/破净估值锚。",
            ("pb", "fund_pb"),
        ),
        (
            "pb_quantile_5y",
            "PB近5年分位数",
            "fundamental",
            "pct",
            "lower_better",
            "当前 PB 在近 5 年历史区间中的分位（0-100，越低越便宜）。",
            ("pb_quantile_5y", "fund_pb_quantile_5y"),
        ),
        (
            "dv_ttm",
            "滚动股息率",
            "fundamental",
            "pct",
            "higher_better",
            "当日滚动股息率（百分比）。",
            ("dv_ttm", "fund_dv_ttm_pct"),
        ),
        (
            "fcf_yield_pct",
            "自由现金流收益率",
            "fundamental",
            "pct",
            "higher_better",
            "自由现金流占总市值比例（百分比，FCF / 总市值）。",
            ("fcf_yield_pct", "fund_fcf_yield_pct"),
        ),
        (
            "peg",
            "市盈率相对盈利增长比率 PEG",
            "fundamental",
            "ratio",
            "lower_better",
            "PE_TTM / 3-5 年归母净利润复合增速。",
            ("peg", "fund_peg"),
        ),
    ):
        spec = FactorSpec(
            factor_id=fid,
            name=name,
            category=cat,
            unit=unit,
            direction=direction,
            as_of_rule="trade_date <= as_of",
            description=desc,
            evidence_fields=ev_fields,
        )
        if fid in ("pb", "dv_ttm"):
            reg.register(
                _EvidenceOrComputeFactor(
                    spec,
                    compute_from_ctx=_pro_field_point(spec, fid),
                    panel_sql=_pro_column_panel(spec, fid),
                )
            )
        else:
            reg.register(_EvidenceOrComputeFactor(spec))

    # ── Fundamental / Valuation ──
    pe_ttm_spec = FactorSpec(
        factor_id="pe_ttm",
        name="滚动市盈率 PE(TTM)",
        category="fundamental",
        unit="x",
        direction="lower_better",
        as_of_rule="trade_date <= as_of",
        description="当日滚动市盈率 PE(TTM)。",
        evidence_fields=("current_pe", "pe_ttm"),
    )
    reg.register(
        _EvidenceOrComputeFactor(
            pe_ttm_spec,
            compute_from_ctx=_pro_field_point(pe_ttm_spec, "pe_ttm"),
            panel_sql=_pro_column_panel(pe_ttm_spec, "pe_ttm"),
        )
    )

    pe_q5_spec = FactorSpec(
        factor_id="pe_quantile_5y",
        name="PE近5年分位数",
        category="fundamental",
        unit="pct",
        direction="lower_better",
        as_of_rule="trade_date <= as_of (近5年同口径PE分位)",
        description="当前 PE 在近 5 年历史区间中的分位（0-100，越低越便宜）。",
        evidence_fields=("pe_quantile_5y", "fund_pe_quantile_5y"),
    )

    def _pe_quantile_from_ctx(
        ctx: FactorContext, ts_code: str, as_of: dt.date
    ) -> FactorObservation:
        factor = _EvidenceOrComputeFactor(pe_q5_spec)
        snap = _fundamentals_for(ctx, ts_code, as_of)
        val = _parse_float(snap.pe_quantile_5y) if snap is not None else None
        if val is None and ctx.fundamentals_fetcher is not None:
            try:
                val = _parse_float(fundamentals.pe_quantile(ts_code, as_of))
            except (fundamentals.Unavailable, RuntimeError, ValueError):
                val = None
        if val is None:
            return factor.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        return factor.make_observation(
            ts_code=ts_code,
            trade_date=as_of,
            value=val,
            source_refs=("tushare.daily_basic:pe_quantile_5y",),
            inputs={"as_of": as_of.isoformat()},
        )

    reg.register(
        _EvidenceOrComputeFactor(
            pe_q5_spec,
            compute_from_ctx=_pe_quantile_from_ctx,
            value_transform=lambda raw: (_parse_float(raw), None),
        )
    )

    net_margin_spec = FactorSpec(
        factor_id="net_margin",
        name="净利率",
        category="fundamental",
        frequency="quarterly",
        unit="pct",
        direction="higher_better",
        as_of_rule="ann_date <= as_of (tushare.fina_indicator)",
        description="最新已公告财报净利率（百分比）。",
        evidence_fields=("net_margin", "fund_netprofit_margin_pct", "fund_net_margin"),
    )
    reg.register(
        _EvidenceOrComputeFactor(
            net_margin_spec,
            compute_from_ctx=_fundamental_point(
                net_margin_spec,
                lambda s: (_parse_float((s.latest or {}).get("netprofit_margin")), None),
            ),
        )
    )

    debt_spec = FactorSpec(
        factor_id="debt_to_assets",
        name="资产负债率",
        category="fundamental",
        frequency="quarterly",
        unit="pct",
        direction="lower_better",
        as_of_rule="ann_date <= as_of (tushare.fina_indicator)",
        description="最新已公告财报资产负债率（百分比）。",
        evidence_fields=("debt_to_assets", "fund_debt_to_assets_pct", "fund_debt_to_assets"),
    )
    reg.register(
        _EvidenceOrComputeFactor(
            debt_spec,
            compute_from_ctx=_fundamental_point(
                debt_spec,
                lambda s: (_parse_float((s.latest or {}).get("debt_to_assets")), None),
            ),
        )
    )

    fcf_spec = FactorSpec(
        factor_id="fcf_value",
        name="自由现金流",
        category="fundamental",
        frequency="quarterly",
        unit="cny",
        direction="higher_better",
        as_of_rule="ann_date <= as_of (operating_cash_flow - capex)",
        description="最新已公告经营现金流净额减去资本开支（元）。",
        evidence_fields=("fcf_value", "fund_fcf"),
    )

    def _fcf_from_snap(snap: fundamentals.Fundamentals) -> tuple[float | None, str | None]:
        if snap.fcf is not None:
            return _parse_float(snap.fcf), None
        if snap.operating_cash_flow is not None and snap.capital_expenditure is not None:
            return _parse_float(snap.operating_cash_flow - snap.capital_expenditure), None
        return None, None

    reg.register(
        _EvidenceOrComputeFactor(
            fcf_spec,
            compute_from_ctx=_fundamental_point(fcf_spec, _fcf_from_snap),
        )
    )

    roe_cnt_spec = FactorSpec(
        factor_id="roe_5y_pass_cnt",
        name="近5年ROE达标年数",
        category="fundamental",
        frequency="quarterly",
        unit="years",
        direction="higher_better",
        as_of_rule="ann_date <= as_of (连续5个已完成年报 ROE > 15%)",
        description="近 5 个连续已完成年报中 ROE > 15% 的年份数。",
        evidence_fields=("roe_5y_pass_cnt", "fund_roe_5y_pass"),
    )

    def _roe_cnt_from_snap(snap: fundamentals.Fundamentals) -> tuple[float | None, str | None]:
        roes = snap.annual_roe(5)
        if not roes:
            return None, None
        return float(sum(1 for value in roes if value > 15)), None

    reg.register(
        _EvidenceOrComputeFactor(
            roe_cnt_spec,
            compute_from_ctx=_fundamental_point(roe_cnt_spec, _roe_cnt_from_snap),
            value_transform=lambda raw: (_parse_float(raw), None),
        )
    )

    div_spec = FactorSpec(
        factor_id="dividend_consecutive_years",
        name="连续现金分红年数",
        category="fundamental",
        frequency="quarterly",
        unit="years",
        direction="higher_better",
        as_of_rule="ann_date <= as_of (已实施现金分红)",
        description="最近连续实施现金分红的年度数量。",
        evidence_fields=("fund_dividend_years", "dividend_consecutive_years"),
    )

    def _dividend_from_snap(snap: fundamentals.Fundamentals) -> tuple[float | None, str | None]:
        if "dividend" in snap.failed:
            return None, None
        return float(snap.dividend_years), None

    reg.register(
        _EvidenceOrComputeFactor(
            div_spec,
            compute_from_ctx=_fundamental_point(div_spec, _dividend_from_snap),
        )
    )

    return reg


DEFAULT_REGISTRY = build_default_registry()
