"""Controlled expression factors built on top of ``akquant.factor``.

The module turns a small, auditable expression language into first-class
:class:`stock_desk.factors.models.Factor` objects.  Expressions are parsed with
:mod:`ast`, validated against the operator whitelist exported by
``akquant.factor.ops.OPS_MAP`` and executed by
``akquant.factor.FactorEngine`` against the read-only
``stock_stk_factor_pro`` table.

Safety invariants
-----------------
* Only whitelisted AST nodes and operator names are accepted.
* ``Delay`` / ``Delta`` / ``Ts_*(..., n)`` window arguments must be positive
  integer literals, so an expression can never shift into the future.
* Panel data is loaded strictly with ``trade_date <= max(dates)``; rows after
  the requested horizon can never influence a value.
* Cross-sectional operators are refused for single-point evaluation because a
  single symbol has no meaningful cross-section.
"""

from __future__ import annotations

import ast
import datetime as dt
import re
from collections.abc import Sequence
from dataclasses import dataclass

import duckdb
import polars as pl
from akquant.factor import ExpressionParser, FactorEngine
from akquant.factor.ops import OP_CATEGORY, OPS_MAP

from stock_desk.factors.models import (
    FACTOR_PANEL_SCHEMA,
    Factor,
    FactorContext,
    FactorObservation,
    FactorSpec,
    empty_factor_panel,
)

_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")

# Only nodes the akquant expression language (and our safety rules) need.
_ALLOWED_NODES: frozenset[type] = frozenset(
    {
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        ast.Name,
        ast.Constant,
        ast.Compare,
        ast.BoolOp,
        ast.IfExp,
        ast.Load,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.Mod,
        ast.BitAnd,
        ast.BitOr,
        ast.And,
        ast.Or,
        ast.USub,
        ast.UAdd,
        ast.Not,
        ast.Invert,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
        ast.Eq,
        ast.NotEq,
    }
)

# Base quote / liquidity / valuation fields that live in stock_stk_factor_pro.
_BASE_COLUMNS: frozenset[str] = frozenset(
    {
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "change",
        "pct_chg",
        "vol",
        "volume",
        "amount",
        "turnover_rate",
        "turnover_rate_f",
        "volume_ratio",
        "pe",
        "pe_ttm",
        "pb",
        "ps",
        "ps_ttm",
        "dv_ratio",
        "dv_ttm",
        "total_share",
        "float_share",
        "free_share",
        "total_mv",
        "circ_mv",
        "adj_factor",
        "industry",
    }
)

# Operator names are matched case-insensitively and normalised to the exact
# spelling inside ``OPS_MAP`` so the akquant parser accepts them.
_CANONICAL_OPS: dict[str, str] = {name.lower(): name for name in OPS_MAP}

# Safe aliases that resolve to existing OPS_MAP entries.  They add no new
# capability; they merely spell the cross-sectional family the way factor
# researchers usually type it.
_OP_ALIASES: dict[str, str] = {
    "cs_rank": "Rank",
    "cs_scale": "Scale",
    "cs_standardize": "Standardize",
    "cs_zscore": "ZScore",
    "cs_winsorize": "Winsorize",
    "cs_winsorize_quantile": "WinsorizeQuantile",
    "cs_neutralize": "Neutralize",
    "cs_indneutralize": "IndNeutralize",
}

# Operators whose final positional argument is a rolling window.
_TS_WINDOW_OPS: frozenset[str] = frozenset(
    {
        "ts_mean",
        "mean",
        "ts_std",
        "std",
        "ts_max",
        "max",
        "ts_min",
        "min",
        "ts_sum",
        "sum",
        "ts_corr",
        "corr",
        "ts_cov",
        "cov",
        "ts_rank",
        "ts_argmax",
        "argmax",
        "ts_argmin",
        "argmin",
    }
)

# Operators whose lag argument sits at a fixed index and must never be <= 0.
_LAG_ARG_INDEX: dict[str, int] = {"delay": 1, "ref": 1, "delta": 1}

_CS_CANONICAL_OPS: frozenset[str] = frozenset(
    name for name, category in OP_CATEGORY.items() if category == "CS"
)


def _resolve_op(name: str) -> str | None:
    low = name.lower()
    canonical = _CANONICAL_OPS.get(low)
    if canonical is not None:
        return canonical
    return _OP_ALIASES.get(low)


def _is_cross_sectional(name: str) -> bool:
    canonical = _resolve_op(name)
    return canonical is not None and canonical in _CS_CANONICAL_OPS


def _is_allowed_column(name: str) -> bool:
    if name in _BASE_COLUMNS:
        return True
    # Forward/backward adjusted prices and derived indicators such as
    # ``bias1_qfq`` / ``ma_qfq_20`` are accepted by suffix convention.
    return "_qfq" in name or "_bfq" in name


def expression_metadata() -> dict[str, object]:
    """Return public metadata describing allowed expression columns and operators."""
    return {
        "base_columns": sorted(_BASE_COLUMNS),
        "column_suffixes": ["_qfq", "_bfq"],
        "column_suffix_note": (
            "Columns containing '_qfq' (forward-adjusted) or '_bfq' (backward-adjusted), "
            "such as close_qfq, bias1_qfq, or ma_qfq_20, are also accepted."
        ),
        "operators": sorted(set(_CANONICAL_OPS.values()) | set(_OP_ALIASES)),
    }


def _require_positive_window(args: Sequence[ast.expr], index: int, op: str) -> None:
    if index < 0 or index >= len(args):
        raise ValueError(f"{op} requires a positive integer window argument")
    arg = args[index]
    if (
        not isinstance(arg, ast.Constant)
        or isinstance(arg.value, bool)
        or not isinstance(arg.value, int)
    ):
        # Expression validation intentionally reports every rejection as
        # ValueError so callers have one failure mode to handle.
        raise ValueError(  # noqa: TRY004
            f"{op} window/lag must be an integer literal, got {ast.unparse(arg)!r}"
        )
    if arg.value < 1:
        raise ValueError(f"{op} window/lag must be >= 1 to prevent look-ahead, got {arg.value}")


class _FunctionNormalizer(ast.NodeTransformer):
    """Rewrite case-insensitive operator names to their canonical OPS_MAP spelling."""

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name):
            canonical = _resolve_op(node.func.id)
            if canonical is not None:
                node.func.id = canonical
        return node


@dataclass(frozen=True)
class _ExpressionAnalysis:
    normalized: str
    referenced_columns: tuple[str, ...]
    uses_cross_section: bool
    function_names: tuple[str, ...]


def _analyze_expression(expr_str: str) -> _ExpressionAnalysis:
    """Parse, safety-check and canonicalise one expression string."""
    if not isinstance(expr_str, str) or not expr_str.strip():
        raise ValueError("expression must be a non-empty string")
    text = expr_str.strip()
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression syntax: {text!r}") from exc

    calls: list[ast.Call] = []
    func_node_ids: set[int] = set()
    for node in ast.walk(tree):
        if type(node) not in _ALLOWED_NODES:
            raise ValueError(f"expression node type not allowed: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("only simple function calls are allowed")  # noqa: TRY004
            if node.keywords:
                raise ValueError("keyword arguments are not supported by factor expressions")
            op_name = node.func.id
            if _resolve_op(op_name) is None:
                raise ValueError(f"function not in OPS_MAP whitelist: {op_name}")
            low = op_name.lower()
            if low in _TS_WINDOW_OPS:
                _require_positive_window(node.args, len(node.args) - 1, op_name)
            if low in _LAG_ARG_INDEX:
                _require_positive_window(node.args, _LAG_ARG_INDEX[low], op_name)
            calls.append(node)
            func_node_ids.add(id(node.func))

    columns = sorted(
        {
            node.id.lower()
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and id(node) not in func_node_ids
        }
    )
    for column in columns:
        if not _IDENTIFIER_RE.fullmatch(column):
            raise ValueError(f"invalid column identifier: {column!r}")
        if not _is_allowed_column(column):
            raise ValueError(f"column not in allowed factor field whitelist: {column}")

    normalized = ast.unparse(_FunctionNormalizer().visit(ast.parse(text, mode="eval"))).strip()
    # Final gate: akquant must be able to parse the canonical expression.
    ExpressionParser().parse(normalized)

    return _ExpressionAnalysis(
        normalized=normalized,
        referenced_columns=tuple(columns),
        uses_cross_section=any(_is_cross_sectional(call.func.id) for call in calls),
        function_names=tuple(sorted({call.func.id for call in calls})),
    )


def validate_expression(expr_str: str) -> frozenset[str]:
    """Validate ``expr_str`` and return the referenced column set.

    Raises ``ValueError`` for disallowed AST nodes, unknown operators,
    non-positive rolling/lag windows, unknown columns, or expressions that
    akquant itself cannot parse.
    """
    return frozenset(_analyze_expression(expr_str).referenced_columns)


class ExpressionFactor(Factor):
    """A deterministic factor defined by a controlled akquant expression string."""

    def __init__(
        self,
        spec: FactorSpec,
        expression: str,
        hypothesis: str,
        source_columns: tuple[str, ...] | None = None,
        lookback_days: int = 30,
    ) -> None:
        if len(hypothesis.strip()) < 4:
            raise ValueError("hypothesis must describe the financial rationale (min length 4)")
        if lookback_days < 0:
            raise ValueError("lookback_days must be >= 0")

        analysis = _analyze_expression(expression)

        if source_columns is not None:
            normalized_source = tuple(
                dict.fromkeys(column.strip().lower() for column in source_columns)
            )
            for column in normalized_source:
                if not _IDENTIFIER_RE.fullmatch(column) or not _is_allowed_column(column):
                    raise ValueError(f"source column not allowed: {column!r}")
            missing = set(analysis.referenced_columns) - set(normalized_source)
            if missing:
                raise ValueError(
                    f"source_columns must cover all referenced columns: {sorted(missing)}"
                )
        else:
            normalized_source = analysis.referenced_columns

        # Expression factors start as candidates until an independent review
        # promotes them; active specs are downgraded rather than silently kept.
        resolved_spec = spec
        if spec.status == "active":
            resolved_spec = spec.model_copy(update={"status": "candidate"})
        super().__init__(resolved_spec)

        self.expression = expression.strip()
        self.normalized_expression = analysis.normalized
        self.hypothesis = hypothesis.strip()
        self.source_columns = tuple(normalized_source)
        self.lookback_days = lookback_days
        self.uses_cross_section = analysis.uses_cross_section

    # ── data access ───────────────────────────────────────────────────

    def _load_expression_frame(
        self,
        con: duckdb.DuckDBPyConnection,
        dates: Sequence[dt.date],
        universe: Sequence[str],
    ) -> pl.DataFrame | None:
        date_list = sorted(set(dates))
        symbols = sorted(set(universe))
        min_date, max_date = date_list[0], date_list[-1]
        in_placeholders = ",".join("?" for _ in symbols)

        cast_columns = "".join(
            f', CAST("{column}" AS DOUBLE) AS "{column}"' for column in self.source_columns
        )
        projection = ", ".join(["symbol", "date", *(f'"{c}"' for c in self.source_columns)])

        interval_row = con.execute(
            f"""
            SELECT COUNT(DISTINCT trade_date)
            FROM stock_stk_factor_pro
            WHERE trade_date >= ? AND trade_date <= ? AND ts_code IN ({in_placeholders})
            """,
            [min_date, max_date, *symbols],
        ).fetchone()
        interval_days = int(interval_row[0]) if interval_row and interval_row[0] else 0
        # Keep every row inside [min_date, max_date] plus ``lookback_days``
        # rows before the window so the earliest requested date has history.
        rank_limit = max(1, self.lookback_days) + interval_days

        sql = f"""
            WITH src AS (
                SELECT ts_code AS symbol, trade_date AS date{cast_columns}
                FROM stock_stk_factor_pro
                WHERE trade_date <= ? AND ts_code IN ({in_placeholders})
            ),
            ranked AS (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date DESC) AS _rn
                FROM src
            )
            SELECT {projection}
            FROM ranked
            WHERE _rn <= ?
            ORDER BY symbol, date
        """
        cursor = con.execute(sql, [max_date, *symbols, rank_limit])
        column_names = [description[0] for description in cursor.description]
        rows = cursor.fetchall()
        if not rows:
            return None

        schema: dict[str, pl.DataType] = {"symbol": pl.Utf8, "date": pl.Date}
        for column in self.source_columns:
            schema[column] = pl.Float64
        return pl.DataFrame(rows, schema=schema, orient="row", strict=False).select(column_names)

    # ── Factor protocol ───────────────────────────────────────────────

    def compute_panel(
        self,
        ctx: FactorContext,
        dates: Sequence[dt.date],
        universe: Sequence[str],
    ) -> pl.DataFrame:
        if ctx.con is None or not dates or not universe:
            return empty_factor_panel()

        date_list = sorted(set(dates))
        frame = self._load_expression_frame(ctx.con, date_list, universe)
        if frame is None or frame.is_empty():
            return empty_factor_panel()

        # The engine must see the lookback rows, so start at the earliest
        # loaded date rather than the earliest requested date.
        loaded_start = frame["date"].min()
        if not isinstance(loaded_start, dt.date):
            return empty_factor_panel()
        engine = FactorEngine(catalog=None)  # catalog is unused by run_on_data
        computed = engine.run_on_data(
            frame,
            self.normalized_expression,
            start_date=loaded_start.isoformat(),
            end_date=date_list[-1].isoformat(),
        )
        if computed.is_empty():
            return empty_factor_panel()

        wanted = set(date_list)
        computed = computed.filter(pl.col("date").cast(pl.Date).is_in(list(wanted)))
        if computed.is_empty():
            return empty_factor_panel()

        finite_value = pl.col("factor_value").is_not_null() & pl.col("factor_value").is_finite()
        prepared = computed.select(
            pl.col("symbol").cast(pl.Utf8).alias("ts_code"),
            pl.col("date").cast(pl.Date).alias("trade_date"),
            pl.when(finite_value)
            .then(pl.col("factor_value").cast(pl.Float64))
            .otherwise(None)
            .alias("value"),
        ).with_columns(
            pl.col("trade_date").alias("available_on"),
            pl.lit(self.spec.factor_id, dtype=pl.Utf8).alias("factor_id"),
            pl.lit(self.spec.version, dtype=pl.Utf8).alias("factor_version"),
            pl.lit(None, dtype=pl.Utf8).alias("label"),
            pl.when(pl.col("value").is_not_null())
            .then(pl.lit("ok", dtype=pl.Utf8))
            .otherwise(pl.lit("missing", dtype=pl.Utf8))
            .alias("status"),
        )
        return prepared.select(list(FACTOR_PANEL_SCHEMA)).cast(FACTOR_PANEL_SCHEMA)

    def compute_point(
        self,
        ctx: FactorContext,
        ts_code: str,
        as_of: dt.date,
    ) -> FactorObservation:
        if self.uses_cross_section:
            return self.make_observation(
                ts_code=ts_code,
                trade_date=as_of,
                status="unavailable",
                source_refs=tuple(f"stock_stk_factor_pro:{c}" for c in self.source_columns),
                inputs={
                    "expression": self.expression,
                    "reason": "cross-sectional operator requires a full universe",
                },
            )

        panel = self.compute_panel(ctx, [as_of], [ts_code])
        if panel.is_empty():
            return self.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")

        row = panel.filter(pl.col("ts_code") == ts_code)
        if row.is_empty():
            return self.make_observation(ts_code=ts_code, trade_date=as_of, status="missing")
        value = row["value"][0]
        status = row["status"][0]
        return self.make_observation(
            ts_code=ts_code,
            trade_date=as_of,
            value=value,
            status=status,
            source_refs=tuple(f"stock_stk_factor_pro:{c}" for c in self.source_columns),
            inputs={"expression": self.expression, "hypothesis": self.hypothesis},
        )
