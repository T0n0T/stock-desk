"""Host-deterministic window splits and locked price panels."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import duckdb
import polars as pl
from pydantic import model_validator

from stock_desk.evolution.models import EvolutionModel


class EvolutionSplit(EvolutionModel):
    """Immutable non-overlapping Train / Val / Locked Holdout split."""

    train_start: dt.date
    train_end: dt.date
    val_start: dt.date
    val_end: dt.date
    holdout_start: dt.date
    holdout_end: dt.date
    all_dates: tuple[dt.date, ...]
    universe: tuple[str, ...]

    @model_validator(mode="after")
    def _validate_order_and_contents(self) -> EvolutionSplit:
        if not (
            self.train_start
            <= self.train_end
            < self.val_start
            <= self.val_end
            < self.holdout_start
            <= self.holdout_end
        ):
            raise ValueError("split windows must be strictly ordered and non-overlapping")
        if not self.all_dates:
            raise ValueError("all_dates must be non-empty")
        if not self.universe:
            raise ValueError("universe must be non-empty")
        return self


def resolve_three_way_split(
    con: duckdb.DuckDBPyConnection,
    *,
    as_of: dt.date,
    window,
    pool_codes: Sequence[str] = (),
    train_days: int = 60,
    val_days: int = 20,
    min_holdout_days: int = 10,
    max_universe: int = 60,
) -> EvolutionSplit | None:
    """Resolve a deterministic split using only trading dates available by ``as_of``."""
    for name, value in (
        ("train_days", train_days),
        ("val_days", val_days),
        ("min_holdout_days", min_holdout_days),
        ("max_universe", max_universe),
    ):
        if value < 1:
            raise ValueError(f"{name} must be >= 1")

    holdout_days = max(getattr(window, "intervals", min_holdout_days), min_holdout_days)
    needed = train_days + val_days + holdout_days
    rows = con.execute(
        "SELECT DISTINCT trade_date FROM stock_stk_factor_pro "
        "WHERE trade_date <= ? ORDER BY trade_date DESC LIMIT ?",
        [as_of, needed],
    ).fetchall()
    dates = tuple(sorted(row[0] for row in rows))
    if len(dates) < needed:
        return None

    train_slice = dates[:train_days]
    val_slice = dates[train_days : train_days + val_days]
    holdout_slice = dates[train_days + val_days :]

    if pool_codes:
        universe = tuple(dict.fromkeys(code.strip() for code in pool_codes if code.strip()))[
            :max_universe
        ]
    else:
        rows = con.execute(
            "SELECT DISTINCT ts_code FROM stock_stk_factor_pro "
            "WHERE trade_date >= ? AND trade_date <= ? AND close_qfq IS NOT NULL "
            "ORDER BY ts_code LIMIT ?",
            [train_slice[0], holdout_slice[-1], max_universe],
        ).fetchall()
        universe = tuple(str(row[0]) for row in rows)
    if not universe:
        return None

    return EvolutionSplit(
        train_start=train_slice[0],
        train_end=train_slice[-1],
        val_start=val_slice[0],
        val_end=val_slice[-1],
        holdout_start=holdout_slice[0],
        holdout_end=holdout_slice[-1],
        all_dates=dates,
        universe=universe,
    )


def load_price_panel(
    con: duckdb.DuckDBPyConnection,
    start: dt.date,
    end: dt.date,
    universe: Sequence[str],
) -> pl.DataFrame:
    """Load the locked universe's forward-adjusted close panel."""
    schema = {"ts_code": pl.Utf8, "trade_date": pl.Date, "close": pl.Float64}
    if not universe:
        return pl.DataFrame(schema=schema)
    placeholders = ",".join("?" for _ in universe)
    rows = con.execute(
        f"""
        SELECT ts_code, trade_date, CAST(close_qfq AS DOUBLE) AS close
        FROM stock_stk_factor_pro
        WHERE trade_date >= ? AND trade_date <= ?
          AND close_qfq IS NOT NULL
          AND ts_code IN ({placeholders})
        ORDER BY trade_date, ts_code
        """,
        [start, end, *universe],
    ).fetchall()
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema, orient="row", strict=False)
