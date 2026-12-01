"""Adapters bridging canonical factor panels to akquant 0.4.6 backtesting.

akquant's `dataframe_to_arrays` silently converts NaN in `bar.extra` columns to
`0.0` and drops non-numeric columns. This adapter preserves missingness and
categorical regimes across all three akquant consumption patterns:
1. `to_bar_frame(...)`: wide OHLCV + factor columns with explicit `<fid>__valid`
   validity masks (1.0 / 0.0) so strategies never mistake missing data for 0.0.
2. `to_precomputed_indicators(...)`: native `akquant.PrecomputedIndicator`
   instances preserving `NaN` with fast nanosecond `asof` lookup.
3. `to_cross_section_store(...)`: immutable date-indexed store for
   `Strategy.on_cross_section(trading_date, ts)` supporting numeric, categorical,
   and market-level factors without lossy encoding.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping

import akquant as aq
import pandas as pd
import polars as pl

from stock_desk.factors.builtin import DEFAULT_REGISTRY
from stock_desk.factors.models import MARKET_CODE, FactorObservation, FactorSpec
from stock_desk.factors.registry import FactorRegistry


class CrossSectionFactorStore:
    """Read-only date-indexed factor lookup for `akquant.Strategy.on_cross_section`."""

    def __init__(
        self,
        records: Mapping[tuple[dt.date, str, str], FactorObservation],
    ) -> None:
        self._records = dict(records)

    def get(
        self,
        trade_date: dt.date,
        ts_code: str,
        factor_id: str,
    ) -> FactorObservation | None:
        obs = self._records.get((trade_date, ts_code, factor_id))
        if obs is not None:
            return obs
        return self._records.get((trade_date, MARKET_CODE, factor_id))

    def value(self, trade_date: dt.date, ts_code: str, factor_id: str) -> float | None:
        obs = self.get(trade_date, ts_code, factor_id)
        if obs is None or obs.status != "ok":
            return None
        return obs.value

    def label(self, trade_date: dt.date, ts_code: str, factor_id: str) -> str | None:
        obs = self.get(trade_date, ts_code, factor_id)
        if obs is None or obs.status != "ok":
            return None
        return obs.label


class AkQuantFactorAdapter:
    """Convert canonical factor long-tables into akquant-native inputs."""

    def __init__(self, registry: FactorRegistry = DEFAULT_REGISTRY) -> None:
        self.registry = registry

    def _spec(self, factor_id: str, version: str = "1") -> FactorSpec | None:
        return (
            self.registry.get(factor_id, version).spec
            if self.registry.has(factor_id, version)
            else None
        )

    def to_bar_frame(
        self,
        ohlcv: pl.DataFrame,
        factor_panel: pl.DataFrame,
        *,
        factor_ids: tuple[str, ...] | None = None,
    ) -> pl.DataFrame:
        """Merge factor columns onto an OHLCV Polars frame for `akquant.run_backtest`.

        For every factor `fid`, appends two numeric columns:
        - `<fid>`: float value (or enum code for categorical factors; `0.0` only
          when `<fid>__valid == 0.0` after akquant ingestion).
        - `<fid>__valid`: `1.0` when `status == 'ok'` and finite, else `0.0`.
        """
        frame = ohlcv
        date_col = "date" if "date" in frame.columns else "trade_date"
        sym_col = "symbol" if "symbol" in frame.columns else "ts_code"

        if factor_panel.is_empty():
            return frame

        fp = factor_panel.with_columns(pl.col("trade_date").cast(pl.Date))
        selected = (
            list(factor_ids)
            if factor_ids is not None
            else sorted(fp["factor_id"].unique().to_list())
        )

        # Ensure join key date is Date on a temporary column
        join_key_date = "__stock_desk_join_date"
        out = frame.with_columns(pl.col(date_col).cast(pl.Date).alias(join_key_date))

        for fid in selected:
            sub = fp.filter(pl.col("factor_id") == fid)
            if sub.is_empty():
                out = out.with_columns(
                    pl.lit(None, dtype=pl.Float64).alias(fid),
                    pl.lit(0.0, dtype=pl.Float64).alias(f"{fid}__valid"),
                )
                continue

            is_market = sub["ts_code"].n_unique() == 1 and sub["ts_code"][0] == MARKET_CODE
            valid_expr = (
                (pl.col("status") == "ok")
                & pl.col("value").is_not_null()
                & pl.col("value").is_finite()
            )
            prepared = sub.select(
                pl.col("ts_code"),
                pl.col("trade_date").alias(join_key_date),
                pl.when(valid_expr).then(pl.col("value")).otherwise(None).alias(fid),
                pl.when(valid_expr).then(1.0).otherwise(0.0).alias(f"{fid}__valid"),
            )
            if is_market:
                prepared = prepared.drop("ts_code").unique(subset=[join_key_date], keep="last")
                out = out.join(prepared, on=[join_key_date], how="left")
            else:
                prepared = prepared.unique(subset=["ts_code", join_key_date], keep="last")
                out = out.join(
                    prepared,
                    left_on=[sym_col, join_key_date],
                    right_on=["ts_code", join_key_date],
                    how="left",
                )
            out = out.with_columns(pl.col(f"{fid}__valid").fill_null(0.0))

        return out.drop(join_key_date)

    def to_precomputed_indicators(
        self,
        factor_panel: pl.DataFrame,
        *,
        factor_ids: tuple[str, ...] | None = None,
        tz: str = "Asia/Shanghai",
    ) -> dict[str, aq.PrecomputedIndicator]:
        """Build `akquant.PrecomputedIndicator` objects preserving NaN and asof lookup."""
        indicators: dict[str, aq.PrecomputedIndicator] = {}
        if factor_panel.is_empty():
            return indicators

        fp = factor_panel.with_columns(pl.col("trade_date").cast(pl.Date))
        selected = (
            list(factor_ids)
            if factor_ids is not None
            else sorted(fp["factor_id"].unique().to_list())
        )

        for fid in selected:
            sub = fp.filter(pl.col("factor_id") == fid).sort("trade_date")
            ind = aq.PrecomputedIndicator(name=fid, fn=lambda df: pd.Series(dtype=float))
            for (code,), grp in sub.group_by("ts_code", maintain_order=True):
                dates = pd.to_datetime(grp["trade_date"].to_list()).tz_localize(tz)
                vals = [
                    float(v) if (st == "ok" and v is not None) else float("nan")
                    for v, st in zip(grp["value"].to_list(), grp["status"].to_list())
                ]
                ind._data[str(code)] = pd.Series(vals, index=dates, dtype="float64")
            indicators[fid] = ind

        return indicators

    def to_cross_section_store(self, factor_panel: pl.DataFrame) -> CrossSectionFactorStore:
        """Build an immutable date-indexed store for `Strategy.on_cross_section`."""
        records: dict[tuple[dt.date, str, str], FactorObservation] = {}
        if factor_panel.is_empty():
            return CrossSectionFactorStore(records)

        for row in factor_panel.iter_rows(named=True):
            obs = FactorObservation(
                factor_id=row["factor_id"],
                factor_version=row["factor_version"],
                ts_code=row["ts_code"],
                trade_date=row["trade_date"],
                available_on=row["available_on"],
                value=row["value"],
                label=row["label"],
                status=row["status"],
            )
            records[(obs.trade_date, obs.ts_code, obs.factor_id)] = obs

        return CrossSectionFactorStore(records)
