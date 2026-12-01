"""Standardized factor evaluator (RankIC, ICIR, quantile returns, OOS split)."""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence

import polars as pl
from pydantic import Field

from stock_desk.contracts import Frozen
from stock_desk.factors.models import Factor, FactorContext


class HorizonMetrics(Frozen):
    """Cross-sectional evaluation summary for one forward return horizon."""

    horizon_days: int = Field(ge=1)
    sample_dates: int = Field(ge=0)
    sample_rows: int = Field(ge=0)
    coverage_ratio: float = Field(ge=0.0, le=1.0)
    mean_rank_ic: float | None = None
    rank_ic_std: float | None = None
    icir: float | None = None
    quantile_returns: dict[str, float] = Field(default_factory=dict)
    top_minus_bottom: float | None = None
    in_sample_ic: float | None = None
    out_of_sample_ic: float | None = None


class FactorEvalReport(Frozen):
    """Structured factor quality report consumable by evolution & review."""

    factor_id: str
    factor_version: str
    start_date: dt.date
    end_date: dt.date
    universe_size: int = Field(ge=0)
    horizons: tuple[HorizonMetrics, ...] = ()
    notes: tuple[str, ...] = ()


def _spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None

    def _ranks(vals: Sequence[float]) -> list[float]:
        indexed = sorted(enumerate(vals), key=lambda p: p[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 0 or dy <= 0:
        return None
    val = num / (dx * dy)
    return val if math.isfinite(val) else None


class FactorEvaluator:
    """Evaluate a canonical factor panel against forward returns."""

    def __init__(self, *, quantiles: int = 5, oos_ratio: float = 0.3) -> None:
        if quantiles < 2:
            raise ValueError("quantiles must be >= 2")
        if not 0.0 < oos_ratio < 1.0:
            raise ValueError("oos_ratio must be in (0, 1)")
        self.quantiles = quantiles
        self.oos_ratio = oos_ratio

    def evaluate_panel(
        self,
        factor_panel: pl.DataFrame,
        price_panel: pl.DataFrame,
        *,
        factor_id: str,
        factor_version: str = "1",
        horizons: Sequence[int] = (1, 5, 20),
    ) -> FactorEvalReport:
        """Evaluate a factor panel against an OHLCV / close panel.

        `price_panel` must have columns: `ts_code` (or `symbol`), `trade_date`
        (or `date`), and `close` (or `close_qfq`).
        """
        if factor_panel.is_empty() or price_panel.is_empty():
            today = dt.date.today()
            return FactorEvalReport(
                factor_id=factor_id,
                factor_version=factor_version,
                start_date=today,
                end_date=today,
                universe_size=0,
                notes=("empty factor or price panel",),
            )

        px = price_panel
        rename_map: dict[str, str] = {}
        if "symbol" in px.columns and "ts_code" not in px.columns:
            rename_map["symbol"] = "ts_code"
        if "date" in px.columns and "trade_date" not in px.columns:
            rename_map["date"] = "trade_date"
        if "close_qfq" in px.columns and "close" not in px.columns:
            rename_map["close_qfq"] = "close"
        if rename_map:
            px = px.rename(rename_map)

        px = (
            px.select(["ts_code", "trade_date", "close"])
            .with_columns(
                pl.col("trade_date").cast(pl.Date),
                pl.col("close").cast(pl.Float64),
            )
            .sort(["ts_code", "trade_date"])
        )

        fp = (
            factor_panel.filter(
                (pl.col("factor_id") == factor_id) & (pl.col("factor_version") == factor_version)
            )
            .with_columns(pl.col("trade_date").cast(pl.Date))
            .select(["ts_code", "trade_date", "value", "status"])
        )

        if fp.is_empty():
            today = dt.date.today()
            return FactorEvalReport(
                factor_id=factor_id,
                factor_version=factor_version,
                start_date=today,
                end_date=today,
                universe_size=0,
                notes=(f"no rows for {factor_id}@{factor_version}",),
            )

        start_date = fp["trade_date"].min()
        end_date = fp["trade_date"].max()
        assert isinstance(start_date, dt.date) and isinstance(end_date, dt.date)
        universe_size = fp["ts_code"].n_unique()

        horizon_results: list[HorizonMetrics] = []
        notes: list[str] = []

        for h in horizons:
            fwd = px.with_columns(
                (pl.col("close").shift(-h).over("ts_code") / pl.col("close") - 1.0).alias("fwd_ret")
            ).select(["ts_code", "trade_date", "fwd_ret"])

            joined = fp.join(fwd, on=["ts_code", "trade_date"], how="inner")
            evaluable = joined.filter(
                pl.col("fwd_ret").is_not_null() & pl.col("fwd_ret").is_finite()
            )
            total_rows = evaluable.height
            valid = evaluable.filter(
                (pl.col("status") == "ok")
                & pl.col("value").is_not_null()
                & pl.col("value").is_finite()
            )
            coverage = (valid.height / total_rows) if total_rows > 0 else 0.0

            daily_ics: list[tuple[dt.date, float]] = []
            q_buckets: dict[int, list[float]] = {q: [] for q in range(1, self.quantiles + 1)}

            for (day,), grp in valid.sort("trade_date").group_by("trade_date", maintain_order=True):
                vals = grp["value"].to_list()
                rets = grp["fwd_ret"].to_list()
                ic = _spearman_corr(vals, rets)
                if ic is not None:
                    daily_ics.append((day, ic))
                if len(vals) >= self.quantiles:
                    pairs = sorted(zip(vals, rets), key=lambda p: p[0])
                    m = len(pairs)
                    for idx, (_, ret) in enumerate(pairs):
                        q = min(self.quantiles, int(idx * self.quantiles / m) + 1)
                        q_buckets[q].append(ret)

            if daily_ics:
                ic_vals = [v for _, v in daily_ics]
                mean_ic = sum(ic_vals) / len(ic_vals)
                if len(ic_vals) >= 2:
                    var = sum((x - mean_ic) ** 2 for x in ic_vals) / (len(ic_vals) - 1)
                    std_ic = math.sqrt(var)
                    icir = (mean_ic / std_ic) if std_ic > 0 else None
                else:
                    std_ic = None
                    icir = None
                split_idx = max(1, int(len(ic_vals) * (1.0 - self.oos_ratio)))
                is_vals = ic_vals[:split_idx]
                oos_vals = ic_vals[split_idx:]
                in_sample_ic = round(sum(is_vals) / len(is_vals), 6) if is_vals else None
                out_of_sample_ic = round(sum(oos_vals) / len(oos_vals), 6) if oos_vals else None
            else:
                mean_ic = std_ic = icir = in_sample_ic = out_of_sample_ic = None

            q_ret = {f"Q{q}": round(sum(rs) / len(rs), 6) for q, rs in q_buckets.items() if rs}
            top_key = f"Q{self.quantiles}"
            spread = (
                round(q_ret[top_key] - q_ret["Q1"], 6)
                if top_key in q_ret and "Q1" in q_ret
                else None
            )

            horizon_results.append(
                HorizonMetrics(
                    horizon_days=h,
                    sample_dates=len(daily_ics),
                    sample_rows=valid.height,
                    coverage_ratio=round(coverage, 4),
                    mean_rank_ic=round(mean_ic, 6) if mean_ic is not None else None,
                    rank_ic_std=round(std_ic, 6) if std_ic is not None else None,
                    icir=round(icir, 4) if icir is not None else None,
                    quantile_returns=q_ret,
                    top_minus_bottom=spread,
                    in_sample_ic=in_sample_ic,
                    out_of_sample_ic=out_of_sample_ic,
                )
            )

        if all(h.sample_dates == 0 for h in horizon_results):
            notes.append("insufficient cross-sectional samples (need >= 3 symbols per date)")

        return FactorEvalReport(
            factor_id=factor_id,
            factor_version=factor_version,
            start_date=start_date,
            end_date=end_date,
            universe_size=universe_size,
            horizons=tuple(horizon_results),
            notes=tuple(notes),
        )

    def evaluate(
        self,
        factor: Factor,
        ctx: FactorContext,
        dates: Sequence[dt.date],
        universe: Sequence[str],
        price_panel: pl.DataFrame,
        *,
        horizons: Sequence[int] = (1, 5, 20),
    ) -> FactorEvalReport:
        panel = factor.compute_panel(ctx, dates, universe)
        return self.evaluate_panel(
            panel,
            price_panel,
            factor_id=factor.spec.factor_id,
            factor_version=factor.spec.version,
            horizons=horizons,
        )
