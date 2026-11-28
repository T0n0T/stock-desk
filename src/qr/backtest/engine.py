"""回测层：akquant 撮合内核的薄封装。

架构约束（全部由实测得出，不是猜测）
-----------------------------------
* akquant 逐 bar 回调 ``on_bar``。实测 5,885 只 × 2.9 年 = 256 万 bar
  **超过 15 分钟仍未跑完**；50 只 × 2.9 年只要 1.7 秒。
  耗时约每 1 万 bar 1 秒，近乎线性。
* 因此本模块**强制上限**：单次回测标的数 ≤ 300，超出直接报错。
  全市场粗算必须在 SQL 层完成（见 data/stock_cache.py）。
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import akquant as aq
import polars as pl
from akquant import Strategy

from qr.data import stock_cache as sc

MAX_SYMBOLS = 300
BROKER_PROFILE = "cn_stock_t1_low_fee"  # A股 T+1 + 佣金/印花税/过户费 + 100股整手


class BacktestError(RuntimeError):
    pass


@dataclass(frozen=True)
class BacktestResult:
    total_return_pct: float
    annualized_return: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    win_rate: float
    exposure_time_pct: float
    open_positions: int
    total_commission: float
    equity_curve: tuple[float, ...]

    def as_dict(self) -> dict:
        return {
            "total_return_pct": round(self.total_return_pct, 4),
            "annualized_return": round(self.annualized_return, 4),
            "max_drawdown_pct": round(self.max_drawdown_pct, 4),
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "sortino_ratio": round(self.sortino_ratio, 4),
            "calmar_ratio": round(self.calmar_ratio, 4),
            "win_rate": round(self.win_rate, 4),
            "exposure_time_pct": round(self.exposure_time_pct, 4),
            "open_positions": self.open_positions,
            "total_commission": round(self.total_commission, 2),
        }


def _metric(md, key: str, default: float = 0.0) -> float:
    try:
        return float(md.loc[key].value)
    except Exception:
        return default


def run_buy_and_hold(
    symbols: list[str],
    start: dt.date,
    end: dt.date,
    initial_cash: float = 1_000_000.0,
) -> BacktestResult:
    """对给定标的做等权买入持有回测，用于比较不同投资人的选股结果。

    这是第一阶段的最小可用回测：只回答"如果按这个池子等权买入，
    到期末收益/回撤如何"，不涉及择时。
    """
    if not symbols:
        raise BacktestError("symbols 为空")
    if len(symbols) > MAX_SYMBOLS:
        raise BacktestError(
            f"标的数 {len(symbols)} 超过上限 {MAX_SYMBOLS}。"
            "全市场粗算请先用 SQL 聚合，不要直接喂给 akquant。"
        )

    with sc.connect() as con:
        df = sc.ohlcv_panel(con, symbols, start, end)

    if df.is_empty():
        raise BacktestError(f"{start}~{end} 无行情数据")

    df = df.with_columns(pl.col("date").cast(pl.Datetime("ms")))
    present = sorted(df["symbol"].unique().to_list())

    class BuyAndHold(Strategy):
        def on_bar(self, bar):
            if self.get_position(bar.symbol) == 0:
                self.buy(symbol=bar.symbol, quantity=100)

    r = aq.run_backtest(
        data=df,
        strategy=BuyAndHold,
        initial_cash=initial_cash,
        symbols=present,
        broker_profile=BROKER_PROFILE,
        show_progress=False,
    )
    md = r.metrics_df
    curve: tuple[float, ...] = ()
    if hasattr(r, "equity_curve") and r.equity_curve is not None:
        try:
            curve = tuple(float(x) for x in r.equity_curve)
        except Exception:
            curve = ()

    return BacktestResult(
        total_return_pct=_metric(md, "total_return_pct"),
        annualized_return=_metric(md, "annualized_return"),
        max_drawdown_pct=_metric(md, "max_drawdown_pct"),
        sharpe_ratio=_metric(md, "sharpe_ratio"),
        sortino_ratio=_metric(md, "sortino_ratio"),
        calmar_ratio=_metric(md, "calmar_ratio"),
        win_rate=_metric(md, "win_rate"),
        exposure_time_pct=_metric(md, "exposure_time_pct"),
        open_positions=int(_metric(md, "open_position_count")),
        total_commission=_metric(md, "total_commission"),
        equity_curve=curve,
    )
