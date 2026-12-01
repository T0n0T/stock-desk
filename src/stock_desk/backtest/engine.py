"""回测层：akquant 撮合内核的薄封装。

架构约束（全部由实测得出，不是猜测）
-----------------------------------
* akquant 逐 bar 回调 ``on_bar``。实测 5,885 只 × 2.9 年 = 256 万 bar
  **超过 15 分钟仍未跑完**；50 只 × 2.9 年只要 1.7 秒。
  耗时约每 1 万 bar 1 秒，近乎线性。
* 因此本模块**强制上限**：单次回测标的数 ≤ 300，超出直接报错。
  全市场粗算在研究数据层完成（见 research/stock_cache.py）。
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import akquant as aq
import polars as pl
from akquant import Strategy

from stock_desk.research import stock_cache as sc

MAX_SYMBOLS = 300
BROKER_PROFILE = "cn_stock_t1_low_fee"  # A股 T+1 + 佣金/印花税/过户费 + 100股整手


class BacktestError(RuntimeError):
    pass


@dataclass(frozen=True)
class BacktestResult:
    total_return_pct: float
    annualized_return: float
    max_drawdown_pct: float
    max_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    win_rate: float
    exposure_time_pct: float
    open_positions: int
    total_commission: float
    initial_value: float
    final_value: float
    capital_utilization_pct: float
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
            "initial_value": round(self.initial_value, 2),
            "final_value": round(self.final_value, 2),
            "capital_utilization_pct": round(self.capital_utilization_pct, 4),
        }


def _metric(md, key: str, default: float = 0.0) -> float:
    try:
        return float(md.loc[key].value)
    except (AttributeError, KeyError, TypeError, ValueError):
        return default


def run_buy_and_hold(
    symbols: list[str],
    start: dt.date,
    end: dt.date,
    initial_cash: float = 1_000_000.0,
    position_pct: float = 0.95,
) -> BacktestResult:
    """对给定标的做等权买入持有回测，用于比较不同投资人的选股结果。

    仓位建模
    --------
    **按资金比例下单，不是固定 100 股。** 早期版本硬编码 ``quantity=100``，
    结果 10 只股票只动用约 1.8 万，占 100 万本金的 1.8%，总收益被摊成 0.61%，
    看起来像策略无效——实际是仓位没建起来。这里改为把 ``position_pct``
    的可用资金等分给每只标的，按首根 bar 的收盘价折算整手数量。

    ``capital_utilization_pct`` 会如实报出实际动用比例，便于一眼看出
    仓位是否按预期建立。
    """
    if not symbols:
        raise BacktestError("symbols 为空")
    if len(symbols) > MAX_SYMBOLS:
        raise BacktestError(
            f"标的数 {len(symbols)} 超过上限 {MAX_SYMBOLS}。"
            "全市场粗算请先用 SQL 聚合，不要直接喂给 akquant。"
        )
    if not 0 < position_pct <= 1:
        raise BacktestError(f"position_pct 必须在 (0, 1]，收到 {position_pct}")

    with sc.connect() as con:
        df = sc.ohlcv_panel(con, symbols, start, end)

    if df.is_empty():
        raise BacktestError(f"{start}~{end} 无行情数据")

    df = df.with_columns(pl.col("date").cast(pl.Datetime("ms")))
    present = sorted(df["symbol"].unique().to_list())

    # 每只标的的首根收盘价，用于把资金折算成股数
    first_close: dict[str, float] = {}
    for sym, sub in df.sort("date").group_by("symbol", maintain_order=True):
        first_close[str(sym[0]) if isinstance(sym, tuple) else str(sym)] = float(sub["close"][0])
    n = len(present)
    per_name_cash = initial_cash * position_pct / n if n else 0.0
    lots: dict[str, int] = {}
    for s in present:
        px = first_close.get(s) or 0.0
        qty = int(per_name_cash // (px * 100)) * 100 if px > 0 else 0
        lots[s] = qty

    class BuyAndHold(Strategy):
        def on_bar(self, bar):
            qty = lots.get(bar.symbol, 0)
            if qty > 0 and self.get_position(bar.symbol) == 0:
                self.buy(symbol=bar.symbol, quantity=qty)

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
        except (TypeError, ValueError):
            curve = ()

    init_v = _metric(md, "initial_market_value", initial_cash)
    final_v = _metric(md, "end_market_value", initial_cash)
    invested = sum(q * (first_close.get(s) or 0.0) for s, q in lots.items())
    util = (invested / initial_cash * 100) if initial_cash else 0.0

    return BacktestResult(
        total_return_pct=_metric(md, "total_return_pct"),
        annualized_return=_metric(md, "annualized_return"),
        max_drawdown_pct=_metric(md, "max_drawdown_pct"),
        max_drawdown=_metric(md, "max_drawdown"),
        sharpe_ratio=_metric(md, "sharpe_ratio"),
        sortino_ratio=_metric(md, "sortino_ratio"),
        calmar_ratio=_metric(md, "calmar_ratio"),
        win_rate=_metric(md, "win_rate"),
        exposure_time_pct=_metric(md, "exposure_time_pct"),
        open_positions=int(_metric(md, "open_position_count")),
        total_commission=_metric(md, "total_commission"),
        initial_value=init_v,
        final_value=final_v,
        capital_utilization_pct=util,
        equity_curve=curve,
    )
