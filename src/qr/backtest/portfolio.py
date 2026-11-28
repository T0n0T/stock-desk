"""组合回测：单策略独立验证，统一起始资金。

为什么不用 akquant
------------------
akquant 是逐 bar 回调，5,885 只 × 2.9 年 = 256 万 bar 跑不完（实测 >15 分钟）。
而本策略每日只需处理十几只候选、持仓不过数只，**用 SQL 出信号 + Python 逐日推进
组合记账**，速度快两个数量级，且记账逻辑完全可审。

未来函数的防线（最关键）
------------------------
1. **信号日 T 用 T 收盘数据算出，成交在 T+1 开盘**，绝不用 T 收盘价成交。
2. 退出判断同样用 T 收盘，T+1 开盘执行。
3. 财报、舆情若参与，也只取 `announce_date <= T` 的记录。

A 股交易约束
------------
* T+1：当日买入不可卖出
* 涨停无法买入、跌停无法卖出（按涨跌幅近似判定）
* 费用：佣金万三（最低 5 元）+ 印花税千分之五（仅卖出）+ 过户费十万分之一
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import duckdb
import polars as pl

from qr.data import stock_cache as sc

#: 涨跌停近似阈值（主板 10%，创业板/科创板 20%，ST 5% 未细分）
LIMIT_MAIN = 0.098
LIMIT_GROWTH = 0.198


class PortfolioError(RuntimeError):
    pass


@dataclass
class Trade:
    ts_code: str
    name: str
    entry_day: dt.date
    entry_price: float
    shares: int
    exit_day: dt.date | None = None
    exit_price: float | None = None
    exit_reason: str = ""
    pnl: float = 0.0
    ret_pct: float = 0.0
    hold_days: int = 0


@dataclass
class Position:
    ts_code: str
    name: str
    shares: int
    entry_price: float
    entry_day: dt.date
    cost: float  # 含买入费用


@dataclass
class PortfolioResult:
    initial_cash: float
    equity: list[tuple[dt.date, float]] = field(default_factory=list)
    trades: list[Trade] = field(default_factory=list)
    skipped_no_cash: int = 0
    skipped_limit_up: int = 0

    # ── 指标 ──
    @property
    def final_value(self) -> float:
        return self.equity[-1][1] if self.equity else self.initial_cash

    @property
    def total_return_pct(self) -> float:
        return (self.final_value / self.initial_cash - 1) * 100

    @property
    def closed_trades(self) -> list[Trade]:
        return [t for t in self.trades if t.exit_day is not None]

    @property
    def win_rate(self) -> float | None:
        ct = self.closed_trades
        if not ct:
            return None
        return sum(1 for t in ct if t.pnl > 0) / len(ct)

    @property
    def max_drawdown_pct(self) -> float:
        peak, mdd = 0.0, 0.0
        for _, v in self.equity:
            peak = max(peak, v)
            if peak > 0:
                mdd = min(mdd, v / peak - 1)
        return mdd * 100

    @property
    def avg_hold_days(self) -> float | None:
        ct = [t for t in self.closed_trades if t.hold_days]
        return sum(t.hold_days for t in ct) / len(ct) if ct else None

    def annualized_pct(self) -> float | None:
        if len(self.equity) < 2:
            return None
        days = (self.equity[-1][0] - self.equity[0][0]).days
        if days <= 0:
            return None
        years = days / 365.25
        if years <= 0:
            return None
        growth = self.final_value / self.initial_cash
        if growth <= 0:
            return None
        return (growth ** (1 / years) - 1) * 100

    def sharpe(self, rf_annual: float = 0.02) -> float | None:
        if len(self.equity) < 20:
            return None
        rets = []
        for i in range(1, len(self.equity)):
            prev = self.equity[i - 1][1]
            if prev > 0:
                rets.append(self.equity[i][1] / prev - 1)
        if len(rets) < 20:
            return None
        n = len(rets)
        mean = sum(rets) / n
        var = sum((r - mean) ** 2 for r in rets) / (n - 1)
        sd = var ** 0.5
        if sd == 0:
            return None
        return (mean * 252 - rf_annual) / (sd * 252 ** 0.5)

    def summary(self) -> dict:
        ct = self.closed_trades
        return {
            "initial_cash": round(self.initial_cash, 2),
            "final_value": round(self.final_value, 2),
            "total_return_pct": round(self.total_return_pct, 2),
            "annualized_pct": (round(a, 2) if (a := self.annualized_pct()) is not None else None),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "sharpe": (round(s, 3) if (s := self.sharpe()) is not None else None),
            "trades_total": len(self.trades),
            "trades_closed": len(ct),
            "win_rate": (round(w, 4) if (w := self.win_rate) is not None else None),
            "avg_hold_days": (round(a, 2) if (a := self.avg_hold_days) is not None else None),
            "avg_win_pct": round(
                sum(t.ret_pct for t in ct if t.pnl > 0) / max(1, sum(1 for t in ct if t.pnl > 0)), 3
            ) if any(t.pnl > 0 for t in ct) else None,
            "avg_loss_pct": round(
                sum(t.ret_pct for t in ct if t.pnl <= 0) / max(1, sum(1 for t in ct if t.pnl <= 0)), 3
            ) if any(t.pnl <= 0 for t in ct) else None,
            "skipped_no_cash": self.skipped_no_cash,
            "skipped_limit_up": self.skipped_limit_up,
        }


# ─────────────── 费用 ───────────────

COMMISSION_RATE = 0.0003
COMMISSION_MIN = 5.0
STAMP_RATE = 0.0005  # 2023-08-28 起千分之五
TRANSFER_RATE = 0.00001


def _buy_cost(amount: float) -> float:
    return max(amount * COMMISSION_RATE, COMMISSION_MIN) + amount * TRANSFER_RATE


def _sell_cost(amount: float) -> float:
    return (
        max(amount * COMMISSION_RATE, COMMISSION_MIN)
        + amount * STAMP_RATE
        + amount * TRANSFER_RATE
    )


def _is_growth_board(code: str) -> bool:
    return code.startswith(("300", "301", "688", "689"))


def _limit_threshold(code: str) -> float:
    return LIMIT_GROWTH if _is_growth_board(code) else LIMIT_MAIN


# ─────────────── 信号 ───────────────


def signals_all_days(
    con: duckdb.DuckDBPyConnection,
    start: dt.date,
    end: dt.date,
    *,
    max_dist_ma5: float = -0.03,
) -> pl.DataFrame:
    """一次性算出区间内每个观察日的断板候选。

    时间轴（用户既定，不得放宽）：
        T+0 = 观察日往前 2 个交易日  涨停
        T+1 = 观察日往前 1 个交易日  断板（当日未涨停）
        T+2 = 观察日本身             站上 5 日线才进候选

    ``max_dist_ma5``：只保留距 5 日线 >= 该值（默认 -3%，即勉强站住以上）。
    跌破越深扣分越多，回测里先用硬门槛卡掉深破位的。
    """
    rows = con.execute(
        """
        WITH cal AS (
            SELECT trade_date, row_number() OVER (ORDER BY trade_date) AS rn
            FROM (SELECT DISTINCT trade_date FROM stock_stk_factor_pro WHERE vol > 0)
        ),
        obs AS (
            SELECT c.trade_date AS obs_day,
                   c2.trade_date AS t0,
                   c1.trade_date AS t1
            FROM cal c
            JOIN cal c1 ON c1.rn = c.rn - 1
            JOIN cal c2 ON c2.rn = c.rn - 2
            WHERE c.trade_date BETWEEN ? AND ?
        ),
        lu AS (
            SELECT DISTINCT ts_code, trade_date FROM stock_limit_list_ths
            WHERE limit_type = '涨停池'
        ),
        cand AS (
            SELECT o.obs_day, lu0.ts_code
            FROM obs o
            JOIN lu lu0 ON lu0.trade_date = o.t0
            LEFT JOIN lu lu1 ON lu1.ts_code = lu0.ts_code AND lu1.trade_date = o.t1
            WHERE lu1.ts_code IS NULL          -- T+1 未涨停 = 断板
        ),
        px AS (
            SELECT ts_code, trade_date, open_qfq, close_qfq, vol
            FROM stock_stk_factor_pro
        ),
        ma5 AS (
            SELECT ts_code, trade_date,
                   avg(close_qfq) OVER (
                       PARTITION BY ts_code ORDER BY trade_date
                       ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
                   ) AS ma5
            FROM px
        )
        SELECT c.obs_day, c.ts_code, b.name, b.industry,
               p.close_qfq AS close,
               m.ma5,
               p.close_qfq / m.ma5 - 1 AS dist_ma5_pct
        FROM cand c
        JOIN px p  ON p.ts_code = c.ts_code AND p.trade_date = c.obs_day
        JOIN ma5 m ON m.ts_code = c.ts_code AND m.trade_date = c.obs_day
        LEFT JOIN stock_basic b ON b.ts_code = c.ts_code
        WHERE p.vol > 0
          AND m.ma5 IS NOT NULL
          AND m.ma5 > 0
          AND c.ts_code NOT LIKE '%.BJ'
          AND (p.close_qfq / m.ma5 - 1) >= ?
        ORDER BY c.obs_day, dist_ma5_pct DESC
        """,
        [start, end, max_dist_ma5],
    ).fetchall()
    cols = ["obs_day", "ts_code", "name", "industry", "close", "ma5", "dist_ma5_pct"]
    if not rows:
        return pl.DataFrame({c: [] for c in cols})
    schema = {
        "obs_day": pl.Date, "ts_code": pl.Utf8, "name": pl.Utf8,
        "industry": pl.Utf8, "close": pl.Float64, "ma5": pl.Float64,
        "dist_ma5_pct": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema, orient="row")


def price_panel(con: duckdb.DuckDBPyConnection, codes: list[str],
                start: dt.date, end: dt.date) -> pl.DataFrame:
    """取候选股在区间内的日线 + 5 日线，供逐日推进使用。"""
    if not codes:
        raise PortfolioError("候选股为空")
    ph = ",".join("?" * len(codes))
    rows = con.execute(
        f"""
        WITH px AS (
            SELECT ts_code, trade_date, open_qfq, high_qfq, low_qfq, close_qfq, vol
            FROM stock_stk_factor_pro
            WHERE trade_date BETWEEN ? AND ? AND ts_code IN ({ph})
        )
        SELECT ts_code, trade_date, open_qfq, high_qfq, low_qfq, close_qfq, vol,
               avg(close_qfq) OVER (
                   PARTITION BY ts_code ORDER BY trade_date
                   ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
               ) AS ma5,
               lag(close_qfq) OVER (
                   PARTITION BY ts_code ORDER BY trade_date
               ) AS prev_close
        FROM px
        ORDER BY trade_date, ts_code
        """,
        [start, end, *codes],
    ).fetchall()
    if not rows:
        return pl.DataFrame()
    # 显式 schema：首行可能是整数（如 open=9），自动推断会把整列定成 Int64，
    # 后续 9.11 这种小数就会炸。
    schema = {
        "ts_code": pl.Utf8, "trade_date": pl.Date,
        "open": pl.Float64, "high": pl.Float64, "low": pl.Float64,
        "close": pl.Float64, "vol": pl.Float64,
        "ma5": pl.Float64, "prev_close": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema, orient="row")


def calendar(con: duckdb.DuckDBPyConnection, start: dt.date, end: dt.date) -> list[dt.date]:
    rows = con.execute(
        "SELECT DISTINCT trade_date FROM stock_stk_factor_pro "
        "WHERE vol > 0 AND trade_date BETWEEN ? AND ? ORDER BY trade_date",
        [start, end],
    ).fetchall()
    return [r[0] for r in rows]


# ─────────────── 组合推进 ───────────────


def run_portfolio(
    signals: pl.DataFrame,
    prices: pl.DataFrame,
    days: list[dt.date],
    *,
    initial_cash: float = 1_000_000.0,
    max_positions: int = 5,
    max_hold_days: int = 5,
    stop_ma5_buffer: float = -0.03,
    score_min: float = -0.03,
) -> PortfolioResult:
    """逐日推进的组合回测。

    参数
    ----
    max_positions   同时持仓上限（等权，每仓 initial_cash/max_positions）
    max_hold_days   时间止损：持有超过该天数次日开盘卖出
    stop_ma5_buffer 收盘低于 5 日线该比例 → 次日开盘止损
    score_min       只接受 dist_ma5_pct >= 该值的信号
    """
    res = PortfolioResult(initial_cash=initial_cash)
    if not days:
        return res

    # 索引：日期 -> 当日行情
    px_by_day: dict[dt.date, dict[str, dict]] = {}
    for r in prices.to_dicts():
        d = r["trade_date"]
        px_by_day.setdefault(d, {})[r["ts_code"]] = r

    # 索引：信号日 -> 候选列表（已按 dist_ma5_pct 降序）
    sig_by_day: dict[dt.date, list[dict]] = {}
    if not signals.is_empty():
        for r in signals.to_dicts():
            sig_by_day.setdefault(r["obs_day"], []).append(r)

    cash = initial_cash
    positions: dict[str, Position] = {}
    pending_buys: list[dict] = []
    pending_sells: dict[str, str] = {}  # code -> reason
    # 交易日序号：持有天数必须按交易日算，自然日会把周末算进去
    day_index = {d: i for i, d in enumerate(days)}
    entry_index: dict[str, int] = {}

    for i, day in enumerate(days):
        today_px = px_by_day.get(day, {})

        # ── 1. 开盘执行卖出 ──
        for code in list(pending_sells):
            pos = positions.get(code)
            if pos is None:
                pending_sells.pop(code, None)
                continue
            bar = today_px.get(code)
            if not bar or not bar["open"]:
                continue  # 停牌，保留挂单
            # 跌停无法卖出
            pc = bar.get("prev_close")
            if pc and pc > 0:
                chg = bar["open"] / pc - 1
                if chg <= -_limit_threshold(code) + 0.002:
                    continue
            price = float(bar["open"])
            amount = price * pos.shares
            fee = _sell_cost(amount)
            cash += amount - fee
            # hold_days = 从入场日到卖出日之间的交易日跨度。
            # 第 1 天入场、第 3 天卖出 = 2，表示"持有了 2 个完整交易日"。
            hold = i - entry_index.get(code, i)
            t = Trade(
                ts_code=code, name=pos.name, entry_day=pos.entry_day,
                entry_price=pos.entry_price, shares=pos.shares,
                exit_day=day, exit_price=price,
                exit_reason=pending_sells.pop(code),
                pnl=amount - fee - pos.cost,
                ret_pct=(amount - fee) / pos.cost * 100 - 100,
                hold_days=hold,
            )
            res.trades.append(t)
            positions.pop(code, None)
            entry_index.pop(code, None)

        # ── 2. 开盘执行买入 ──
        for sig in pending_buys:
            code = sig["ts_code"]
            if code in positions or len(positions) >= max_positions:
                continue
            bar = today_px.get(code)
            if not bar or not bar["open"]:
                continue
            pc = bar.get("prev_close")
            if pc and pc > 0:
                chg = bar["open"] / pc - 1
                # 涨停开盘买不进
                if chg >= _limit_threshold(code) - 0.002:
                    res.skipped_limit_up += 1
                    continue
            price = float(bar["open"])
            slot_cash = initial_cash / max_positions
            if cash < slot_cash * 0.5:
                res.skipped_no_cash += 1
                continue
            budget = min(slot_cash, cash)
            # A 股整手
            shares = int(budget / price // 100) * 100
            if shares <= 0:
                continue
            amount = price * shares
            fee = _buy_cost(amount)
            if amount + fee > cash:
                shares -= 100
                if shares <= 0:
                    continue
                amount = price * shares
                fee = _buy_cost(amount)
            cash -= amount + fee
            positions[code] = Position(
                ts_code=code, name=sig.get("name") or code, shares=shares,
                entry_price=price, entry_day=day, cost=amount + fee,
            )
            entry_index[code] = i
        pending_buys = []

        # ── 3. 收盘后决定明日卖出 ──
        for code, pos in positions.items():
            bar = today_px.get(code)
            if not bar or not bar["close"]:
                continue
            if bar["ma5"] and bar["ma5"] > 0:
                dist = bar["close"] / bar["ma5"] - 1
                if dist <= stop_ma5_buffer:
                    pending_sells.setdefault(code, f"跌破5日线({dist:+.1%})")
                    continue
            held = i - entry_index.get(code, i)
            if held >= max_hold_days:
                pending_sells.setdefault(code, f"持有{held}交易日到期")
        # ── 4. 收盘后生成明日买入信号 ──
        for sig in sig_by_day.get(day, []):
            if float(sig["dist_ma5_pct"]) < score_min:
                continue
            pending_buys.append(sig)

        # ── 5. 记录净值 ──
        mv = cash
        for code, pos in positions.items():
            bar = today_px.get(code)
            px = float(bar["close"]) if bar and bar["close"] else pos.entry_price
            mv += px * pos.shares
        res.equity.append((day, mv))

    return res
