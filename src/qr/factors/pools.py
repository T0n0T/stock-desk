"""筛选层：每个投资人拥有自己的候选池。

为什么必须分开
--------------
第一版实现把所有投资人套在同一个动量筛选池上，结果 weak_to_strong
对每只票都返回"缺少断板证据"——因为动量池里根本没有断板标的。
**投资人的选股逻辑不同，池子就必须不同**，否则插槽形同虚设。

统一接口：``screen(con, day) -> pl.DataFrame``，列至少含 ts_code。
"""

from __future__ import annotations

import datetime as dt

import duckdb
import polars as pl

from qr.data import stock_cache as sc


def _q(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pl.DataFrame:
    cur = con.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    if not rows:
        return pl.DataFrame({c: [] for c in cols})
    return pl.DataFrame(rows, schema=cols, orient="row")


def momentum_pool(
    con: duckdb.DuckDBPyConnection, day: dt.date, *, lookback: int = 20,
    min_gain: float = 0.15, top_n: int = 10,
) -> pl.DataFrame:
    """动量池：N 日涨幅超阈值，用于价值/趋势类投资人。"""
    return sc.momentum_screen(con, day, lookback=lookback, min_gain=min_gain, top_n=top_n)


def broken_limit_up_pool(
    con: duckdb.DuckDBPyConnection, day: dt.date, *, top_n: int = 10,
) -> pl.DataFrame:
    """断板池：T+2 观察日口径，用于弱转强投资人。

    严格时间轴（用户既定，不得放宽）：
        T+0 = day 前 2 个交易日  涨停
        T+1 = day 前 1 个交易日  断板（当日未涨停）
        T+2 = day 本身            观察日

    绝不在 T+1 断板日选股。

    输出列：
        ts_code, name, industry, close, dist_ma5_pct,
        t1_long_lower_shadow, t1_gap_up_recover,
        limit_up_t0, broken_t1
    """
    t0 = sc.prev_trade_date(con, day, 2)
    t1 = sc.prev_trade_date(con, day, 1)

    return _q(
        con,
        """
        WITH lu0 AS (
            -- T+0 涨停名单
            SELECT DISTINCT ts_code FROM stock_limit_list_ths
            WHERE trade_date = ? AND limit_type = '涨停池'
        ),
        lu1 AS (
            -- T+1 仍涨停的剔除
            SELECT DISTINCT ts_code FROM stock_limit_list_ths
            WHERE trade_date = ? AND limit_type = '涨停池'
        ),
        p0 AS (
            SELECT ts_code, close_qfq FROM stock_stk_factor_pro WHERE trade_date = ?
        ),
        p1 AS (
            SELECT ts_code, open_qfq, high_qfq, low_qfq, close_qfq, vol
            FROM stock_stk_factor_pro WHERE trade_date = ?
        ),
        p2 AS (
            SELECT ts_code, close_qfq, vol
            FROM stock_stk_factor_pro WHERE trade_date = ?
        ),
        ma5 AS (
            SELECT ts_code, avg(close_qfq) AS ma5 FROM (
                SELECT ts_code, close_qfq,
                       row_number() OVER (PARTITION BY ts_code ORDER BY trade_date DESC) AS rn
                FROM stock_stk_factor_pro WHERE trade_date <= ?
            ) t WHERE rn <= 5 GROUP BY ts_code
        )
        SELECT p2.ts_code, b.name, b.industry,
               p2.close_qfq AS close,
               p2.close_qfq / ma5.ma5 - 1 AS dist_ma5_pct,
               -- T+1 长下影：下影长度 > 实体 2 倍
               CASE WHEN p1.low_qfq < p1.close_qfq
                         AND (p1.close_qfq - p1.low_qfq)
                             > 2 * abs(p1.close_qfq - p1.open_qfq)
                    THEN true ELSE false END AS t1_long_lower_shadow,
               -- T+1 低开高走：开盘 < T+0 收盘，且 T+1 收盘 > T+1 开盘
               CASE WHEN p1.open_qfq < p0.close_qfq
                         AND p1.close_qfq > p1.open_qfq
                    THEN true ELSE false END AS t1_gap_up_recover,
               true AS limit_up_t0,
               true AS broken_t1
        FROM p2
        JOIN lu0 ON lu0.ts_code = p2.ts_code
        LEFT JOIN lu1 ON lu1.ts_code = p2.ts_code
        JOIN p1  ON p1.ts_code = p2.ts_code
        JOIN p0  ON p0.ts_code = p2.ts_code
        LEFT JOIN ma5 ON ma5.ts_code = p2.ts_code
        LEFT JOIN stock_basic b ON b.ts_code = p2.ts_code
        WHERE lu1.ts_code IS NULL          -- T+1 未涨停 = 断板
          AND p2.vol > 0
          AND p2.ts_code NOT LIKE '%.BJ'
          AND ma5.ma5 IS NOT NULL
        ORDER BY p2.close_qfq / ma5.ma5
        LIMIT ?
        """,
        [t0, t1, t0, t1, day, day, top_n],
    )


POOLS = {
    "buffett": momentum_pool,
    "weak_to_strong": broken_limit_up_pool,
}


def pool_for(agent: str, con: duckdb.DuckDBPyConnection, day: dt.date, **kw) -> pl.DataFrame:
    """按投资人取对应池子。未登记的投资人退回动量池并在调用方标注。"""
    fn = POOLS.get(agent, momentum_pool)
    return fn(con, day, **kw)
