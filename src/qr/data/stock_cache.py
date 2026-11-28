"""数据层：stock-cache DuckDB 只读访问。

铁律
----
1. **只读**。绝不写 stock-cache，绝不 ATTACH 可写。
2. **不整表入内存**。所有全市场计算走 SQL 聚合，只把结果集拉回来。
3. **防未来函数**。任何按日期取数的接口都必须显式给 ``as_of``，
   SQL 里一律 ``trade_date <= as_of``，禁止用 ``between`` 之类模糊边界。
"""

from __future__ import annotations

import datetime as dt
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import duckdb
import polars as pl

DB_PATH = Path("/home/pi/Documents/agents/stock-cache/runtime/stock-cache.duckdb")
MEMORY_LIMIT = "2GB"
THREADS = 4


class DataLayerError(RuntimeError):
    pass


@contextmanager
def connect(db_path: Path = DB_PATH, memory_limit: str = MEMORY_LIMIT,
            threads: int = THREADS) -> Iterator[duckdb.DuckDBPyConnection]:
    """只读连接。用完即关，不做全局单例（避免跨进程/跨线程共享句柄）。"""
    if not db_path.exists():
        raise DataLayerError(f"stock-cache 库不存在: {db_path}")
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        con.execute(f"SET memory_limit='{memory_limit}'")
        con.execute(f"SET threads={threads}")
        yield con
    finally:
        con.close()


def _query_pl(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pl.DataFrame:
    cur = con.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    if not rows:
        return pl.DataFrame({c: [] for c in cols})
    return pl.DataFrame(rows, schema=cols, orient="row")


# ─────────────────────────── 交易日历 ───────────────────────────


def latest_trade_date(con: duckdb.DuckDBPyConnection, as_of: dt.date | None = None) -> dt.date:
    """返回 <= as_of 且**已有行情数据**的最近交易日。

    为什么不能只查 cache_trade_calendar：该表按交易所日历排到未来
    （实测到 2027-01-07），查日历会拿到没有行情的空日期。
    交易日必须以 stock_stk_factor_pro 实际有数据为准。
    """
    if as_of is None:
        row = con.execute(
            "SELECT max(trade_date) FROM stock_stk_factor_pro WHERE vol > 0"
        ).fetchone()
    else:
        row = con.execute(
            "SELECT max(trade_date) FROM stock_stk_factor_pro"
            " WHERE trade_date <= ? AND vol > 0",
            [as_of],
        ).fetchone()
    if not row or row[0] is None:
        raise DataLayerError(f"找不到 <= {as_of} 且有行情的交易日")
    return row[0]


def prev_trade_date(con: duckdb.DuckDBPyConnection, day: dt.date, n: int = 1) -> dt.date:
    """返回 day 之前第 n 个**有行情**的交易日。"""
    row = con.execute(
        "SELECT trade_date FROM ("
        "  SELECT DISTINCT trade_date FROM stock_stk_factor_pro WHERE vol > 0"
        ") t WHERE trade_date < ? ORDER BY trade_date DESC LIMIT 1 OFFSET ?",
        [day, n - 1],
    ).fetchone()
    if not row:
        raise DataLayerError(f"{day} 之前不存在第 {n} 个交易日")
    return row[0]


def data_is_ready(con: duckdb.DuckDBPyConnection, day: dt.date) -> bool:
    """当日行情是否已入库（以 stock_stk_factor_pro 是否有该日数据为准）。"""
    row = con.execute(
        "SELECT count(*) FROM stock_stk_factor_pro WHERE trade_date = ?", [day]
    ).fetchone()
    return bool(row and row[0] and row[0] > 0)


# ─────────────────────────── 标的元数据 ───────────────────────────


def load_basic(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    return _query_pl(
        con,
        "SELECT ts_code, symbol, name, industry, market, list_status, list_date"
        " FROM stock_basic",
    )


def tradable_universe(con: duckdb.DuckDBPyConnection, day: dt.date) -> pl.DataFrame:
    """当日可交易标的：有行情、非停牌（vol>0）、且未退市。"""
    return _query_pl(
        con,
        """
        SELECT f.ts_code, b.name, b.industry, f.close_qfq, f.vol
        FROM stock_stk_factor_pro f
        LEFT JOIN stock_basic b ON b.ts_code = f.ts_code
        WHERE f.trade_date = ? AND f.vol > 0
          AND (b.list_status IS NULL OR b.list_status = 'L')
          AND f.ts_code NOT LIKE '%.BJ'          -- 北交所行情不稳，第一阶段排除
        """,
        [day],
    )


# ─────────────────────────── 全市场向量化计算 ───────────────────────────


def momentum_screen(
    con: duckdb.DuckDBPyConnection,
    as_of: dt.date,
    lookback: int = 20,
    min_gain: float = 0.15,
    top_n: int = 20,
) -> pl.DataFrame:
    """全市场动量筛选（单日版）。全部在 SQL 内完成，只返回 Top-N。

    口径（逐条与需求一致，不得私自增减）：
      1. 收盘价 / N 日前收盘价 - 1 > min_gain
      2. 当日 vol > 0（可交易）
      3. 排除北交所（行情不稳，第一阶段不做）
      4. 按涨幅降序取前 top_n
    """
    need = prev_trade_date(con, as_of, lookback + 1)  # 保证有足够历史
    return _query_pl(
        con,
        """
        WITH hist AS (
            SELECT ts_code, trade_date, close_qfq, vol
            FROM stock_stk_factor_pro
            WHERE trade_date IN (?, ?)
        ),
        cur AS (SELECT ts_code, close_qfq, vol FROM hist WHERE trade_date = ?),
        ref AS (SELECT ts_code, close_qfq AS c_ref FROM hist WHERE trade_date = ?)
        SELECT c.ts_code, b.name, b.industry,
               c.close_qfq AS close, c.vol,
               r.c_ref AS close_ref,
               c.close_qfq / r.c_ref - 1 AS gain,
               f.pe_ttm, f.pb, f.dv_ttm, f.total_mv, f.turnover_rate
        FROM cur c
        JOIN ref r ON r.ts_code = c.ts_code
        LEFT JOIN stock_stk_factor_pro f
               ON f.ts_code = c.ts_code AND f.trade_date = ?
        LEFT JOIN stock_basic b ON b.ts_code = c.ts_code
        WHERE r.c_ref > 0 AND c.vol > 0
          AND c.close_qfq / r.c_ref - 1 > ?
          AND c.ts_code NOT LIKE '%.BJ'
          AND (b.list_status IS NULL OR b.list_status = 'L')
        ORDER BY gain DESC
        LIMIT ?
        """,
        [as_of, need, as_of, need, as_of, min_gain, top_n],
    )


def ohlcv_panel(
    con: duckdb.DuckDBPyConnection,
    symbols: list[str],
    start: dt.date,
    end: dt.date,
) -> pl.DataFrame:
    """取指定标的的行情面板，供 akquant 精确回测。

    注意：调用方必须控制 symbols 数量。实测 akquant 每 1 万 bar 约 1 秒，
    上千只 × 多年会跑到分钟级，这是架构上禁止的用法。
    """
    if not symbols:
        return pl.DataFrame()
    if len(symbols) > 300:
        raise DataLayerError(
            f"一次最多 300 只（传了 {len(symbols)}）。全市场粗算请在 SQL 层完成。"
        )
    placeholders = ",".join("?" * len(symbols))
    return _query_pl(
        con,
        f"""
        SELECT ts_code AS symbol, trade_date AS date,
               open_qfq AS open, high_qfq AS high, low_qfq AS low,
               close_qfq AS close, vol AS volume
        FROM stock_stk_factor_pro
        WHERE trade_date BETWEEN ? AND ? AND ts_code IN ({placeholders})
        ORDER BY trade_date, ts_code
        """,
        [start, end, *symbols],
    )
