"""市场情绪周期：炒股养家体系的核心。

为什么情绪周期比个股形态重要
----------------------------
游资战法不是"找好股票"，是"在情绪的合适位置做股票"。
同一只票、同一个形态，在情绪启动期和退潮期是完全相反的结论。
**判断个股之前必须先判断周期**，这是养家体系与均线战法的根本区别。

四阶段（养家原话与实盘归纳）
----------------------------
* ``launch``   启动：涨停家数从低位回升，连板高度开始打开 → 可以做龙头
* ``diffuse``  扩散：赚钱效应向同题材扩散，跟风票也涨停 → 做补涨，不做龙头
* ``climax``   高潮：涨停家数冲到峰值，高度板一致 → **高手卖出龙头的位置**
* ``ebb``      退潮：涨停家数断崖，连板高度腰斩，亏钱效应扩散 → 空仓

数据来源
--------
``stock_limit_list_ths`` 的 ``tag`` 字段带连板高度（"首板"/"2天2板"/"5天5板"），
``lu_desc`` 带题材。这两个字段让情绪周期可以被真实计算，不是靠感觉。

判定与排序的边界
----------------
情绪周期只能说明"环境允不允许做"，**不构成买卖建议**。
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import duckdb

#: 回看窗口（交易日）
LOOKBACK = 20


class SentimentCycleError(RuntimeError):
    pass


@dataclass(frozen=True)
class MarketCycle:
    """某一交易日的市场情绪状态。"""

    trade_date: dt.date
    limit_up_count: int          # 当日涨停家数
    max_board: int               # 当日最高连板高度
    limit_up_ma5: float          # 5 日涨停家数均值
    above_ma5: bool              # 今日涨停家数是否高于 5 日均值
    board_chg: int               # 最高连板高度较 5 日前的变化
    phase: str                   # launch / diffuse / climax / ebb
    breadth_note: str            # 一句话说明

    @property
    def can_trade(self) -> bool:
        """退潮期不做，其余可做。这是硬闸门。"""
        return self.phase != "ebb"

    def as_evidence(self) -> list[tuple[str, object, str]]:
        return [
            ("mkt_limit_up_count", self.limit_up_count, "当日全市场涨停家数"),
            ("mkt_limit_up_ma5", round(self.limit_up_ma5, 1), "近 5 日涨停家数均值"),
            ("mkt_max_board", self.max_board, "当日最高连板高度"),
            ("mkt_board_chg_5d", self.board_chg, "最高连板较高 5 日前变化"),
            ("mkt_phase", self.phase, f"情绪周期阶段：{self.breadth_note}"),
        ]


def _board_height(tag: str | None) -> int:
    """从 tag 提取连板高度。"首板"=1，"2天2板"=2，"5天5板"=5。"""
    if not tag:
        return 1
    if "首板" in tag:
        return 1
    # "N天M板" 取 M
    import re

    m = re.search(r"(\d+)天(\d+)板", tag)
    if m:
        return int(m.group(2))
    m = re.search(r"(\d+)板", tag)
    return int(m.group(1)) if m else 1


def daily_stats(con: duckdb.DuckDBPyConnection, day: dt.date) -> tuple[int, int]:
    """返回 (涨停家数, 最高连板高度)。"""
    rows = con.execute(
        """
        SELECT tag FROM stock_limit_list_ths
        WHERE limit_type = '涨停池' AND trade_date = ?
        """,
        [day],
    ).fetchall()
    if not rows:
        return 0, 0
    heights = [_board_height(r[0]) for r in rows]
    return len(rows), max(heights)


def trading_days(con: duckdb.DuckDBPyConnection, end: dt.date,
                 n: int = LOOKBACK) -> list[dt.date]:
    """取 end 及之前 n 个有涨停数据的交易日。"""
    rows = con.execute(
        """
        SELECT DISTINCT trade_date FROM stock_limit_list_ths
        WHERE trade_date <= ? ORDER BY trade_date DESC LIMIT ?
        """,
        [end, n],
    ).fetchall()
    return sorted(r[0] for r in rows)


def assess(con: duckdb.DuckDBPyConnection, day: dt.date) -> MarketCycle | None:
    """判定当日情绪周期。

    四阶段判据（全部基于可查数据，不掺主观）：

    | 阶段 | 涨停家数 | 连板高度 | 含义 |
    |---|---|---|---|
    | climax | 高于 5 日均值 1.3 倍 且 高度 >= 4 | 一致，卖出龙头 |
    | ebb | 低于 5 日均值 0.6 倍 或 高度较 5 日前腰斩 | 亏钱效应，空仓 |
    | launch | 高于均值 且 高度在上升 | 启动，可做龙头 |
    | diffuse | 其余（温和放量） | 扩散，做补涨 |
    """
    days = trading_days(con, day, LOOKBACK)
    if len(days) < 6:
        return None
    if days[-1] != day:
        # day 当天没有涨停记录 → 非交易日或数据缺失
        return None

    today_n, today_h = daily_stats(con, day)
    prev5 = days[-6:-1]
    counts = [daily_stats(con, d)[0] for d in prev5]
    ma5 = sum(counts) / len(counts) if counts else 0.0
    h5ago = daily_stats(con, days[-6])[1]

    above = today_n > ma5
    board_chg = today_h - h5ago

    if today_n >= ma5 * 1.3 and today_h >= 4:
        phase, note = "climax", "涨停潮+高度板一致，情绪高潮，接力风险最大"
    elif today_n <= ma5 * 0.6 or (h5ago >= 3 and today_h <= h5ago - 2):
        phase, note = "ebb", "涨停家数萎缩或高度腰斩，退潮特征，亏钱效应扩散"
    elif above and board_chg > 0:
        phase, note = "launch", "涨停回暖且高度打开，情绪启动"
    else:
        phase, note = "diffuse", "情绪温和，赚钱效应扩散但高度未打开"

    return MarketCycle(
        trade_date=day,
        limit_up_count=today_n,
        max_board=today_h,
        limit_up_ma5=ma5,
        above_ma5=above,
        board_chg=board_chg,
        phase=phase,
        breadth_note=note,
    )


#: 中文阶段名，用于提示词与报告
PHASE_LABEL = {
    "launch": "启动",
    "diffuse": "扩散",
    "climax": "高潮",
    "ebb": "退潮",
}
