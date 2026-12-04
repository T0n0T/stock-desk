"""市场情绪周期：炒股养家体系的核心。

为什么情绪周期比个股形态重要
----------------------------
游资战法不是"找好股票"，是"在情绪的合适位置做股票"。
同一只票、同一个形态，在情绪启动期和退潮期是完全相反的结论。
**判断个股之前必须先判断周期**，这是养家体系与均线战法的根本区别。

四阶段（养家原话与实盘归纳）
----------------------------
* ``launch``   启动：冰点/退潮后首日放量普涨修复，或涨停家数回暖且连板高度打开 → 可以做龙头
* ``diffuse``  扩散：赚钱效应温和轮动、涨跌广度居中，高度未明显打开或未达一致高潮 → 做补涨/分歧低吸
* ``climax``   高潮：涨停规模与全市场普涨广度达到高位一致（或连续升温加速一致） → **高手卖出龙头的位置**
* ``ebb``      退潮：普跌亏钱效应（全市场上涨家数占比极低、跌停潮）、涨停断崖或高度腰斩 → 空仓

数据来源
--------
* ``stock_limit_list_ths`` 的 ``tag`` 字段提供当日涨停家数与连板高度（"首板"/"2天2板"/"5天5板"）。
* ``stock_stk_factor_pro`` 提供全市场涨跌广度（上涨/下跌家数、上涨占比、中位数涨跌幅、近似跌停家数 ``pct_chg <= -9.5``）。
  若轻量测试库不含 ``stock_stk_factor_pro`` 或当日无广度行，则安全降级为仅用涨停数据判定。

判定与排序的边界
----------------
情绪周期只能说明"环境允不允许做"，**不构成买卖建议**。
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

import duckdb

#: 回看窗口（交易日）
LOOKBACK = 20

#: 近似跌停阈值（与主板 -10% 对齐，放宽 0.5% 兼容四舍五入与 ST/大跌）
LIMIT_DOWN_PCT_THRESHOLD = -9.5

#: 启用全市场广度覆盖涨停梯队判据所需的最小样本股票数（避免仅含几只测试股的合成库误触发广度否决）
MIN_BREADTH_SAMPLE = 50


class SentimentCycleError(RuntimeError):
    pass


@dataclass(frozen=True)
class MarketBreadth:
    """某一交易日的全市场涨跌广度事实（来自 ``stock_stk_factor_pro``）。"""

    total_count: int
    up_count: int
    down_count: int
    up_ratio: float  # up_count / total_count，范围 [0.0, 1.0]
    limit_down_count: int  # 近似跌停家数（pct_chg <= -9.5）
    median_pct_chg: float | None = None


@dataclass(frozen=True)
class MarketCycle:
    """某一交易日的市场情绪状态。"""

    trade_date: dt.date
    limit_up_count: int  # 当日涨停家数
    max_board: int  # 当日最高连板高度
    limit_up_ma5: float  # 5 日涨停家数均值
    above_ma5: bool  # 今日涨停家数是否高于 5 日均值
    board_chg: int  # 最高连板高度较 5 日前的变化
    phase: str  # launch / diffuse / climax / ebb
    breadth_note: str  # 一句话说明
    # 新增全市场涨跌广度事实（可选以保持旧调用向后兼容）
    up_count: int | None = None
    down_count: int | None = None
    up_ratio: float | None = None  # [0.0, 1.0]
    limit_down_count: int | None = None
    median_pct_chg: float | None = None
    prev_cold: bool = False  # 前序窗口是否处于冰点/退潮低基数

    @property
    def can_trade(self) -> bool:
        """退潮期不做，其余可做。这是硬闸门。"""
        return self.phase != "ebb"

    def as_evidence(self) -> list[tuple[str, object, str]]:
        items: list[tuple[str, object, str]] = [
            ("mkt_limit_up_count", self.limit_up_count, "当日全市场涨停家数"),
            ("mkt_limit_up_ma5", round(self.limit_up_ma5, 1), "近 5 日涨停家数均值"),
            ("mkt_max_board", self.max_board, "当日最高连板高度"),
            ("mkt_board_chg_5d", self.board_chg, "最高连板较 5 日前变化"),
            ("mkt_phase", self.phase, f"情绪周期阶段：{self.breadth_note}"),
        ]
        if self.up_count is not None:
            items.append(("mkt_up_count", self.up_count, "当日全市场上涨家数"))
        if self.down_count is not None:
            items.append(("mkt_down_count", self.down_count, "当日全市场下跌家数"))
        if self.up_ratio is not None:
            items.append(("mkt_up_ratio", round(self.up_ratio, 4), "当日全市场上涨家数占比"))
        if self.limit_down_count is not None:
            items.append(
                (
                    "mkt_limit_down_count",
                    self.limit_down_count,
                    f"当日近似跌停家数（pct_chg <= {LIMIT_DOWN_PCT_THRESHOLD}%）",
                )
            )
        if self.median_pct_chg is not None:
            items.append(
                ("mkt_median_pct_chg", round(self.median_pct_chg, 2), "当日全市场涨跌幅中位数(%)")
            )
        return items


def _board_height(tag: str | None) -> int:
    """从 tag 提取连板高度。"首板"=1，"2天2板"=2，"5天5板"=5。"""
    if not tag:
        return 1
    if "首板" in tag:
        return 1
    # "N天M板" 取 M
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


def _has_factor_pro_table(con: duckdb.DuckDBPyConnection) -> bool:
    row = con.execute(
        """
        SELECT COUNT(*) FROM information_schema.tables
        WHERE table_name = 'stock_stk_factor_pro'
        """
    ).fetchone()
    return bool(row and row[0] > 0)


def daily_breadth(con: duckdb.DuckDBPyConnection, day: dt.date) -> MarketBreadth | None:
    """从 ``stock_stk_factor_pro`` 读取单日全市场涨跌广度；表或当日数据缺失返回 None。"""
    if not _has_factor_pro_table(con):
        return None
    row = con.execute(
        """
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN pct_chg > 0 THEN 1 ELSE 0 END) AS up_cnt,
            SUM(CASE WHEN pct_chg < 0 THEN 1 ELSE 0 END) AS down_cnt,
            SUM(CASE WHEN pct_chg <= ? THEN 1 ELSE 0 END) AS ld_cnt,
            MEDIAN(pct_chg) AS med_pct
        FROM stock_stk_factor_pro
        WHERE trade_date = ? AND pct_chg IS NOT NULL
        """,
        [LIMIT_DOWN_PCT_THRESHOLD, day],
    ).fetchone()
    if not row or not row[0]:
        return None
    total = int(row[0])
    if total < MIN_BREADTH_SAMPLE:
        return None
    up_cnt = int(row[1] or 0)
    down_cnt = int(row[2] or 0)
    ld_cnt = int(row[3] or 0)
    med_pct = float(row[4]) if row[4] is not None else None
    return MarketBreadth(
        total_count=total,
        up_count=up_cnt,
        down_count=down_cnt,
        up_ratio=up_cnt / total,
        limit_down_count=ld_cnt,
        median_pct_chg=med_pct,
    )


def _breadth_window(
    con: duckdb.DuckDBPyConnection, days: list[dt.date]
) -> dict[dt.date, MarketBreadth]:
    """批量读取窗口内每日全市场涨跌广度，避免逐日重复扫描大表。"""
    if not days or not _has_factor_pro_table(con):
        return {}
    rows = con.execute(
        """
        SELECT
            trade_date,
            COUNT(*) AS total,
            SUM(CASE WHEN pct_chg > 0 THEN 1 ELSE 0 END) AS up_cnt,
            SUM(CASE WHEN pct_chg < 0 THEN 1 ELSE 0 END) AS down_cnt,
            SUM(CASE WHEN pct_chg <= ? THEN 1 ELSE 0 END) AS ld_cnt,
            MEDIAN(pct_chg) AS med_pct
        FROM stock_stk_factor_pro
        WHERE trade_date IN (SELECT unnest(?)) AND pct_chg IS NOT NULL
        GROUP BY trade_date
        """,
        [LIMIT_DOWN_PCT_THRESHOLD, days],
    ).fetchall()
    result: dict[dt.date, MarketBreadth] = {}
    for trade_date, total, up_cnt, down_cnt, ld_cnt, med_pct in rows:
        if not total or int(total) < MIN_BREADTH_SAMPLE:
            continue
        t = int(total)
        u = int(up_cnt or 0)
        d = int(down_cnt or 0)
        ld = int(ld_cnt or 0)
        med = float(med_pct) if med_pct is not None else None
        result[trade_date] = MarketBreadth(
            total_count=t,
            up_count=u,
            down_count=d,
            up_ratio=u / t,
            limit_down_count=ld,
            median_pct_chg=med,
        )
    return result


def trading_days(con: duckdb.DuckDBPyConnection, end: dt.date, n: int = LOOKBACK) -> list[dt.date]:
    """取 end 及之前 n 个有涨停数据的交易日。"""
    rows = con.execute(
        """
        SELECT DISTINCT trade_date FROM stock_limit_list_ths
        WHERE trade_date <= ? ORDER BY trade_date DESC LIMIT ?
        """,
        [end, n],
    ).fetchall()
    return sorted(r[0] for r in rows)


def _classify_phase(
    *,
    today_n: int,
    today_h: int,
    ma5: float,
    h5ago: int,
    board_chg: int,
    today_breadth: MarketBreadth | None,
    prev_breadths: list[MarketBreadth],
) -> tuple[str, str, bool]:
    """根据涨停梯队与全市场涨跌广度确定情绪四阶段。

    返回 ``(phase, breadth_note, prev_cold)``。
    """
    up_ratio = today_breadth.up_ratio if today_breadth is not None else None
    ld_cnt = today_breadth.limit_down_count if today_breadth is not None else None

    prev_up_ratios = [b.up_ratio for b in prev_breadths]
    prev5_up_ma5 = sum(prev_up_ratios) / len(prev_up_ratios) if prev_up_ratios else None
    prev3_up = prev_up_ratios[-3:] if len(prev_up_ratios) >= 3 else prev_up_ratios
    prev_day_up = prev_up_ratios[-1] if prev_up_ratios else None

    # 前序窗口是否处于冰点/退潮低基数（用于区分"冰点首日强修复"与"高位一致高潮"）
    prev_cold = (
        ma5 <= 45.0
        or (prev5_up_ma5 is not None and prev5_up_ma5 < 0.35)
        or (len(prev3_up) >= 3 and sum(1 for r in prev3_up if r < 0.30) >= 2)
        or (prev_day_up is not None and prev_day_up < 0.20)
    )

    # 1. 退潮 (ebb)：全市场普跌亏钱效应、跌停潮、或涨停断崖/高度腰斩
    if up_ratio is not None and up_ratio < 0.30:
        return (
            "ebb",
            f"全市场普跌（上涨占比 {up_ratio * 100:.1f}%），亏钱效应主导，退潮空仓",
            prev_cold,
        )
    if ld_cnt is not None and ld_cnt >= 80 and (up_ratio is None or up_ratio < 0.45):
        return (
            "ebb",
            f"跌停潮蔓延（近似跌停 {ld_cnt} 家），亏钱效应扩散，退潮空仓",
            prev_cold,
        )
    if today_n <= ma5 * 0.6 and (up_ratio is None or up_ratio < 0.50):
        return (
            "ebb",
            "涨停家数断崖萎缩且广度偏弱，退潮特征，空仓观望",
            prev_cold,
        )
    if h5ago >= 4 and today_h <= h5ago - 3 and (up_ratio is None or up_ratio < 0.45):
        return (
            "ebb",
            "连板高度明显腰斩且市场偏弱，退潮特征，空仓观望",
            prev_cold,
        )

    # 2. 高潮 (climax)：极端全市场百股涨停爆发，或非冰点低基数下的放量一致/连续加速
    extreme_climax = today_n >= 200 and (up_ratio is None or up_ratio >= 0.85)
    normal_climax = (
        not prev_cold
        and today_n >= 80
        and today_n >= ma5 * 1.3
        and today_h >= 4
        and (up_ratio is None or up_ratio >= 0.70)
    )
    accel_climax = (
        today_n >= 150
        and today_h >= 5
        and (up_ratio is None or up_ratio >= 0.80)
        and prev_day_up is not None
        and prev_day_up >= 0.60
    )
    if extreme_climax or normal_climax or accel_climax:
        if extreme_climax:
            note = f"极端普涨涨停潮（{today_n} 家涨停），全市场一致高潮，严禁追高"
        else:
            note = "涨停潮+高度板一致，情绪高位高潮，接力风险最大"
        return "climax", note, prev_cold

    # 3. 启动 (launch)：冰点首日强修复、退潮次日强反包、或涨停回暖且高度打开
    ice_rebound = (
        prev_cold and today_n >= max(60.0, ma5 * 1.2) and (up_ratio is None or up_ratio >= 0.55)
    )
    normal_launch = today_n > ma5 and board_chg > 0 and (up_ratio is None or up_ratio >= 0.45)
    breadth_launch = (
        up_ratio is not None
        and up_ratio >= 0.65
        and today_n >= 65
        and prev_day_up is not None
        and prev_day_up < 0.35
    )
    if ice_rebound:
        return "launch", "冰点低基数后首日放量普涨修复，情绪启动", prev_cold
    if breadth_launch:
        return "launch", "退潮次日全市场强修复，情绪重新启动", prev_cold
    if normal_launch:
        return "launch", "涨停回暖且高度打开，情绪启动", prev_cold

    # 4. 扩散 (diffuse)：温和轮动或分歧整理
    return "diffuse", "情绪温和轮动，赚钱效应扩散但未达一致高潮", prev_cold


def assess(con: duckdb.DuckDBPyConnection, day: dt.date) -> MarketCycle | None:
    """判定当日情绪周期。

    结合 ``stock_limit_list_ths`` 涨停梯队与 ``stock_stk_factor_pro`` 全市场涨跌广度，
    区分退潮（``ebb``）、冰点修复/启动（``launch``）、温和扩散（``diffuse``）与高位高潮（``climax``）。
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

    window_breadth = _breadth_window(con, [*prev5, day])
    today_breadth = window_breadth.get(day)
    prev_breadths = [window_breadth[d] for d in prev5 if d in window_breadth]

    phase, note, prev_cold = _classify_phase(
        today_n=today_n,
        today_h=today_h,
        ma5=ma5,
        h5ago=h5ago,
        board_chg=board_chg,
        today_breadth=today_breadth,
        prev_breadths=prev_breadths,
    )

    return MarketCycle(
        trade_date=day,
        limit_up_count=today_n,
        max_board=today_h,
        limit_up_ma5=ma5,
        above_ma5=above,
        board_chg=board_chg,
        phase=phase,
        breadth_note=note,
        up_count=today_breadth.up_count if today_breadth is not None else None,
        down_count=today_breadth.down_count if today_breadth is not None else None,
        up_ratio=today_breadth.up_ratio if today_breadth is not None else None,
        limit_down_count=today_breadth.limit_down_count if today_breadth is not None else None,
        median_pct_chg=today_breadth.median_pct_chg if today_breadth is not None else None,
        prev_cold=prev_cold,
    )


#: 中文阶段名，用于提示词与报告
PHASE_LABEL = {
    "launch": "启动",
    "diffuse": "扩散",
    "climax": "高潮",
    "ebb": "退潮",
}
