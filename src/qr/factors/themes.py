"""题材主线判定：炒股养家体系"只做主线"的落地。

为什么需要这个
--------------
养家原话："我只做主线（10 年 2010 只票全是轮动出来的）"。
不在主线上的票，即使形态完美，接力的资金也不会来——因为没有合力。

怎么判定主线
------------
``stock_limit_list_ths.lu_desc`` 是 ``+`` 分隔的题材标签串，例如
``"算力+存储新品+战略合作"``。把它拆成单个标签，统计**当日涨停股中
每个标签出现的次数**，次数够多的就是主线。

这是可解释的：不是模型猜的，是当日资金用真金白银投票的结果。

阈值选择
--------
``MIN_THEME_HITS = 5``：一个标签当日至少有 5 只涨停股带上，
才算形成合力。低于 5 家是零星个股行为，不构成板块效应。

这个阈值是经验值，不是精算结果——但它可调、可回测，
不像"感觉这个板块挺热"那样无法验证。
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import duckdb

#: 一个题材当日至少多少只涨停才算主线
MIN_THEME_HITS = 5

#: 标签拆分符
SEP = "+"

#: 噪音标签：这些是描述个股状态的，不是题材
NOISE = {
    "回购", "增持", "中标", "签订", "战略合作", "新签订单增长", "转型升级预期",
    "业绩预增", "股权激励", "员工持股", "并购重组", "定增", "可转债",
    "国资入股", "实控人变更", "扭亏为盈", "摘帽", "高送转",
}


@dataclass(frozen=True)
class ThemeInfo:
    """某只票在当日题材格局中的位置。"""

    ts_code: str
    tags: tuple[str, ...]          # 该股的全部题材标签
    matched: tuple[str, ...]       # 命中的主线题材
    main_themes: tuple[tuple[str, int], ...]  # 当日主线排行 [(题材, 家数)]
    is_mainline: bool              # 是否在任一主线上

    def as_evidence(self) -> list[tuple[str, object, str]]:
        out: list[tuple[str, object, str]] = [
            ("theme_tags", SEP.join(self.tags) or "无", "该股涨停时的题材标签"),
            ("theme_is_mainline", self.is_mainline,
             "是否属于当日主线题材（养家体系硬条件）"),
        ]
        if self.matched:
            out.append(("theme_matched", SEP.join(self.matched),
                        "命中的主线题材"))
        if self.main_themes:
            top = "、".join(f"{t}({n}家)" for t, n in self.main_themes[:5])
            out.append(("theme_top5", top, "当日涨停家数最多的题材"))
        return out


def _split_tags(desc: str | None) -> tuple[str, ...]:
    if not desc:
        return ()
    parts = [p.strip() for p in str(desc).split(SEP)]
    return tuple(p for p in parts if p and p not in NOISE)


def theme_counts(con: duckdb.DuckDBPyConnection, day: dt.date) -> dict[str, int]:
    """当日每个题材标签的涨停家数。"""
    rows = con.execute(
        """
        SELECT ts_code, lu_desc FROM stock_limit_list_ths
        WHERE limit_type = '涨停池' AND trade_date = ?
        """,
        [day],
    ).fetchall()
    counts: dict[str, int] = {}
    for _, desc in rows:
        # 同一只票同一标签只计一次（tags 已是集合语义）
        for t in set(_split_tags(desc)):
            counts[t] = counts.get(t, 0) + 1
    return counts


def main_themes(con: duckdb.DuckDBPyConnection, day: dt.date,
                min_hits: int = MIN_THEME_HITS) -> list[tuple[str, int]]:
    """当日主线题材排行。"""
    counts = theme_counts(con, day)
    ranked = [(t, n) for t, n in counts.items() if n >= min_hits]
    ranked.sort(key=lambda x: (-x[1], x[0]))
    return ranked


def assess(con: duckdb.DuckDBPyConnection, day: dt.date,
           ts_code: str) -> ThemeInfo | None:
    """判定该股在当日题材格局中的位置。

    返回 None 表示该股当日不在涨停池里（无法取题材标签）。
    """
    row = con.execute(
        """
        SELECT lu_desc FROM stock_limit_list_ths
        WHERE limit_type = '涨停池' AND trade_date = ? AND ts_code = ?
        LIMIT 1
        """,
        [day, ts_code],
    ).fetchone()
    if row is None:
        return None

    tags = _split_tags(row[0])
    ranked = main_themes(con, day)
    noise_only = not tags  # 只有噪音标签或没有标签

    if noise_only:
        # 没有有效题材标签：无法判定是否主线，保守视为"不在主线"
        return ThemeInfo(
            ts_code=ts_code, tags=(), matched=(), main_themes=tuple(ranked),
            is_mainline=False,
        )

    matched = tuple(t for t in tags if any(t == mt for mt, _ in ranked))
    return ThemeInfo(
        ts_code=ts_code, tags=tags, matched=matched,
        main_themes=tuple(ranked), is_mainline=bool(matched),
    )


def market_mainline(con: duckdb.DuckDBPyConnection, day: dt.date) -> list[tuple[str, int]]:
    """当日主线题材（不针对个股）。供报告头部展示。"""
    return main_themes(con, day)
