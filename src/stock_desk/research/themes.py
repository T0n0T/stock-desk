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

#: 一个题材当日至少多少只涨停才算主线（绝对下限）
MIN_THEME_HITS = 5

#: 相对阈值：家数要达到"当日最强题材"的这个比例，才算主线。
#:
#: 为什么必须有相对阈值
#: -----------------
#: 只用绝对阈值（≥5 家）在极端行情里完全失效：
#: 2026-11-27 有 422 家涨停，按 ≥5 家筛出 **23 个"主线"**——
#: 23 个主线等于没有主线，"只做主线"这条纪律被稀释成"什么都能做"。
#:
#: 养家说的主线是资金合力最集中的方向。422 家涨停的日子里，
#: 14 家（商业航天）是次要题材，56 家（人形机器人）才是主线。
#: 所以用相对比例：家数 ≥ 当日最强题材 × 0.3。
#:
#: 实测效果：
#:   2026-11-27  最强 56 家 → 门槛 17 家 → 8 个主线（原 23 个）
#:   2026-11-25  最强  6 家 → 门槛  5 家（绝对下限生效）→ 2 个主线
THEME_RATIO = 0.3

#: 标签拆分符
SEP = "+"

#: 噪音标签：不是题材，是事件或个股动作
NOISE = {
    # ── 时间性业绩事件（最大的假主线来源，一年 1,676 条）──
    "一季报增长",
    "三季报增长",
    "中报预增",
    "年报预增",
    "业绩增长",
    "业绩预增",
    "扭亏为盈",
    "摘帽",
    "高送转",
    "业绩超预期",
    # ── 个股动作 ──
    "回购",
    "增持",
    "中标",
    "签订",
    "战略合作",
    "新签订单增长",
    "转型升级预期",
    "股权激励",
    "员工持股",
    "并购重组",
    "定增",
    "可转债",
    "国资入股",
    "实控人变更",
    "控制权变更",
    "股权转让",
    "重大合同",
    "项目中标",
    "产品涨价",
    "订单增长",
    # ── 非产业属性的市场标签 ──
    "ST板块",
    "次新股",
    "破净",
    "低价股",
    "壳资源",
}

#: 同义写法归并。key 是实际出现的标签，value 是规范名。
#: 只归并**同一件事的不同叫法**，不跨产品线——CPO/光模块/PCB 是不同产品，
#: 虽然常同涨但不合并，否则会把不同炒作阶段混成一锅。
SYNONYMS: dict[str, str] = {
    # 机器人
    "机器人": "人形机器人",
    "机器人概念": "人形机器人",
    # 算力
    "算力": "算力租赁",
    "AI算力": "算力租赁",
    "算力概念": "算力租赁",
    "东数西算": "算力租赁",
    "IDC": "数据中心",
    # 半导体
    "半导体": "半导体设备",
    "芯片": "半导体设备",
    "半导体概念": "半导体设备",
    # 国企（"国企改革"是 A 股真实存在的炒作主线）
    "央企": "国企改革",
    "国企": "国企改革",
    "上海国资": "国企改革",
    "北京国资": "国企改革",
    "地方国资": "国企改革",
    # 航天
    "航天": "商业航天",
    "卫星": "商业航天",
    "卫星互联网": "商业航天",
    # 医药
    "医药": "创新药",
    "CXO": "创新药",
    # 新能源
    "锂电": "固态电池",
    "钠电池": "固态电池",
    "电池": "固态电池",
}


def normalize(tag: str) -> str:
    """把标签归一成规范名。"""
    return SYNONYMS.get(tag, tag)


@dataclass(frozen=True)
class ThemeInfo:
    """某只票在当日题材格局中的位置。"""

    ts_code: str
    tags: tuple[str, ...]  # 该股的全部题材标签
    matched: tuple[str, ...]  # 命中的主线题材
    main_themes: tuple[tuple[str, int], ...]  # 当日主线排行 [(题材, 家数)]
    is_mainline: bool  # 是否在任一主线上

    def as_evidence(self) -> list[tuple[str, object, str]]:
        out: list[tuple[str, object, str]] = [
            ("theme_tags", SEP.join(self.tags) or "无", "该股涨停时的题材标签"),
            ("theme_is_mainline", self.is_mainline, "是否属于当日主线题材（养家体系硬条件）"),
        ]
        if self.matched:
            out.append(("theme_matched", SEP.join(self.matched), "命中的主线题材"))
        if self.main_themes:
            top = "、".join(f"{t}({n}家)" for t, n in self.main_themes[:5])
            out.append(("theme_top5", top, "当日涨停家数最多的题材"))
        return out


def _split_tags(desc: str | None) -> tuple[str, ...]:
    """拆标签 → 剔噪音 → 归并同义 → 去重。

    顺序不能换：先剔噪音再归并，否则噪音会被归并成题材。
    """
    if not desc:
        return ()
    parts = [p.strip() for p in str(desc).split(SEP)]
    normalized = []
    for p in parts:
        if not p or p in NOISE:
            continue
        n = normalize(p)
        if n and n not in NOISE:
            normalized.append(n)
    # 去重但保序（set 会打乱，报告里不好看）
    seen: set[str] = set()
    out = []
    for t in normalized:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return tuple(out)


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


def main_themes(
    con: duckdb.DuckDBPyConnection, day: dt.date, min_hits: int | None = None
) -> list[tuple[str, int]]:
    """当日主线题材排行（按家数降序）。

    门槛 = max(绝对下限, 当日最强题材 × THEME_RATIO)。
    绝对下限防止清淡行情里只有 1 家也算主线；
    相对阈值防止火爆行情里筛出二三十个"主线"。
    """
    counts = theme_counts(con, day)
    if not counts:
        return []
    top = max(counts.values())
    threshold = max(
        min_hits if min_hits is not None else MIN_THEME_HITS,
        int(top * THEME_RATIO),
    )
    ranked = [(t, n) for t, n in counts.items() if n >= threshold]
    ranked.sort(key=lambda x: (-x[1], x[0]))
    return ranked


def assess(
    con: duckdb.DuckDBPyConnection, tag_day: dt.date, ts_code: str, rank_day: dt.date | None = None
) -> ThemeInfo | None:
    """判定该股在当日题材格局中的位置。

    **两个日期必须分开，这是踩过的坑**：

    * ``tag_day``：取该股题材标签的日子，必须是它**涨停那天（T+0）**。
      断板日不在涨停池，取不到 lu_desc。
    * ``rank_day``：算主线排行的日子，必须是**观察日**。
      养家问的是"此刻市场的主线是什么"——那是当下的问题。
      早期版本两者都用 T+0，结果 T+0 只有 30 家涨停时，
      主线排行变成"流感 6 家、国企改革 5 家"，完全失真。

    返回 None 表示该股在 tag_day 不在涨停池里（无法取题材标签）。
    """
    rank_day = rank_day or tag_day
    row = con.execute(
        """
        SELECT lu_desc FROM stock_limit_list_ths
        WHERE limit_type = '涨停池' AND trade_date = ? AND ts_code = ?
        LIMIT 1
        """,
        [tag_day, ts_code],
    ).fetchone()
    if row is None:
        return None

    tags = _split_tags(row[0])
    ranked = main_themes(con, rank_day)
    noise_only = not tags  # 只有噪音标签或没有标签

    if noise_only:
        # 没有有效题材标签：无法判定是否主线，保守视为"不在主线"
        return ThemeInfo(
            ts_code=ts_code,
            tags=(),
            matched=(),
            main_themes=tuple(ranked),
            is_mainline=False,
        )

    top = {t for t, _ in ranked}
    matched = tuple(t for t in tags if t in top)
    return ThemeInfo(
        ts_code=ts_code,
        tags=tags,
        matched=matched,
        main_themes=tuple(ranked),
        is_mainline=bool(matched),
    )


def market_mainline(con: duckdb.DuckDBPyConnection, day: dt.date) -> list[tuple[str, int]]:
    """当日主线题材（不针对个股）。供报告头部展示。"""
    return main_themes(con, day)
