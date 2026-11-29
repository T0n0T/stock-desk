"""舆情数据层：tushare 公告 / 研报 / 互动易 / 新闻。

**日期格式陷阱（踩过）**
------------------------
tushare 的 ``start_date``/``end_date`` 必须是 ``YYYYMMDD``（无横线）。
传 ``2026-11-25`` 不会报错，而是**静默忽略区间**，返回全表最新数据。
这个坑极难发现——结果看起来"有数据"，其实是错的日期范围。

因此本模块统一用 ``_d()`` 转格式，禁止直接传字符串。

数据权重（一手 > 二手）
-----------------------
1. ``irm_qa_*``  互动易：公司自己回答投资者，**一手**
2. ``anns_d``    公告：法定披露，**一手**
3. ``research_report`` 研报：卖方观点，**二手**，需标注机构立场
4. ``news`` / ``major_news`` 新闻：媒体解读，**二手/三手**

调用方必须保留这个层级，不能让研报观点冒充公司披露。
"""

from __future__ import annotations

import datetime as dt
import os
import warnings
from dataclasses import dataclass, field

warnings.filterwarnings("ignore")

MAX_ROWS_PER_SOURCE = 30


class SentimentError(RuntimeError):
    pass


class Unavailable(SentimentError):
    """tushare 不可用（无 token / 无权限）。必须显式失败。"""


def _d(day: dt.date) -> str:
    """tushare 日期格式：YYYYMMDD，**不能带横线**。"""
    return day.strftime("%Y%m%d")


def _pro():
    try:
        import tushare as ts
    except ImportError as e:
        raise Unavailable("tushare 未安装") from e
    token = os.environ.get("TUSHARE_TOKEN")
    if not token:
        raise Unavailable("环境变量 TUSHARE_TOKEN 未设置")
    try:
        return ts.pro_api(token)
    except Exception as e:
        raise Unavailable(f"tushare 初始化失败: {e}") from e


def available() -> tuple[bool, str]:
    try:
        pro = _pro()
    except Unavailable as e:
        return False, str(e)
    try:
        df = pro.anns_d(start_date="20260101", end_date="20260102")
        return True, f"anns_d 可用，样例 {len(df)} 行"
    except Exception as e:
        return False, f"接口不可用: {str(e)[:120]}"


@dataclass(frozen=True)
class NewsItem:
    """一条舆情。``weight`` 表示可信度层级，一手最高。"""

    kind: str  # irm_qa / announcement / research / news
    ts_code: str | None
    day: dt.date
    title: str
    detail: str = ""
    source: str = ""
    weight: int = 2  # 1=一手(公司/交易所)  2=二手(卖方)  3=三手(媒体)

    @property
    def weight_label(self) -> str:
        return {1: "一手", 2: "二手", 3: "三手"}.get(self.weight, "未知")


@dataclass
class SentimentBundle:
    items: list[NewsItem] = field(default_factory=list)
    #: 取数失败的源，必须如实报告，不许当成"没消息"
    failed_sources: list[str] = field(default_factory=list)

    def by_kind(self) -> dict[str, list[NewsItem]]:
        out: dict[str, list[NewsItem]] = {}
        for it in self.items:
            out.setdefault(it.kind, []).append(it)
        return out


def collect(
    ts_code: str, as_of: dt.date, *, lookback_days: int = 14, refresh: bool = True
) -> SentimentBundle:
    """收集该股 as_of 前的舆情。

    **防未来函数**：只取 ``<= as_of`` 的记录。tushare 按日期区间拉取，
    因此 end_date 直接设为 as_of。
    """
    pro = _pro()
    start = as_of - dt.timedelta(days=lookback_days)
    bundle = SentimentBundle()

    # 1. 公告（一手）
    try:
        df = pro.anns_d(ts_code=ts_code, start_date=_d(start), end_date=_d(as_of))
        for r in df.head(MAX_ROWS_PER_SOURCE).to_dict("records"):
            ad = str(r.get("ann_date") or "")
            try:
                day = dt.datetime.strptime(ad, "%Y%m%d").date()
            except ValueError:
                continue
            if day > as_of:
                continue
            bundle.items.append(
                NewsItem(
                    kind="announcement",
                    ts_code=r.get("ts_code"),
                    day=day,
                    title=str(r.get("title") or ""),
                    source=str(r.get("url") or ""),
                    weight=1,
                )
            )
    except Exception:
        bundle.failed_sources.append("anns_d")

    # 2. 互动易（一手，公司亲口回答）
    for suffix, api in (("SH", "irm_qa_sh"), ("SZ", "irm_qa_sz")):
        if not ts_code.endswith(f".{suffix}"):
            continue
        try:
            df = getattr(pro, api)(ts_code=ts_code, start_date=_d(start), end_date=_d(as_of))
            for r in df.head(MAX_ROWS_PER_SOURCE).to_dict("records"):
                td = str(r.get("trade_date") or "")
                try:
                    day = dt.datetime.strptime(td, "%Y%m%d").date()
                except ValueError:
                    continue
                if day > as_of:
                    continue
                q = str(r.get("q") or "").strip()
                a = str(r.get("a") or "").strip()
                bundle.items.append(
                    NewsItem(
                        kind="irm_qa",
                        ts_code=r.get("ts_code"),
                        day=day,
                        title=q[:200],
                        detail=a[:500],
                        weight=1,
                    )
                )
        except Exception:
            bundle.failed_sources.append(api)

    # 3. 研报（二手，卖方观点）
    try:
        df = pro.research_report(ts_code=ts_code, start_date=_d(start), end_date=_d(as_of))
        for r in df.head(MAX_ROWS_PER_SOURCE).to_dict("records"):
            td = str(r.get("trade_date") or "")
            try:
                day = dt.datetime.strptime(td, "%Y%m%d").date()
            except ValueError:
                continue
            if day > as_of:
                continue
            inst = r.get("inst_csname") or ""
            bundle.items.append(
                NewsItem(
                    kind="research",
                    ts_code=r.get("ts_code"),
                    day=day,
                    title=str(r.get("title") or ""),
                    detail=f"机构：{inst}｜类型：{r.get('report_type') or '-'}"
                    f"｜分析师：{r.get('author') or '-'}",
                    source=str(r.get("url") or ""),
                    weight=2,
                )
            )
    except Exception:
        bundle.failed_sources.append("research_report")

    bundle.items.sort(key=lambda x: (x.weight, -x.day.toordinal()))
    return bundle


def format_for_prompt(bundle: SentimentBundle) -> str:
    """格式化成提示词片段。**空与失败必须区分开写。**"""
    if not bundle.items and not bundle.failed_sources:
        return ""

    lines: list[str] = []
    groups = bundle.by_kind()
    labels = {
        "announcement": "公告（交易所法定披露 · 一手）",
        "irm_qa": "互动易问答（公司亲口回答 · 一手）",
        "research": "卖方研报（机构观点 · 二手，可能带立场）",
        "news": "媒体新闻（三手，仅作线索）",
    }
    for kind, items in groups.items():
        lines.append(f"## {labels.get(kind, kind)}")
        for it in items[:12]:
            lines.append(f"- {it.day} 【{it.weight_label}】{it.title}")
            if it.detail:
                lines.append(f"    {it.detail[:200]}")
        lines.append("")

    if bundle.failed_sources:
        lines.append("## 取数失败（这些源没查到，不等于没有消息）")
        lines.append(f"- {', '.join(bundle.failed_sources)}")
    return "\n".join(lines)


def cache_stats() -> dict:
    return {"note": "舆情不走本地缓存，每次直连 tushare（数据量小、时效敏感）"}
