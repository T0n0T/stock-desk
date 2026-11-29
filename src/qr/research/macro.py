"""宏观与政策环境层：给个股判断提供"现在是什么季节"。

为什么单独一层
--------------
个股舆情回答"这家公司出了什么事"，宏观政策回答"现在大环境允许什么"。
两件事混在一个模块里，必然导致提示词里"公司公告"和"国务院文件"平铺，
模型分不清哪个是**对这只票**的、哪个是**对整个市场**的。

所以：
* ``sentiment.py``  → 个股层（公告 / 研报 / 互动易）
* ``macro.py``      → 环境层（政策 / 新闻联播 / 宏观长新闻）

文本处理的核心原则
------------------
**这些数据没有结构化输出的可能，全是文本。** 实测（2026-11）：

| 源 | 实际字段 | 有无正文 |
|---|---|---|
| npr 国家政策库 | pubtime/title/puborg | **无**，只有标题 |
| cctv_news 新闻联播 | title/content | 有，200~300 字 |
| major_news 宏观长新闻 | title/pub_time/src/url | **无**，只有标题 |
| cn_m / shibor_lpr | 纯数值 | 结构化 ✓ |

所以不能"把文本丢给模型让它总结"——政策库一天几十条标题，
一个月上千条，塞进上下文既花钱又淹没重点。

采用三层处理：

1. **检索**：只取时间窗口内的，不取全量
2. **关键词命中**：用可审计的关键词表判断"这条跟我关注的题材有关吗"
3. **原文摘录**：命中的给出**原始标题/正文片段**，不做二次概括

第 3 点是纪律：**摘要就是失真**。模型看到"三部门印发《新一代通信网
建设实施方案》"原文，比看到"政策支持通信产业"这种概括有用得多。

置信度边界
----------
这些是**环境信息，不是个股证据**。政策标题命中某个题材，
不等于该公司受益——中间隔着产业链传导、订单落地、业绩体现，
任何一环都可能断。所以：
* 输出一律标注 ``kb_claim`` 而非 ``db_evidence``
* 置信度最高 medium，且必须写明"政策→业绩的证据链未验证"
"""

from __future__ import annotations

import datetime as dt
import logging
import math
from dataclasses import dataclass, field

MAX_ROWS = 40
LOGGER = logging.getLogger(__name__)


class MacroError(RuntimeError):
    pass


class Unavailable(MacroError):
    """tushare 不可用。"""


def _pro():
    try:
        import tushare as ts
    except ImportError as e:
        raise Unavailable("tushare 未安装") from e
    import os

    token = os.environ.get("TUSHARE_TOKEN")
    if not token:
        raise Unavailable("TUSHARE_TOKEN 未设置")
    return ts.pro_api(token)


def _d(day: dt.date) -> str:
    return day.strftime("%Y%m%d")


@dataclass(frozen=True)
class MacroItem:
    """一条环境信息。"""

    day: dt.date
    kind: str  # policy / cctv / news
    title: str
    org: str = ""  # 发布机构 / 来源
    body: str = ""  # 正文（只有 cctv 有）
    url: str = ""
    hits: tuple[str, ...] = ()  # 命中的关键词（标题优先）
    #: strong = 标题命中（主题相关）；weak = 仅正文命中（顺带提及）
    strength: str = "none"

    @property
    def kind_label(self) -> str:
        return {"policy": "政策", "cctv": "新闻联播", "news": "宏观新闻"}.get(self.kind, self.kind)

    @property
    def is_strong(self) -> bool:
        return self.strength == "strong"


@dataclass
class MacroBundle:
    items: list[MacroItem] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    #: 宏观数值指标（这部分是真结构化的）
    numbers: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.items) or bool(self.numbers)


def _safe(day_str: str) -> dt.date | None:
    s = str(day_str or "").replace("-", "")[:8]
    if len(s) != 8:
        return None
    try:
        return dt.datetime.strptime(s, "%Y%m%d").date()
    except ValueError:
        return None


def match_keywords(text: str, keywords: list[str]) -> tuple[str, ...]:
    """返回文本命中的关键词。纯字符串匹配，可审计。"""
    if not text:
        return ()
    return tuple(k for k in keywords if k in text)


#: 标题至少命中几个关键词才算"相关"。1 个就够——政策标题很短，
#: 命中一个题材词通常就是主题相关。
TITLE_MIN_HITS = 1


def relevance(item: MacroItem, keywords: list[str]) -> str:
    """判定一条环境信息与关注题材的相关度。

    为什么要分级（实测教训）
    --------------------
    早期只做全文匹配（标题+正文），结果噪音压过信号：
    2026-11-27 那次，标题命中 3 条真信号，仅正文命中 9 条全是噪音——
    「河湖安澜 碧水长流」正文 1331 字提了一句"人工智能"就算命中，
    「神舟飞船返回」提了"通信"也算命中。

    **标题是主题，正文只是提及。** 两者的相关性差一个数量级：

    * ``strong``：标题命中题材词 → 这条新闻/政策就是这个主题的
    * ``weak``：只有正文命中 → 大概率是顺带提及，只能做弱提示
    * ``none``：都没命中
    """
    if not keywords:
        return "none"
    t_hits = match_keywords(item.title, keywords)
    if len(t_hits) >= TITLE_MIN_HITS:
        return "strong"
    b_hits = match_keywords(item.body, keywords)
    if b_hits:
        return "weak"
    return "none"


def _finalize(items: list[MacroItem], keywords: list[str]) -> list[MacroItem]:
    """统一打上 hits + strength。避免每个 fetch 各算一遍不一致。"""
    out = []
    for it in items:
        lvl = relevance(it, keywords)
        if lvl == "none":
            continue
        if lvl == "strong":
            hits = match_keywords(it.title, keywords)
        else:
            hits = match_keywords(it.body, keywords)
        out.append(
            MacroItem(
                day=it.day,
                kind=it.kind,
                title=it.title,
                org=it.org,
                body=it.body,
                url=it.url,
                hits=hits,
                strength=lvl,
            )
        )
    return out


def fetch_policy(
    as_of: dt.date, lookback_days: int = 30, keywords: list[str] | None = None
) -> list[MacroItem]:
    """国家政策库。**只有标题，没有正文**——这是接口限制，不是取舍。

    正因为没有正文，政策库天然不会产生"仅正文命中"的噪音，
    标题命中就是全部信号。
    """
    pro = _pro()
    start = as_of - dt.timedelta(days=lookback_days)
    try:
        df = pro.npr(start_date=_d(start), end_date=_d(as_of))
    except Exception as e:
        raise MacroError(f"npr 取数失败: {e}") from e

    raw = []
    # 注意：npr 按发布时间倒序返回，head(MAX_ROWS) 会截掉较早的政策。
    # 30 天窗口内政策可能有上百条，只取前 40 条会让"算力"这类
    # 不是最近发布的题材永远命中不到。所以区间内全量取，不过早截断。
    for r in df.to_dict("records"):
        day = _safe(r.get("pubtime") or "")
        if day is None or day > as_of:
            continue
        raw.append(
            MacroItem(
                day=day,
                kind="policy",
                title=str(r.get("title") or ""),
                org=str(r.get("puborg") or ""),
            )
        )
    return _finalize(raw, keywords or [])


def fetch_cctv(
    as_of: dt.date, lookback_days: int = 7, keywords: list[str] | None = None
) -> list[MacroItem]:
    """新闻联播。**唯一有正文的源**，每条 200~300 字。

    实测 cctv_news 每天都有数据（含周末），不报错，所以直接按天递减。
    """
    pro = _pro()
    raw = []
    for i in range(max(1, lookback_days)):
        day = as_of - dt.timedelta(days=i)
        try:
            df = pro.cctv_news(date=_d(day))
        except Exception:
            LOGGER.debug("cctv_news unavailable for %s", day, exc_info=True)
            continue
        for r in df.to_dict("records"):
            raw.append(
                MacroItem(
                    day=day,
                    kind="cctv",
                    title=str(r.get("title") or ""),
                    body=str(r.get("content") or ""),
                )
            )
    return _finalize(raw, keywords or [])


def fetch_news(
    as_of: dt.date, lookback_days: int = 7, keywords: list[str] | None = None
) -> list[MacroItem]:
    """宏观长新闻。

    **注意**：早期实测带 ``start_date/end_date`` 曾返回 0 行，
    但重试三次均返回 800 行——那是一次瞬时波动，不是接口特性。
    现在正常传区间；同时保留按日期兜底过滤，因为接口的区间
    语义不完全可靠（返回条数可能超出区间）。
    """
    pro = _pro()
    start = as_of - dt.timedelta(days=lookback_days)
    try:
        df = pro.major_news(
            start_date=start.strftime("%Y%m%d") + " 00:00:00",
            end_date=as_of.strftime("%Y%m%d") + " 23:00:00",
        )
    except Exception as e:
        raise MacroError(f"major_news 取数失败: {e}") from e

    if df is None or len(df) == 0:
        # 区间查询空 → 退回全量再本地过滤（宁可多拉，不漏数据）
        try:
            df = pro.major_news()
        except Exception as e:
            raise MacroError(f"major_news 全量取数失败: {e}") from e

    cutoff = as_of - dt.timedelta(days=lookback_days)
    raw = []
    for r in df.to_dict("records"):
        day = _safe(r.get("pub_time") or "")
        if day is None or day > as_of or day < cutoff:
            continue
        raw.append(
            MacroItem(
                day=day,
                kind="news",
                title=str(r.get("title") or ""),
                org=str(r.get("src") or ""),
                url=str(r.get("url") or ""),
            )
        )
        if len(raw) >= MAX_ROWS:
            break
    return _finalize(raw, keywords or [])


def fetch_numbers(as_of: dt.date, *, include_undated_monthly: bool = True) -> dict[str, float]:
    """宏观数值（这部分是真结构化的，可以放心用）。"""
    pro = _pro()
    out: dict[str, float] = {}
    month = _d(as_of)[:6]
    try:
        df = pro.cn_m(start_m=month[:4] + "01", end_m=month) if include_undated_monthly else None
        if df is not None and len(df):
            r = df.iloc[0]
            for k, label in (("m1_yoy", "M1同比"), ("m2_yoy", "M2同比")):
                v = r.get(k)
                if v is not None and math.isfinite(float(v)):
                    out[label] = round(float(v), 2)
    except Exception:
        LOGGER.debug("cn_m unavailable", exc_info=True)
    try:
        df = pro.shibor_lpr(start_date=_d(as_of - dt.timedelta(days=30)), end_date=_d(as_of))
        if len(df):
            r = df.iloc[0]
            for k, label in (("1y", "LPR_1Y"), ("5y", "LPR_5Y")):
                v = r.get(k)
                if v is not None and math.isfinite(float(v)):
                    out[label] = round(float(v), 2)
    except Exception:
        LOGGER.debug("shibor_lpr unavailable", exc_info=True)
    return out


def collect(
    as_of: dt.date,
    *,
    keywords: list[str] | None = None,
    policy_days: int = 30,
    news_days: int = 7,
    include_undated_monthly: bool = True,
) -> MacroBundle:
    """取 as_of 时点的宏观政策环境。

    实测各源的有效性（2026-11 验证，判断题材催化时）
    ---------------------------------------------
    * ``npr`` 政策库：**近 30 天仅 41 条，且全是部委发文**（技工教育、
      心理健康、帮扶资金）。它是"部委公文库"，不是产业政策库，
      题材命中率极低（"算力/人工智能/芯片" 0 条）。
      保留但**不作为主要依据**。
    * ``cctv_news``：**题材信号最强**。每天 12~14 条、有正文，
      "人工智能+制造专项行动"这类真催化就在这里。
    * ``major_news``：卖方与媒体观点，噪音多但有行业解读。

    所以默认给的窗口：政策 30 天（低频，需要长窗口），
    新闻联播和长新闻 7 天（高频，短窗口够）。
    """
    b = MacroBundle()
    for name, fn in (
        ("npr", lambda: fetch_policy(as_of, policy_days, keywords)),
        ("cctv_news", lambda: fetch_cctv(as_of, min(news_days, 7), keywords)),
        ("major_news", lambda: fetch_news(as_of, news_days, keywords)),
    ):
        try:
            b.items.extend(fn())
        except (MacroError, Unavailable):
            b.failed.append(name)
        except Exception:
            b.failed.append(name)
    try:
        b.numbers = fetch_numbers(as_of, include_undated_monthly=include_undated_monthly)
    except Exception:
        b.failed.append("cn_m/shibor_lpr")

    # 排序：标题命中优先，然后按日期倒序
    b.items.sort(key=lambda x: (not x.is_strong, -x.day.toordinal()))
    return b


def evidence_for_prompt(
    bundle: MacroBundle, max_strong: int = 8, max_weak: int = 3
) -> list[tuple[str, object, str]]:
    """给 LLM 的环境证据。**保留原始标题，不做二次概括。**

    只输出命中的条目，且强命中（标题）与弱命中（仅正文）分开列，
    强命中在前。**弱命中单独标注"仅正文提及"**——否则模型会把
    「河湖安澜」这种正文顺带提到"人工智能"的新闻当成产业政策。
    """
    out: list[tuple[str, object, str]] = []
    for label, v in bundle.numbers.items():
        out.append((f"macro_{label}", v, "宏观数值（结构化，可直接引用）"))

    strong = [it for it in bundle.items if it.is_strong]
    weak = [it for it in bundle.items if not it.is_strong]

    if not strong and not weak:
        out.append(
            ("macro_policy_hits", 0, "近窗口内政策/新闻未命中该标的题材关键词（不等于没有影响）")
        )

    for it in strong[:max_strong]:
        body = ""
        if it.body:
            body = "｜" + it.body[:150].replace("\n", " ")
        out.append(
            (
                f"macro_{it.kind}",
                f"{it.day} {it.title}{body}",
                f"{it.kind_label}，**标题命中**：{'/'.join(it.hits)}"
                + (f"，来源 {it.org}" if it.org else "")
                + "（政策到业绩的传导未验证，只能作为环境判断）",
            )
        )

    for it in weak[:max_weak]:
        out.append(
            (
                f"macro_{it.kind}_weak",
                f"{it.day} {it.title}",
                (
                    f"{it.kind_label}，**仅正文提及**：{'/'.join(it.hits)}"
                    "（不是该条新闻的主题，参考价值低）"
                ),
            )
        )

    if bundle.failed:
        out.append(
            ("macro_failed_sources", ",".join(bundle.failed), "取数失败的源（失败不等于没有政策）")
        )
    return out
