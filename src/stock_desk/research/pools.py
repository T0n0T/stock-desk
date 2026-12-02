"""筛选层：三位正交投资人各自拥有独立的候选池。

设计原则
--------
- 投资人的选股逻辑正交，候选池必须独立，绝不共用一套初筛。
- **巴菲特（``quality_screen``）**：多估值锚 + 产业穿透 + ai-berkshire 7 条去劣指标与豁免规则：
  1. 产业穿透分类（``sector_archetype``）：
     - ``financial``（银行/保险/多元金融/证券）：豁免毛利率与利息覆盖，侧重 ROE 与 PB/股息率；
     - ``utility_dividend``（水电/公用/电信运营/路桥/港口/铁路等）：侧重稳定现金流与股息率；
     - ``cyclical``（煤炭/石油/有色/钢铁/化工/航运等强周期）：强制参考 PB 5 年分位，防止周期顶部低 PE 陷阱；
     - ``general_franchise``（消费/医药/制造/科技等一般商业）：经典 7 条去劣 + 多估值锚。
  2. Stage 1（DuckDB 全市场时点初筛，严格 ``trade_date <= day``）：
     命中任一估值通道即可入围：
     - 传统估值通道：``pe_quantile_5y < 50%``（非强周期，或强周期同时 ``pb_quantile_5y < 50%``）；
     - 破净/红利通道：``(pb < 1.2 OR pb_quantile_5y < 40%) AND dv_ttm >= 3.5%``（覆盖银行等 PE 失灵标的）；
     - 大盘蓝筹红利通道：``pe_ttm <= 22 AND dv_ttm >= 3.0% AND total_mv >= 500 亿元``（覆盖水电/公用等核心资产）。
     排序使用综合得分（估值安全边际 + 股息率 + 市值权重），避免低 PE 分位小票挤出大盘核心资产。
  3. Stage 2（Tushare ``ann_date <= day`` 精筛）：
     逐只校验 7 条去劣指标 + 3 条豁免 + 金融行业豁免，并补充 ``fcf_yield_pct``、``peg``、``pb_quantile_5y``；
     无 ``TUSHARE_TOKEN`` 时明确标注 ``quality_screen_status = "unverified_tushare"``。
- **炒股养家（``yangjia_emotion_pool``）**：情绪周期 + 涨停题材主线 + 人气龙头（分歧买龙 / 换手龙头 / 主线容量中军）：
  1. 情绪闸门：``ebb``（退潮）空仓返回空池；``climax``（高潮一致）仅允许输出已有龙头用于风险/止盈复核或低位分歧观察，策略硬规则禁止追高加仓；
  2. 题材主线：直接从 ``stock_limit_list_ths`` 提取近 5 个交易日涨停资金合力主线（而非仅看申万行业）；
  3. 入池三类人气标的（成交额 >= 2 亿元，剔除纯一字缩量板）：
     - ``mainline_leader``：当日涨停且命中近 5 日主线或连板高度前排（充分换手，``turnover_rate >= 3%``）；
     - ``divergence_leader``：近 3 个交易日有涨停（高人气/主线基因），当日出现放量分歧或弱转强承接（收阳/抗跌且站稳 5 日线附近，如 11-18/11-23 分歧转一致节奏）；
     - ``mainline_capacity``：命中主线题材（近 10 日内涨停带上主线标签）且当日成交额 >= 10 亿元、涨幅 >= 3%、站上 5 日线的容量人气中军。
- **作手新一（``zuoshou_rebound_pool``）**：涨停题材主线 / 高人气连板票的多日弱转强反包：
  1. 情绪闸门：``ebb``（退潮）返回空池；
  2. 人气基因（不限申万行业）：近 6 个交易日内有 ``>= 2`` 次涨停，或近 6 个交易日涨停且 ``lu_desc`` 命中近 5 日涨停题材主线；
  3. 多日弱转强反包信号：
     - 在近 6 个交易日涨停之后（``T-6 ~ T-1``）出现分歧断板阴线（未涨停且 ``close < open`` 或 ``pct_chg < 0``），记录分歧锚点 ``break_date`` 与 ``break_open``；
     - 当日（``day``）收盘反包该分歧阴线开盘价（``close >= break_open``），且当日走强（``pct_chg >= 3%`` 或收阳且高于 ``break_open``），成交额 >= 3 亿元，收盘站上 5 日线（``dist_ma5_pct >= 0``）。

统一接口：``pool_for(pool, con, day, **kw) -> pl.DataFrame``，列至少含 ``ts_code``。
"""

from __future__ import annotations

import datetime as dt
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import duckdb
import polars as pl

from stock_desk.research import fundamentals as fund_mod
from stock_desk.research import sentiment_cycle, themes

#: 产业穿透分类映射（按 stock_basic.industry 归类）
_FINANCIAL_INDUSTRIES = ("银行", "保险", "多元金融", "证券")
_UTILITY_DIVIDEND_INDUSTRIES = (
    "水力发电",
    "火力发电",
    "新型电力",
    "供气供热",
    "水务",
    "电信运营",
    "公路",
    "路桥",
    "港口",
    "铁路",
    "公共交通",
    "环境保护",
)
_CYCLICAL_INDUSTRIES = (
    "煤炭开采",
    "焦炭加工",
    "石油开采",
    "石油加工",
    "石油贸易",
    "普钢",
    "特种钢",
    "钢加工",
    "铜",
    "铝",
    "铅锌",
    "小金属",
    "黄金",
    "矿物制品",
    "化工原料",
    "化纤",
    "农药化肥",
    "染料涂料",
    "塑料",
    "橡胶",
    "水泥",
    "玻璃",
    "水运",
    "造纸",
)


def classify_sector_archetype(industry: str | None) -> str:
    """按申万/基础行业归类产业穿透原型。"""
    if not industry:
        return "general_franchise"
    text = str(industry).strip()
    if any(tag in text for tag in _FINANCIAL_INDUSTRIES):
        return "financial"
    if any(tag in text for tag in _UTILITY_DIVIDEND_INDUSTRIES):
        return "utility_dividend"
    if any(tag in text for tag in _CYCLICAL_INDUSTRIES):
        return "cyclical"
    return "general_franchise"


def _table_columns(con: duckdb.DuckDBPyConnection, table: str) -> set[str]:
    try:
        rows = con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'main' AND table_name = ?",
            [table],
        ).fetchall()
    except (duckdb.CatalogException, duckdb.BinderException):
        return set()
    return {str(row[0]).lower() for row in rows}


@dataclass(frozen=True)
class _PointInTimeMeta:
    ctes: str
    joins: str
    name_expr: str
    industry_expr: str
    list_date_expr: str
    status_filter: str
    cte_params: tuple[object, ...]
    select_params: tuple[object, ...]


def _point_in_time_meta(
    con: duckdb.DuckDBPyConnection,
    day: dt.date,
    *,
    point_in_time: bool,
) -> _PointInTimeMeta:
    """Resolve metadata: live screening trusts stock_basic; historical mode uses dated tables."""
    ctes: list[str] = []
    joins: list[str] = []
    cte_params: list[object] = []
    select_params: list[object] = []
    name_sources: list[str] = []
    industry_sources: list[str] = []

    basic_cols = _table_columns(con, "stock_basic")
    if not point_in_time:
        if basic_cols:
            joins.append("LEFT JOIN stock_basic b ON b.ts_code = f.ts_code")
            if "name" in basic_cols:
                name_sources.append("b.name")
            if "industry" in basic_cols:
                industry_sources.append("b.industry")
        list_date_expr = (
            "CASE WHEN b.list_date IS NOT NULL AND b.list_date <= ? THEN b.list_date ELSE NULL END"
            if "list_date" in basic_cols
            else "CAST(NULL AS DATE)"
        )
        if "list_date" in basic_cols:
            select_params.append(day)
        status_filter = "AND b.list_status = 'L'" if "list_status" in basic_cols else ""
        return _PointInTimeMeta(
            ctes="",
            joins=" ".join(joins),
            name_expr=name_sources[0] if name_sources else "CAST(NULL AS VARCHAR)",
            industry_expr=industry_sources[0] if industry_sources else "CAST(NULL AS VARCHAR)",
            list_date_expr=list_date_expr,
            status_filter=status_filter,
            cte_params=(),
            select_params=tuple(select_params),
        )

    nc_cols = _table_columns(con, "stock_namechange")
    if {"ts_code", "name", "start_date"} <= nc_cols:
        if "end_date" in nc_cols:
            nc_where = "start_date <= ? AND (end_date IS NULL OR end_date > ?)"
            cte_params.extend([day, day])
        else:
            nc_where = "start_date <= ?"
            cte_params.append(day)
        ctes.append(
            f"""pit_namechange AS (
                SELECT ts_code, name
                FROM (
                    SELECT ts_code, name,
                           ROW_NUMBER() OVER (PARTITION BY ts_code ORDER BY start_date DESC) AS rn
                    FROM stock_namechange
                    WHERE {nc_where}
                ) t
                WHERE rn = 1
            )"""
        )
        joins.append("LEFT JOIN pit_namechange nc ON nc.ts_code = f.ts_code")
        name_sources.append("nc.name")

    ll_cols = _table_columns(con, "stock_limit_list_ths")
    if {"ts_code", "trade_date", "name"} <= ll_cols:
        ctes.append(
            """pit_limit_name AS (
                SELECT ts_code, name
                FROM (
                    SELECT ts_code, name,
                           ROW_NUMBER() OVER (PARTITION BY ts_code ORDER BY name) AS rn
                    FROM stock_limit_list_ths
                    WHERE trade_date = ? AND name IS NOT NULL AND TRIM(name) <> ''
                ) t
                WHERE rn = 1
            )"""
        )
        cte_params.append(day)
        joins.append("LEFT JOIN pit_limit_name ll ON ll.ts_code = f.ts_code")
        name_sources.append("ll.name")

    sw_cols = _table_columns(con, "index_sw_member")
    sw_name_cols = [col for col in ("l3_name", "l2_name", "l1_name") if col in sw_cols]
    if {"ts_code", "in_date"} <= sw_cols and sw_name_cols:
        if "out_date" in sw_cols:
            sw_where = "in_date <= ? AND (out_date IS NULL OR out_date > ?)"
            cte_params.extend([day, day])
        else:
            sw_where = "in_date <= ?"
            cte_params.append(day)
        sw_expr = (
            sw_name_cols[0] if len(sw_name_cols) == 1 else f"COALESCE({', '.join(sw_name_cols)})"
        )
        ctes.append(
            f"""pit_sw_industry AS (
                SELECT ts_code, industry
                FROM (
                    SELECT ts_code, {sw_expr} AS industry,
                           ROW_NUMBER() OVER (PARTITION BY ts_code ORDER BY in_date DESC) AS rn
                    FROM index_sw_member
                    WHERE {sw_where}
                ) t
                WHERE rn = 1
            )"""
        )
        joins.append("LEFT JOIN pit_sw_industry sw ON sw.ts_code = f.ts_code")
        industry_sources.append("sw.industry")

    need_basic = "list_date" in basic_cols
    if need_basic:
        joins.append("LEFT JOIN stock_basic b ON b.ts_code = f.ts_code")

    name_expr = (
        "CAST(NULL AS VARCHAR)"
        if not name_sources
        else name_sources[0]
        if len(name_sources) == 1
        else f"COALESCE({', '.join(name_sources)})"
    )
    industry_expr = (
        "CAST(NULL AS VARCHAR)"
        if not industry_sources
        else industry_sources[0]
        if len(industry_sources) == 1
        else f"COALESCE({', '.join(industry_sources)})"
    )
    if need_basic:
        list_date_expr = (
            "CASE WHEN b.list_date IS NOT NULL AND b.list_date <= ? THEN b.list_date ELSE NULL END"
        )
        select_params.append(day)
    else:
        list_date_expr = "CAST(NULL AS DATE)"

    return _PointInTimeMeta(
        ctes=", ".join(ctes),
        joins=" ".join(joins),
        name_expr=name_expr,
        industry_expr=industry_expr,
        list_date_expr=list_date_expr,
        status_filter="",
        cte_params=tuple(cte_params),
        select_params=tuple(select_params),
    )


def _q(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pl.DataFrame:
    cur = con.execute(sql, params or [])
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    if not rows:
        return pl.DataFrame({c: [] for c in cols})
    return pl.DataFrame(rows, schema=cols, orient="row", infer_schema_length=None)


def _recent_trade_dates(con: duckdb.DuckDBPyConnection, day: dt.date, count: int) -> list[dt.date]:
    """返回 <= day 的最近 count 个有行情交易日（按时间升序）。"""
    rows = con.execute(
        """
        SELECT trade_date
        FROM (
            SELECT DISTINCT trade_date
            FROM stock_stk_factor_pro
            WHERE trade_date <= ? AND vol > 0
            ORDER BY trade_date DESC
            LIMIT ?
        ) t
        ORDER BY trade_date ASC
        """,
        [day, count],
    ).fetchall()
    return [r[0] for r in rows]


def _rolling_main_themes(
    con: duckdb.DuckDBPyConnection,
    day: dt.date,
    lookback_days: int = 5,
    top_k: int = 8,
) -> list[tuple[str, int]]:
    """统计近 lookback_days 个交易日（含 day）的涨停资金合力主线题材。"""
    dates = _recent_trade_dates(con, day, lookback_days)
    if not dates:
        return []
    ph = ",".join("?" for _ in dates)
    rows = con.execute(
        f"""
        SELECT lu_desc
        FROM stock_limit_list_ths
        WHERE limit_type = '涨停池'
          AND trade_date IN ({ph})
          AND lu_desc IS NOT NULL
        """,
        dates,
    ).fetchall()
    counts: Counter[str] = Counter()
    for (desc,) in rows:
        for tag in themes._split_tags(desc):
            counts[tag] += 1
    if not counts:
        return []
    ranked = counts.most_common()
    top_count = ranked[0][1]
    # 5 日滚动口径：绝对下限 5 家，相对下限取最强题材 20%
    min_hits = max(themes.MIN_THEME_HITS, int(top_count * 0.2))
    out = [(tag, cnt) for tag, cnt in ranked if cnt >= min_hits]
    if not out:
        out = ranked[: min(3, len(ranked))]
    return out[:top_k]


def _parse_board_height(tag: str | None) -> int:
    """从同花顺涨停 tag（如 '3连板' / '6天4板' / '首板'）提取辨识度板数。"""
    if not tag:
        return 0
    text = str(tag).strip()
    if "首板" in text:
        return 1
    # 提取 'X连板' 或 'Y天X板' 中的 X
    digits: list[int] = []
    buf = ""
    for ch in text:
        if ch.isdigit():
            buf += ch
        elif buf:
            digits.append(int(buf))
            buf = ""
    if buf:
        digits.append(int(buf))
    if not digits:
        return 1
    return digits[-1]


# ─────────────────────────── 1. 巴菲特：多估值锚 + 产业穿透 ───────────────────────────


@dataclass(frozen=True)
class QualityScreenResult:
    """巴菲特 7 条去劣指标 + 3 条豁免 + 产业穿透精筛结果。"""

    status: str  # "pass" | "exempt" | "fail" | "unverified_tushare"
    passed_count: int
    sector_archetype: str = "general_franchise"
    failed_rules: tuple[str, ...] = ()
    exemptions: tuple[str, ...] = ()
    roe_10y_avg: float | None = None
    fcf_5y_sum: float | None = None
    interest_coverage: float | None = None
    gross_margin_avg: float | None = None
    ocf_to_ni_5y: float | None = None
    net_margin_avg: float | None = None
    share_expansion_5y_pct: float | None = None
    fcf_yield_pct: float | None = None
    peg: float | None = None
    ni_cagr_pct: float | None = None
    note: str = ""


def _avg(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def evaluate_quality_screen(
    snapshot: fund_mod.Fundamentals,
    *,
    industry: str | None = None,
    list_date: dt.date | str | None = None,
    share_expansion_5y_pct: float | None = None,
    total_mv_wan: float | None = None,
) -> QualityScreenResult:
    """按产业穿透 + 7 条去劣指标 + 3 条豁免规则评估一只标的。

    规则（排除条件，触犯即不通过，除非满足对应豁免）：
      1. 10 年平均 ROE < 8%（豁免 A：上市不足 10 年 + 毛利率 > 30% + 近 2 年经营现金流 > 0）
      2. 5 年累计自由现金流 <= 0（金融行业不适用传统 capex/FCF 口径，予以豁免）
      3. 利息覆盖倍数（EBIT / 利息）< 2（金融行业豁免）
      4. 长期毛利率（近 5 年均值）< 15%（金融行业豁免；豁免 C：ROE > 20% + OCF/NI > 1.0）
      5. 经营现金流 / 净利润（5 年均值）< 0.7（金融行业存款吸收波动大，予以豁免）
      6. 长期净利率（近 10 年均值）< 5%（豁免 B：毛利率 > 30% 且近 2 年净利率 >= 5% 或上升；
         豁免 C：ROE > 20% + OCF/NI > 1.0）
      7. 5 年总股本膨胀 > 20%
    """
    archetype = classify_sector_archetype(industry)
    is_financial = archetype == "financial"

    annual = snapshot.annual or []
    roes = [float(v) for r in annual[:10] if (v := fund_mod._num(r.get("roe"))) is not None]
    gms = [
        float(v)
        for r in annual[:5]
        if (v := fund_mod._num(r.get("grossprofit_margin"))) is not None
    ]
    nms = [
        float(v) for r in annual[:10] if (v := fund_mod._num(r.get("netprofit_margin"))) is not None
    ]

    roe_10y_avg = _avg(roes)
    gross_margin_avg = _avg(gms)
    net_margin_avg = _avg(nms)
    fcf_5y_sum = snapshot.fcf_5y_sum if snapshot.fcf_5y_sum is not None else snapshot.fcf
    ocf_to_ni_5y = snapshot.ocf_to_ni_5y
    interest_coverage = snapshot.interest_coverage
    ni_cagr_pct = snapshot.ni_cagr_pct
    peg = snapshot.peg
    mv_wan = total_mv_wan if total_mv_wan is not None else snapshot.total_mv_wan
    fcf_yield_pct = snapshot.fcf_yield_pct
    if fcf_yield_pct is None and snapshot.fcf is not None and mv_wan is not None and mv_wan > 0:
        fcf_yield_pct = round(snapshot.fcf / (mv_wan * 1e4) * 100.0, 2)

    if all(
        x is None for x in (roe_10y_avg, fcf_5y_sum, gross_margin_avg, ocf_to_ni_5y, net_margin_avg)
    ):
        return QualityScreenResult(
            status="unverified_tushare",
            passed_count=0,
            sector_archetype=archetype,
            share_expansion_5y_pct=share_expansion_5y_pct,
            fcf_yield_pct=fcf_yield_pct,
            peg=peg,
            ni_cagr_pct=ni_cagr_pct,
            note="Tushare 财务指标缺失，未执行精筛排除",
        )

    listed_years: float | None = None
    if isinstance(list_date, dt.date):
        listed_years = (snapshot.as_of - list_date).days / 365.25
    elif isinstance(list_date, str) and len(list_date.replace("-", "")) == 8:
        try:
            ld = dt.datetime.strptime(list_date.replace("-", ""), "%Y%m%d").date()
            listed_years = (snapshot.as_of - ld).days / 365.25
        except ValueError:
            listed_years = None

    recent_2y_ocf_pos = len(snapshot.annual_cashflow) >= 2 and all(
        (v := fund_mod._num(r.get("n_cashflow_act"))) is not None and v > 0
        for r in snapshot.annual_cashflow[:2]
    )
    exemption_a = (
        listed_years is not None
        and listed_years < 10.0
        and gross_margin_avg is not None
        and gross_margin_avg > 30.0
        and recent_2y_ocf_pos
    )
    exemption_b = (
        gross_margin_avg is not None
        and gross_margin_avg > 30.0
        and len(nms) >= 2
        and ((nms[0] >= 5.0 and nms[1] >= 5.0) or nms[0] > nms[1])
    )
    exemption_c = (
        roe_10y_avg is not None
        and roe_10y_avg > 20.0
        and ocf_to_ni_5y is not None
        and ocf_to_ni_5y > 1.0
    )

    failed: list[str] = []
    exemptions: list[str] = []
    passed = 0

    # 1. 10 年平均 ROE >= 8%
    if roe_10y_avg is not None:
        if roe_10y_avg >= 8.0:
            passed += 1
        elif exemption_a:
            exemptions.append("exemption_a:roe_10y_avg")
            passed += 1
        else:
            failed.append("roe_10y_avg<8%")

    # 2. 5 年累计 FCF > 0（金融行业豁免）
    if is_financial:
        exemptions.append("financial_exempt:fcf_5y_sum")
        passed += 1
    elif fcf_5y_sum is not None:
        if fcf_5y_sum > 0:
            passed += 1
        else:
            failed.append("fcf_5y_sum<=0")

    # 3. 利息覆盖倍数 >= 2（金融行业豁免）
    if is_financial:
        exemptions.append("financial_exempt:interest_coverage")
        passed += 1
    elif interest_coverage is not None:
        if interest_coverage >= 2.0:
            passed += 1
        else:
            failed.append("interest_coverage<2")

    # 4. 长期毛利率 >= 15%（金融行业豁免）
    if is_financial:
        exemptions.append("financial_exempt:gross_margin")
        passed += 1
    elif gross_margin_avg is not None:
        if gross_margin_avg >= 15.0:
            passed += 1
        elif exemption_c:
            exemptions.append("exemption_c:gross_margin")
            passed += 1
        else:
            failed.append("gross_margin<15%")

    # 5. 5 年 OCF/NI >= 0.7（金融行业豁免）
    if is_financial:
        exemptions.append("financial_exempt:ocf_to_ni_5y")
        passed += 1
    elif ocf_to_ni_5y is not None:
        if ocf_to_ni_5y >= 0.7:
            passed += 1
        else:
            failed.append("ocf_to_ni_5y<0.7")

    # 6. 长期净利率 >= 5%
    if net_margin_avg is not None:
        if net_margin_avg >= 5.0:
            passed += 1
        elif exemption_b:
            exemptions.append("exemption_b:net_margin")
            passed += 1
        elif exemption_c:
            exemptions.append("exemption_c:net_margin")
            passed += 1
        else:
            failed.append("net_margin<5%")

    # 7. 5 年总股本膨胀 <= 20%
    if share_expansion_5y_pct is not None:
        if share_expansion_5y_pct <= 20.0:
            passed += 1
        else:
            failed.append("share_expansion_5y>20%")

    if failed:
        status = "fail"
    elif exemptions:
        status = "exempt"
    else:
        status = "pass"

    return QualityScreenResult(
        status=status,
        passed_count=passed,
        sector_archetype=archetype,
        failed_rules=tuple(failed),
        exemptions=tuple(exemptions),
        roe_10y_avg=round(roe_10y_avg, 2) if roe_10y_avg is not None else None,
        fcf_5y_sum=fcf_5y_sum,
        interest_coverage=round(interest_coverage, 2) if interest_coverage is not None else None,
        gross_margin_avg=round(gross_margin_avg, 2) if gross_margin_avg is not None else None,
        ocf_to_ni_5y=round(ocf_to_ni_5y, 2) if ocf_to_ni_5y is not None else None,
        net_margin_avg=round(net_margin_avg, 2) if net_margin_avg is not None else None,
        share_expansion_5y_pct=(
            round(share_expansion_5y_pct, 2) if share_expansion_5y_pct is not None else None
        ),
        fcf_yield_pct=fcf_yield_pct,
        peg=peg,
        ni_cagr_pct=ni_cagr_pct,
        note="；".join(exemptions) if exemptions else ("；".join(failed) if failed else "全部通过"),
    )


def _buffett_valuation_score(row: dict) -> float:
    """多估值锚综合排序分：估值安全边际 + 股息率 + 市值权重（覆盖大盘核心蓝筹与破净红利）。"""
    pe_q = row.get("pe_quantile_5y")
    pb_q = row.get("pb_quantile_5y")
    pb = row.get("pb")
    dv = float(row.get("dv_ttm") or 0.0)
    mv_wan = float(row.get("total_mv") or 0.0)
    archetype = str(row.get("sector_archetype") or "general_franchise")

    # 1. 估值安全边际分（0~35）：按产业原型选主估值锚
    margin_scores: list[float] = []
    if pe_q is not None and archetype != "financial":
        margin_scores.append(max(0.0, (100.0 - float(pe_q)) * 0.35))
    if pb_q is not None:
        margin_scores.append(max(0.0, (100.0 - float(pb_q)) * 0.35))
    if pb is not None and float(pb) > 0 and float(pb) < 1.2:
        margin_scores.append(min(35.0, (1.5 - float(pb)) * 30.0))
    val_score = max(margin_scores) if margin_scores else 10.0

    # 2. 股息率分（0~30）：股息率 5%+ 给满分，强化现金回报锚
    div_score = min(30.0, max(0.0, dv) * 6.0)

    # 3. 市值/商业壁垒规模分（0~35）：log10(市值亿元)，50 亿约 13 分，500 亿约 21 分，5000 亿约 29 分，2万亿约 34 分
    mv_yi = max(1.0, mv_wan / 10_000.0)
    size_score = min(35.0, math.log10(mv_yi) * 7.9)

    # 4. Stage 2 FCF Yield / PEG 加分（可选，最多 +10）
    bonus = 0.0
    fcf_y = row.get("fcf_yield_pct")
    if fcf_y is not None and float(fcf_y) >= 4.0:
        bonus += min(6.0, float(fcf_y) * 0.7)
    peg = row.get("peg")
    if peg is not None and 0 < float(peg) <= 1.2:
        bonus += 4.0

    return round(val_score + div_score + size_score + bonus, 2)


def quality_screen_pool(
    con: duckdb.DuckDBPyConnection,
    day: dt.date,
    *,
    top_n: int = 10,
    preselect_multiplier: int = 3,
    min_total_mv_wan: float = 500_000.0,
    max_pe_quantile_5y: float = 50.0,
    max_share_expansion_pct: float = 20.0,
    fundamentals_fetcher: Callable[[str, dt.date], fund_mod.Fundamentals] | None = None,
    point_in_time: bool = False,
) -> pl.DataFrame:
    """巴菲特两阶段多估值锚 + 产业穿透候选池。

    Stage 1（DuckDB 全市场时点初筛，严格 ``trade_date <= day``）：
      - 排除北交所（``%.BJ``）、停牌（``vol <= 0``）、退市/ST/*ST；
      - ``pe_ttm > 0``、总市值 >= ``min_total_mv_wan``（默认 50 亿元）、近 5 年样本 >= 5 个自然年、
        5 年股本膨胀 <= 20%、``dv_ttm > 0``；
      - **多估值通道（命中其一即可入围）**：
        1. ``pe_quantile``：``pe_quantile_5y < max_pe_quantile_5y``（默认 50%）；
        2. ``pb_dividend``：``(pb < 1.2 OR pb_quantile_5y < 40%) AND dv_ttm >= 3.5%``（破净/高股息，覆盖银行等）；
        3. ``bluechip_dividend``：``pe_ttm <= 22 AND dv_ttm >= 3.0% AND total_mv >= 500 亿元``（核心红利蓝筹，覆盖水电/公用）。
      - 在 Python 层结合产业穿透原型（强制周期股避免仅靠周期顶部低 PE 蒙混过关）与综合分排序取预选集。

    Stage 2（Tushare ``ann_date <= day`` 精筛）：
      - 逐只校验 7 条去劣指标 + 3 条豁免 + 金融行业豁免，计算 ``fcf_yield_pct`` 与 ``peg``；
      - 剔除明确 ``fail`` 的标的，按通过状态 + 综合估值分排序取 ``top_n``。
    """
    five_y_ago = dt.date(day.year - 5, day.month, min(day.day, 28))
    pre_limit = max(top_n * preselect_multiplier, top_n)
    # Stage 1 SQL 放宽取前 200 只再由产业穿透 + 多估值锚综合分精选 pre_limit，避免单一排序误杀蓝筹
    sql_limit = max(pre_limit * 5, 200)
    meta = _point_in_time_meta(con, day, point_in_time=point_in_time)
    meta_cte_prefix = f"{meta.ctes}, " if meta.ctes else ""

    stage1 = _q(
        con,
        f"""
        WITH {meta_cte_prefix}cur AS (
            SELECT f.ts_code,
                   {meta.name_expr} AS name,
                   {meta.industry_expr} AS industry,
                   {meta.list_date_expr} AS list_date,
                   f.close_qfq AS close, f.pe_ttm, f.pb, f.dv_ttm,
                   f.total_mv, f.total_share, f.turnover_rate, f.amount
            FROM stock_stk_factor_pro f
            {meta.joins}
            WHERE f.trade_date = ?
              AND f.vol > 0
              AND f.ts_code NOT LIKE '%.BJ'
              {meta.status_filter}
              AND (
                  {meta.name_expr} IS NULL
                  OR (
                      UPPER({meta.name_expr}) NOT LIKE 'ST%'
                      AND UPPER({meta.name_expr}) NOT LIKE '*ST%'
                      AND UPPER({meta.name_expr}) NOT LIKE 'SST%'
                      AND {meta.name_expr} NOT LIKE '%退%'
                  )
              )
              AND f.pe_ttm > 0
              AND f.total_mv >= ?
              AND COALESCE(f.dv_ttm, 0) > 0
        ),
        hist_val AS (
            SELECT h.ts_code,
                   COUNT(DISTINCT CASE WHEN h.pe_ttm > 0 THEN EXTRACT(YEAR FROM h.trade_date) END)
                       AS pe_years,
                   SUM(CASE WHEN h.pe_ttm > 0 AND h.pe_ttm <= c.pe_ttm THEN 1 ELSE 0 END) * 100.0
                       / NULLIF(SUM(CASE WHEN h.pe_ttm > 0 THEN 1 ELSE 0 END), 0) AS pe_quantile_5y,
                   SUM(CASE WHEN h.pb > 0 AND c.pb > 0 AND h.pb <= c.pb THEN 1 ELSE 0 END) * 100.0
                       / NULLIF(SUM(CASE WHEN h.pb > 0 THEN 1 ELSE 0 END), 0) AS pb_quantile_5y
            FROM stock_stk_factor_pro h
            JOIN cur c ON c.ts_code = h.ts_code
            WHERE h.trade_date >= ? AND h.trade_date <= ?
            GROUP BY h.ts_code
        ),
        share_5y AS (
            SELECT ts_code, total_share AS share_old
            FROM (
                SELECT ts_code, total_share,
                       ROW_NUMBER() OVER (PARTITION BY ts_code ORDER BY trade_date ASC) AS rn
                FROM stock_stk_factor_pro
                WHERE trade_date >= ? AND trade_date <= ?
                  AND total_share > 0
            ) t
            WHERE rn = 1
        )
        SELECT c.ts_code,
               c.name,
               c.industry,
               c.list_date,
               c.close,
               c.pe_ttm,
               ROUND(p.pe_quantile_5y, 1) AS pe_quantile_5y,
               p.pe_years AS pe_history_years,
               c.pb,
               ROUND(p.pb_quantile_5y, 1) AS pb_quantile_5y,
               c.dv_ttm,
               c.total_mv,
               c.turnover_rate,
               c.amount,
               CASE
                   WHEN s.share_old IS NOT NULL AND s.share_old > 0
                   THEN ROUND((c.total_share - s.share_old) / s.share_old * 100.0, 2)
                   ELSE NULL
               END AS share_expansion_5y_pct,
               CASE
                   WHEN p.pe_quantile_5y < ? THEN 'pe_quantile'
                   WHEN ((c.pb > 0 AND c.pb < 1.2) OR p.pb_quantile_5y < 40.0) AND c.dv_ttm >= 3.5
                       THEN 'pb_dividend'
                   WHEN c.pe_ttm <= 22.0 AND c.dv_ttm >= 3.0 AND c.total_mv >= 5000000.0
                       THEN 'bluechip_dividend'
                   ELSE NULL
               END AS valuation_channel
        FROM cur c
        JOIN hist_val p ON p.ts_code = c.ts_code
        LEFT JOIN share_5y s ON s.ts_code = c.ts_code
        WHERE p.pe_years >= 5
          AND (
              p.pe_quantile_5y < ?
              OR (((c.pb > 0 AND c.pb < 1.2) OR p.pb_quantile_5y < 40.0) AND c.dv_ttm >= 3.5)
              OR (c.pe_ttm <= 22.0 AND c.dv_ttm >= 3.0 AND c.total_mv >= 5000000.0)
          )
          AND (
              s.share_old IS NULL
              OR (c.total_share - s.share_old) / s.share_old * 100.0 <= ?
          )
        ORDER BY (
            LEAST(COALESCE(c.dv_ttm, 0.0) * 6.0, 30.0)
            + LEAST(LOG10(GREATEST(c.total_mv / 10000.0, 1.0)) * 7.9, 35.0)
            + GREATEST(
                COALESCE((100.0 - p.pe_quantile_5y) * 0.35, 0.0),
                COALESCE((100.0 - p.pb_quantile_5y) * 0.35, 0.0),
                CASE
                    WHEN c.pb > 0 AND c.pb < 1.2 THEN LEAST((1.5 - c.pb) * 30.0, 35.0)
                    ELSE 0.0
                END
              )
        ) DESC
        LIMIT ?
        """,
        [
            *meta.cte_params,
            *meta.select_params,
            day,
            min_total_mv_wan,
            five_y_ago,
            day,
            five_y_ago,
            day,
            max_pe_quantile_5y,
            max_pe_quantile_5y,
            max_share_expansion_pct,
            sql_limit,
        ],
    )

    if stage1.height == 0:
        return stage1

    # 产业穿透校验 + 综合评分预选
    candidates: list[dict] = []
    for row in stage1.iter_rows(named=True):
        item = dict(row)
        archetype = classify_sector_archetype(item.get("industry"))
        item["sector_archetype"] = archetype
        # 周期股防顶部低 PE 陷阱：若仅凭 PE 分位入围但 PB 分位 >= 60%，排除
        pb_q = item.get("pb_quantile_5y")
        if (
            archetype == "cyclical"
            and item.get("valuation_channel") == "pe_quantile"
            and pb_q is not None
            and float(pb_q) >= 60.0
        ):
            continue
        item["valuation_score"] = _buffett_valuation_score(item)
        candidates.append(item)

    if not candidates:
        return pl.DataFrame(schema={c: stage1.schema[c] for c in stage1.columns})

    candidates.sort(key=lambda r: (-float(r["valuation_score"]), -float(r.get("total_mv") or 0.0)))
    preselected = candidates[:pre_limit]

    fetcher = fundamentals_fetcher
    if fetcher is None and not point_in_time:
        try:
            fund_mod._pro()
            fetcher = fund_mod.fetch
        except fund_mod.Unavailable:
            fetcher = None

    enriched: list[dict] = []
    for item in preselected:
        if fetcher is None:
            item.update(
                quality_screen_status=(
                    "duckdb_only_point_in_time" if point_in_time else "unverified_tushare"
                ),
                quality_screen_passed=None,
                quality_screen_note=(
                    "历史时点回溯模式，仅使用 DuckDB 多估值锚与产业穿透初筛（跳过实时 Tushare 基本面）"
                    if point_in_time
                    else "TUSHARE_TOKEN 未配置，仅完成 DuckDB 多估值锚与产业穿透初筛"
                ),
                roe_10y_avg=None,
                fcf_5y_sum=None,
                interest_coverage=None,
                gross_margin_avg=None,
                ocf_to_ni_5y=None,
                net_margin_avg=None,
                fcf_yield_pct=None,
                peg=None,
                ni_cagr_pct=None,
            )
            enriched.append(item)
            continue

        try:
            snap = fetcher(item["ts_code"], day)
            res = evaluate_quality_screen(
                snap,
                industry=item.get("industry"),
                list_date=item.get("list_date"),
                share_expansion_5y_pct=item.get("share_expansion_5y_pct"),
                total_mv_wan=item.get("total_mv"),
            )
        except (fund_mod.FundamentalsError, RuntimeError, ValueError, OSError) as exc:
            res = QualityScreenResult(
                status="unverified_tushare",
                passed_count=0,
                sector_archetype=item["sector_archetype"],
                share_expansion_5y_pct=item.get("share_expansion_5y_pct"),
                note=f"Tushare 精筛取数失败: {str(exc)[:80]}",
            )

        if res.status == "fail":
            continue

        item.update(
            quality_screen_status=res.status,
            quality_screen_passed=res.passed_count,
            quality_screen_note=res.note,
            roe_10y_avg=res.roe_10y_avg,
            fcf_5y_sum=res.fcf_5y_sum,
            interest_coverage=res.interest_coverage,
            gross_margin_avg=res.gross_margin_avg,
            ocf_to_ni_5y=res.ocf_to_ni_5y,
            net_margin_avg=res.net_margin_avg,
            fcf_yield_pct=res.fcf_yield_pct,
            peg=res.peg,
            ni_cagr_pct=res.ni_cagr_pct,
        )
        item["valuation_score"] = _buffett_valuation_score(item)
        enriched.append(item)

    if not enriched:
        return pl.DataFrame(schema={c: stage1.schema[c] for c in stage1.columns})

    status_rank = {"pass": 0, "exempt": 1, "unverified_tushare": 2}
    enriched.sort(
        key=lambda r: (
            status_rank.get(str(r.get("quality_screen_status")), 9),
            -(r.get("quality_screen_passed") or 0),
            -float(r.get("valuation_score") or 0.0),
        )
    )
    return pl.DataFrame(enriched[:top_n])


# ─────────────────────────── 2. 炒股养家：情绪周期 + 主线人气龙头 ───────────────────────────


_YANGJIA_EMPTY_SCHEMA = {
    "ts_code": pl.Utf8,
    "name": pl.Utf8,
    "industry": pl.Utf8,
    "close": pl.Float64,
    "pct_chg": pl.Float64,
    "amount": pl.Float64,
    "turnover_rate": pl.Float64,
    "volume_ratio": pl.Float64,
    "dist_ma5_pct": pl.Float64,
    "mkt_phase": pl.Utf8,
    "theme_is_mainline": pl.Boolean,
    "theme_matched": pl.Utf8,
    "board_height": pl.Int64,
    "recent_lu_count": pl.Int64,
    "limit_tag": pl.Utf8,
    "leader_role": pl.Utf8,
    "emotion_score": pl.Float64,
    "total_mv": pl.Float64,
    "pe_ttm": pl.Float64,
}


def yangjia_emotion_pool(
    con: duckdb.DuckDBPyConnection,
    day: dt.date,
    *,
    top_n: int = 10,
    min_amount_qian: float = 200_000.0,
    lookback_days: int = 5,
    point_in_time: bool = False,
) -> pl.DataFrame:
    """炒股养家候选池：情绪周期 + 涨停题材主线 + 人气龙头（分歧买龙 / 换手龙头 / 主线容量中军）。

    规则：
      1. 情绪周期：``ebb``（退潮）直接空仓返回空池；
      2. 主线题材：基于 ``stock_limit_list_ths`` 近 5 个交易日涨停标签统计资金合力主线；
      3. 入池三类高辨识度人气标的（成交额 >= 2 亿元，剔除 ST/退市/北交所与无换手纯一字缩量板）：
         - ``mainline_leader``：当日涨停、换手充分（``turnover_rate >= 3%``）且命中主线或连板梯队前排；
         - ``divergence_leader``：近 3 个交易日有涨停（高辨识度），当日出现分歧承接或分歧转一致
           （高换手、站稳 5 日线附近 ``dist_ma5_pct >= -0.03``）；
         - ``mainline_capacity``：近 10 日内涨停带上主线题材、当日成交额 >= 10 亿元、涨幅 >= 3% 且站上 5 日线的容量中军。
      4. ``climax``（高潮一致）期：不推荐无分歧的缩量连板追高，优先保留分歧换手或仅作风险观察（由策略硬规则约束不加仓）。
    """
    cycle = sentiment_cycle.assess(con, day)
    phase = cycle.phase if cycle is not None else "diffuse"
    if phase == "ebb":
        return pl.DataFrame(schema=_YANGJIA_EMPTY_SCHEMA)

    recent_5d = _recent_trade_dates(con, day, lookback_days)
    recent_3d = recent_5d[-3:] if len(recent_5d) >= 3 else recent_5d
    recent_10d = _recent_trade_dates(con, day, 10)
    if not recent_5d:
        return pl.DataFrame(schema=_YANGJIA_EMPTY_SCHEMA)

    main_themes = _rolling_main_themes(con, day, lookback_days=lookback_days, top_k=8)
    main_theme_set = {t for t, _ in main_themes}

    # 拉取近 10 日涨停记录以识别主线基因与连板梯队
    ph10 = ",".join("?" for _ in recent_10d)
    lu_rows = con.execute(
        f"""
        SELECT trade_date, ts_code, tag, lu_desc, open_num
        FROM stock_limit_list_ths
        WHERE limit_type = '涨停池'
          AND trade_date IN ({ph10})
        ORDER BY trade_date ASC
        """,
        recent_10d,
    ).fetchall()
    if not lu_rows:
        return pl.DataFrame(schema=_YANGJIA_EMPTY_SCHEMA)

    recent_5d_set = set(recent_5d)
    recent_3d_set = set(recent_3d)
    by_code: dict[str, dict] = {}
    for trade_date, code, tag, lu_desc, open_num in lu_rows:
        rec = by_code.setdefault(
            code,
            {
                "today_lu": False,
                "today_tag": None,
                "today_open_num": None,
                "lu_5d": 0,
                "lu_3d": 0,
                "max_board": 0,
                "tags": set(),
            },
        )
        parsed_tags = themes._split_tags(lu_desc)
        rec["tags"].update(parsed_tags)
        bh = _parse_board_height(tag)
        if trade_date in recent_5d_set:
            rec["lu_5d"] += 1
            rec["max_board"] = max(rec["max_board"], bh)
        if trade_date in recent_3d_set:
            rec["lu_3d"] += 1
        if trade_date == day:
            rec["today_lu"] = True
            rec["today_tag"] = str(tag) if tag else "首板"
            rec["today_open_num"] = int(open_num) if open_num is not None else 0

    cand_codes = list(by_code.keys())
    if not cand_codes:
        return pl.DataFrame(schema=_YANGJIA_EMPTY_SCHEMA)

    ph_codes = ",".join("?" for _ in cand_codes)
    meta = _point_in_time_meta(con, day, point_in_time=point_in_time)
    meta_cte_prefix = f"{meta.ctes}, " if meta.ctes else ""
    mkt_df = _q(
        con,
        f"""
        WITH {meta_cte_prefix}ma5 AS (
            SELECT ts_code, AVG(close_qfq) AS ma5
            FROM (
                SELECT ts_code, close_qfq,
                       ROW_NUMBER() OVER (PARTITION BY ts_code ORDER BY trade_date DESC) AS rn
                FROM stock_stk_factor_pro
                WHERE trade_date <= ? AND ts_code IN ({ph_codes})
            ) t
            WHERE rn <= 5
            GROUP BY ts_code
        )
        SELECT f.ts_code,
               {meta.name_expr} AS name,
               {meta.industry_expr} AS industry,
               f.open_qfq AS open,
               f.close_qfq AS close,
               f.pct_chg,
               f.amount,
               f.turnover_rate,
               f.volume_ratio,
               f.total_mv,
               f.pe_ttm,
               CASE
                   WHEN m.ma5 IS NOT NULL AND m.ma5 > 0
                   THEN ROUND(f.close_qfq / m.ma5 - 1.0, 4)
                   ELSE NULL
               END AS dist_ma5_pct
        FROM stock_stk_factor_pro f
        {meta.joins}
        LEFT JOIN ma5 m ON m.ts_code = f.ts_code
        WHERE f.trade_date = ?
          AND f.ts_code IN ({ph_codes})
          AND f.vol > 0
          AND f.amount >= ?
          AND f.ts_code NOT LIKE '%.BJ'
          {meta.status_filter}
          AND (
              {meta.name_expr} IS NULL
              OR (
                  UPPER({meta.name_expr}) NOT LIKE 'ST%'
                  AND UPPER({meta.name_expr}) NOT LIKE '*ST%'
                  AND UPPER({meta.name_expr}) NOT LIKE 'SST%'
                  AND {meta.name_expr} NOT LIKE '%退%'
              )
          )
        """,
        [*meta.cte_params, day, *cand_codes, day, *cand_codes, min_amount_qian],
    )
    if mkt_df.height == 0:
        return pl.DataFrame(schema=_YANGJIA_EMPTY_SCHEMA)

    rows_out: list[dict] = []
    for row in mkt_df.iter_rows(named=True):
        code = row["ts_code"]
        info = by_code[code]
        matched = sorted(t for t in info["tags"] if t in main_theme_set)
        is_mainline = bool(matched)
        pct = float(row.get("pct_chg") or 0.0)
        amt = float(row.get("amount") or 0.0)
        turn = float(row.get("turnover_rate") or 0.0)
        dist_ma5 = row.get("dist_ma5_pct")
        board_h = int(info["max_board"])
        lu_5d = int(info["lu_5d"])

        leader_role: str | None = None
        if info["today_lu"]:
            # 剔除纯一字无换手板（换手率 < 3% 且开板 0 次，散户买不进且无分歧换手）
            if turn < 3.0 and (info["today_open_num"] or 0) == 0:
                continue
            if is_mainline or board_h >= 2:
                leader_role = "mainline_leader"
        elif info["lu_3d"] >= 1:
            # 分歧买龙：近 3 日有涨停（高辨识度），当日出现放量分歧或承接
            # （不破 5 日线过深；高辨识度主线龙头如九阳 11-18 放量跌停分歧仍在 5 日线上方也可捕获）
            if (
                (is_mainline or board_h >= 2)
                and (dist_ma5 is None or float(dist_ma5) >= -0.03)
                and pct >= -10.5
            ):
                leader_role = "divergence_leader"
        elif (
            is_mainline
            and amt >= 1_000_000.0
            and pct >= 3.0
            and (dist_ma5 is None or float(dist_ma5) >= 0.0)
        ):
            # 主线容量中军：成交额 >= 10 亿元（1,000,000 千元）、走强且站上 5 日线
            leader_role = "mainline_capacity"

        if leader_role is None:
            continue

        # 情绪人气综合分：主线命中 + 连板高度 + 近期涨停人气 + 成交额容量 + 换手分歧承接
        score = (
            (30.0 if is_mainline else 0.0)
            + min(board_h, 6) * 8.0
            + min(lu_5d, 4) * 5.0
            + min(amt / 500_000.0, 12.0)
            + (6.0 if 5.0 <= turn <= 30.0 else 2.0)
            + (
                4.0
                if leader_role == "mainline_leader"
                else 2.0
                if leader_role == "divergence_leader"
                else 0.0
            )
        )
        rows_out.append(
            {
                "ts_code": code,
                "name": row.get("name"),
                "industry": row.get("industry"),
                "close": row.get("close"),
                "pct_chg": round(pct, 2),
                "amount": amt,
                "turnover_rate": row.get("turnover_rate"),
                "volume_ratio": row.get("volume_ratio"),
                "dist_ma5_pct": dist_ma5,
                "mkt_phase": phase,
                "theme_is_mainline": is_mainline or board_h >= 2,
                "theme_matched": "+".join(matched)
                if matched
                else (info["today_tag"] or "连板人气"),
                "board_height": board_h,
                "recent_lu_count": lu_5d,
                "limit_tag": info["today_tag"] or f"近5日{lu_5d}板",
                "leader_role": leader_role,
                "emotion_score": round(score, 2),
                "total_mv": row.get("total_mv"),
                "pe_ttm": row.get("pe_ttm"),
            }
        )

    if not rows_out:
        return pl.DataFrame(schema=_YANGJIA_EMPTY_SCHEMA)

    rows_out.sort(key=lambda r: (-float(r["emotion_score"]), -float(r["amount"] or 0.0)))
    return pl.DataFrame(rows_out[:top_n])


# ─────────────────────────── 3. 作手新一：主线人气龙头多日弱转强反包 ───────────────────────────


_ZUOSHOU_EMPTY_SCHEMA = {
    "ts_code": pl.Utf8,
    "name": pl.Utf8,
    "industry": pl.Utf8,
    "close": pl.Float64,
    "open": pl.Float64,
    "pct_chg": pl.Float64,
    "amount": pl.Float64,
    "turnover_rate": pl.Float64,
    "volume_ratio": pl.Float64,
    "dist_ma5_pct": pl.Float64,
    "mkt_phase": pl.Utf8,
    "theme_is_mainline": pl.Boolean,
    "theme_matched": pl.Utf8,
    "recent_lu_count": pl.Int64,
    "max_board": pl.Int64,
    "break_date": pl.Utf8,
    "break_day_kind": pl.Utf8,
    "break_open": pl.Float64,
    "rebound_over_break_pct": pl.Float64,
    "rebound_confirmed": pl.Boolean,
    "rebound_score": pl.Float64,
    "total_mv": pl.Float64,
    "pe_ttm": pl.Float64,
}


def classify_break_day(
    open_price: float | None, close_price: float | None, pct_chg: float | None
) -> Literal["negative_body", "down_close_fake_yang", "none"]:
    """三态判定分歧断板日形态。

    - ``negative_body``：实体收阴（``close < open``），典型断板阴线；
    - ``down_close_fake_yang``：实体未收阴但收盘下跌（``close >= open and pct_chg < 0``），假阳大跌断板日；
    - ``none``：不构成分歧断板收阴/收跌日。
    """
    if open_price is None or close_price is None:
        return "none"
    if float(close_price) < float(open_price):
        return "negative_body"
    if pct_chg is not None and float(pct_chg) < 0.0:
        return "down_close_fake_yang"
    return "none"


def zuoshou_rebound_pool(
    con: duckdb.DuckDBPyConnection,
    day: dt.date,
    *,
    top_n: int = 10,
    min_amount_qian: float = 300_000.0,
    lookback_days: int = 7,
    point_in_time: bool = False,
) -> pl.DataFrame:
    """作手新一候选池：涨停题材主线 / 高人气连板票的多日弱转强反包。

    覆盖模型（如 2026-11-25 华胜天成反包 11-19 收阴/收跌断板日开盘价、2026-11-24 九阳股份反包 11-18 收阴/收跌断板日开盘价）：
      1. 情绪闸门：``ebb``（退潮）返回空池；
      2. 高人气基因（不限申万行业）：
         - 近 ``lookback_days`` 个交易日（不含当日，即 ``T-6 ~ T-1``）内涨停次数 >= 2；
         - 或近 ``lookback_days`` 个交易日内涨停且其 ``lu_desc`` 命中近 5 日涨停题材主线；
      3. 分歧断板日锚点（收阴或收跌）：
         - 在该股首次涨停之后且 ``< day`` 的交易日中，存在未涨停的**收阴或收跌断板日**
           （``classify_break_day(open, close, pct_chg) != "none"``，即 ``close_qfq < open_qfq`` 或 ``pct_chg < 0``），
           取该期间开盘价最高者作为压力锚点 ``break_open``（记录 ``break_date`` 与形态 ``break_day_kind``）；
      4. 当日弱转强反包确认：
         - 当日收盘价反包分歧断板日开盘价：``close_qfq >= break_open``；
         - 当日走势转强：``pct_chg >= 3.0%`` 且收阳（``close_qfq >= open_qfq``）；
         - 流动性与均线：成交额 >= 3 亿元（``300,000`` 千元），收盘站上 5 日线（``dist_ma5_pct >= 0``）。
    """
    cycle = sentiment_cycle.assess(con, day)
    phase = cycle.phase if cycle is not None else "diffuse"
    if phase == "ebb":
        return pl.DataFrame(schema=_ZUOSHOU_EMPTY_SCHEMA)

    window_dates = _recent_trade_dates(con, day, lookback_days)
    if len(window_dates) < 3 or window_dates[-1] != day:
        return pl.DataFrame(schema=_ZUOSHOU_EMPTY_SCHEMA)
    prior_dates = window_dates[:-1]

    main_themes = _rolling_main_themes(con, day, lookback_days=5, top_k=8)
    main_theme_set = {t for t, _ in main_themes}

    ph_prior = ",".join("?" for _ in prior_dates)
    lu_rows = con.execute(
        f"""
        SELECT trade_date, ts_code, tag, lu_desc
        FROM stock_limit_list_ths
        WHERE limit_type = '涨停池'
          AND trade_date IN ({ph_prior})
        ORDER BY trade_date ASC
        """,
        prior_dates,
    ).fetchall()
    if not lu_rows:
        return pl.DataFrame(schema=_ZUOSHOU_EMPTY_SCHEMA)

    lu_info: dict[str, dict] = {}
    for trade_date, code, tag, lu_desc in lu_rows:
        rec = lu_info.setdefault(
            code,
            {
                "lu_dates": set(),
                "first_lu": trade_date,
                "max_board": 0,
                "tags": set(),
            },
        )
        rec["lu_dates"].add(trade_date)
        rec["first_lu"] = min(rec["first_lu"], trade_date)
        rec["max_board"] = max(rec["max_board"], _parse_board_height(tag))
        rec["tags"].update(themes._split_tags(lu_desc))

    # 筛选具备高人气基因的标的：近窗口涨停 >= 2 次，或命中近 5 日涨停主线题材
    popular_codes: list[str] = []
    for code, rec in lu_info.items():
        matched = sorted(t for t in rec["tags"] if t in main_theme_set)
        rec["matched"] = matched
        rec["is_mainline"] = bool(matched)
        if len(rec["lu_dates"]) >= 2 or rec["is_mainline"]:
            popular_codes.append(code)

    if not popular_codes:
        return pl.DataFrame(schema=_ZUOSHOU_EMPTY_SCHEMA)

    ph_codes = ",".join("?" for _ in popular_codes)
    ph_win = ",".join("?" for _ in window_dates)
    meta = _point_in_time_meta(con, day, point_in_time=point_in_time)
    meta_cte_prefix = f"{meta.ctes}, " if meta.ctes else ""
    bars_df = _q(
        con,
        f"""
        WITH {meta_cte_prefix}ma5 AS (
            SELECT ts_code, AVG(close_qfq) AS ma5
            FROM (
                SELECT ts_code, close_qfq,
                       ROW_NUMBER() OVER (PARTITION BY ts_code ORDER BY trade_date DESC) AS rn
                FROM stock_stk_factor_pro
                WHERE trade_date <= ? AND ts_code IN ({ph_codes})
            ) t
            WHERE rn <= 5
            GROUP BY ts_code
        )
        SELECT f.ts_code,
               {meta.name_expr} AS name,
               {meta.industry_expr} AS industry,
               f.trade_date,
               f.open_qfq AS open,
               f.close_qfq AS close,
               f.pct_chg,
               f.amount,
               f.turnover_rate,
               f.volume_ratio,
               f.total_mv,
               f.pe_ttm,
               m.ma5
        FROM stock_stk_factor_pro f
        {meta.joins}
        LEFT JOIN ma5 m ON m.ts_code = f.ts_code
        WHERE f.trade_date IN ({ph_win})
          AND f.ts_code IN ({ph_codes})
          AND f.vol > 0
          AND f.ts_code NOT LIKE '%.BJ'
          {meta.status_filter}
          AND (
              {meta.name_expr} IS NULL
              OR (
                  UPPER({meta.name_expr}) NOT LIKE 'ST%'
                  AND UPPER({meta.name_expr}) NOT LIKE '*ST%'
                  AND UPPER({meta.name_expr}) NOT LIKE 'SST%'
                  AND {meta.name_expr} NOT LIKE '%退%'
              )
          )
        ORDER BY f.ts_code, f.trade_date ASC
        """,
        [*meta.cte_params, day, *popular_codes, *window_dates, *popular_codes],
    )
    if bars_df.height == 0:
        return pl.DataFrame(schema=_ZUOSHOU_EMPTY_SCHEMA)

    by_code_bars: dict[str, list[dict]] = {}
    for row in bars_df.iter_rows(named=True):
        by_code_bars.setdefault(row["ts_code"], []).append(row)

    results: list[dict] = []
    for code, bars in by_code_bars.items():
        today_bar = next((b for b in bars if b["trade_date"] == day), None)
        if today_bar is None:
            continue
        amt = float(today_bar.get("amount") or 0.0)
        if amt < min_amount_qian:
            continue
        today_open = float(today_bar.get("open") or 0.0)
        today_close = float(today_bar.get("close") or 0.0)
        today_pct = float(today_bar.get("pct_chg") or 0.0)
        ma5 = today_bar.get("ma5")
        if today_close <= 0 or today_open <= 0:
            continue
        if today_pct < 3.0 or today_close < today_open:
            continue
        dist_ma5 = round(today_close / float(ma5) - 1.0, 4) if ma5 and float(ma5) > 0 else None
        if dist_ma5 is not None and dist_ma5 < 0.0:
            continue

        rec = lu_info[code]
        first_lu = rec["first_lu"]
        lu_dates = rec["lu_dates"]

        # 寻找首次涨停之后、day 之前的分歧断板日（非涨停且收阴或收跌）
        break_bars = [
            b
            for b in bars
            if first_lu < b["trade_date"] < day
            and b["trade_date"] not in lu_dates
            and classify_break_day(b.get("open"), b.get("close"), b.get("pct_chg")) != "none"
        ]
        if not break_bars:
            continue

        # 取收阴或收跌断板日中压力最大（开盘价最高）的那一根作为套牢锚点
        anchor = max(break_bars, key=lambda b: float(b["open"]))
        break_open = float(anchor["open"])
        break_day_kind = classify_break_day(
            anchor.get("open"), anchor.get("close"), anchor.get("pct_chg")
        )
        if break_open <= 0 or today_close < break_open:
            continue

        # 确认在 break_date 之后、day 之前尚未以高于 break_open 收盘完成首次反包（保证当日是有效反包确认日）
        earlier_engulfed = any(
            anchor["trade_date"] < b["trade_date"] < day
            and b.get("close") is not None
            and float(b["close"]) >= break_open
            for b in bars
        )
        if earlier_engulfed:
            continue

        rebound_over_pct = round((today_close / break_open - 1.0) * 100.0, 2)
        lu_cnt = len(lu_dates)
        max_b = int(rec["max_board"])
        is_mainline = bool(rec["is_mainline"])
        turn = float(today_bar.get("turnover_rate") or 0.0)

        score = (
            min(lu_cnt, 5) * 15.0
            + min(max_b, 6) * 6.0
            + (20.0 if is_mainline else 0.0)
            + min(rebound_over_pct, 10.0) * 1.5
            + min(amt / 1_000_000.0, 10.0)
            + (5.0 if 5.0 <= turn <= 35.0 else 0.0)
        )
        results.append(
            {
                "ts_code": code,
                "name": today_bar.get("name"),
                "industry": today_bar.get("industry"),
                "close": round(today_close, 2),
                "open": round(today_open, 2),
                "pct_chg": round(today_pct, 2),
                "amount": amt,
                "turnover_rate": today_bar.get("turnover_rate"),
                "volume_ratio": today_bar.get("volume_ratio"),
                "dist_ma5_pct": dist_ma5,
                "mkt_phase": phase,
                "theme_is_mainline": is_mainline or lu_cnt >= 2,
                "theme_matched": (
                    "+".join(rec["matched"]) if rec["matched"] else f"高人气{lu_cnt}板"
                ),
                "recent_lu_count": lu_cnt,
                "max_board": max_b,
                "break_date": anchor["trade_date"].isoformat(),
                "break_day_kind": break_day_kind,
                "break_open": round(break_open, 2),
                "rebound_over_break_pct": rebound_over_pct,
                "rebound_confirmed": True,
                "rebound_score": round(score, 2),
                "total_mv": today_bar.get("total_mv"),
                "pe_ttm": today_bar.get("pe_ttm"),
            }
        )

    if not results:
        return pl.DataFrame(schema=_ZUOSHOU_EMPTY_SCHEMA)

    results.sort(key=lambda r: (-float(r["rebound_score"]), -float(r["amount"] or 0.0)))
    return pl.DataFrame(results[:top_n])


def evaluate_follow_up_metrics(
    con: duckdb.DuckDBPyConnection,
    day: dt.date,
    ts_code: str,
    *,
    pool: str,
) -> dict[str, object]:
    """Compute point-in-time (trade_date <= day) pool-derived metrics for a single follow-up symbol.

    Used when a stock is carried over across days via `follow_up_targets` (position / working order /
    watchlist / active plan) and did not enter the day's screened pool. Populates market sentiment
    cycle fields, MA5 deviation, recent limit-up / theme mainline metrics, and (for zuoshou)
    rebound confirmation status without leaking any future data.
    """
    metrics: dict[str, object] = {}
    if pool not in ("yangjia_emotion_pool", "zuoshou_rebound_pool"):
        return metrics

    window_len = 7 if pool == "zuoshou_rebound_pool" else 5
    window_dates = _recent_trade_dates(con, day, window_len)
    if not window_dates:
        return metrics

    recent_5d = _recent_trade_dates(con, day, 5)
    recent_5d_set = set(recent_5d)
    main_themes = _rolling_main_themes(con, day, lookback_days=5, top_k=8)
    main_theme_set = {t for t, _ in main_themes}

    # Pull stock_stk_factor_pro bars + MA5 for the window (strictly trade_date <= day)
    ph_win = ",".join("?" for _ in window_dates)
    bars_df = _q(
        con,
        f"""
        WITH ma5 AS (
            SELECT ts_code, AVG(close_qfq) AS ma5
            FROM (
                SELECT ts_code, close_qfq,
                       ROW_NUMBER() OVER (PARTITION BY ts_code ORDER BY trade_date DESC) AS rn
                FROM stock_stk_factor_pro
                WHERE trade_date <= ? AND ts_code = ?
            ) t
            WHERE rn <= 5
            GROUP BY ts_code
        )
        SELECT f.trade_date,
               f.open_qfq AS open,
               f.close_qfq AS close,
               f.pct_chg,
               f.amount,
               f.turnover_rate,
               f.volume_ratio,
               m.ma5
        FROM stock_stk_factor_pro f
        LEFT JOIN ma5 m ON m.ts_code = f.ts_code
        WHERE f.trade_date IN ({ph_win})
          AND f.ts_code = ?
          AND f.vol > 0
        ORDER BY f.trade_date ASC
        """,
        [day, ts_code, *window_dates, ts_code],
    )
    bars = bars_df.to_dicts() if bars_df.height > 0 else []
    today_bar = next((b for b in bars if b["trade_date"] == day), None)
    if today_bar is not None:
        today_close = today_bar.get("close")
        ma5 = today_bar.get("ma5")
        if today_close is not None and ma5 is not None and float(ma5) > 0:
            metrics["dist_ma5_pct"] = round(float(today_close) / float(ma5) - 1.0, 4)
        for key in ("pct_chg", "turnover_rate", "volume_ratio"):
            if today_bar.get(key) is not None:
                metrics[key] = today_bar[key]

    # Pull limit-up history for this stock within the lookback window (strictly <= day)
    lu_dates_scope = window_dates[:-1] if pool == "zuoshou_rebound_pool" else recent_5d
    if lu_dates_scope:
        ph_lu = ",".join("?" for _ in lu_dates_scope)
        lu_rows = con.execute(
            f"""
            SELECT trade_date, tag, lu_desc
            FROM stock_limit_list_ths
            WHERE limit_type = '涨停池'
              AND ts_code = ?
              AND trade_date IN ({ph_lu})
            ORDER BY trade_date ASC
            """,
            [ts_code, *lu_dates_scope],
        ).fetchall()
    else:
        lu_rows = []

    lu_dates: set[dt.date] = set()
    max_board = 0
    tags: set[str] = set()
    for trade_date, tag, lu_desc in lu_rows:
        lu_dates.add(trade_date)
        bh = _parse_board_height(tag)
        if pool == "yangjia_emotion_pool":
            if trade_date in recent_5d_set:
                max_board = max(max_board, bh)
        else:
            max_board = max(max_board, bh)
        tags.update(themes._split_tags(lu_desc))

    matched = sorted(t for t in tags if t in main_theme_set)
    is_mainline = bool(matched)
    lu_cnt = len(lu_dates)
    metrics["recent_lu_count"] = lu_cnt
    metrics["board_height"] = max_board
    if matched:
        metrics["theme_matched"] = "+".join(matched)

    if pool == "yangjia_emotion_pool":
        metrics["theme_is_mainline"] = is_mainline or max_board >= 2
        return metrics

    # zuoshou_rebound_pool
    metrics["theme_is_mainline"] = is_mainline or lu_cnt >= 2
    if today_bar is None or not lu_dates:
        metrics["rebound_confirmed"] = False
        return metrics

    first_lu = min(lu_dates)
    break_bars = [
        b
        for b in bars
        if first_lu < b["trade_date"] < day
        and b["trade_date"] not in lu_dates
        and classify_break_day(b.get("open"), b.get("close"), b.get("pct_chg")) != "none"
    ]
    if not break_bars:
        metrics["rebound_confirmed"] = False
        return metrics

    anchor = max(break_bars, key=lambda b: float(b["open"]))
    break_open = float(anchor["open"])
    break_day_kind = classify_break_day(
        anchor.get("open"), anchor.get("close"), anchor.get("pct_chg")
    )
    metrics["break_date"] = anchor["trade_date"].isoformat()
    metrics["break_day_kind"] = break_day_kind
    metrics["break_open"] = round(break_open, 2)

    today_open = float(today_bar.get("open") or 0.0)
    today_close = float(today_bar.get("close") or 0.0)
    today_pct = float(today_bar.get("pct_chg") or 0.0)
    dist_ma5 = metrics.get("dist_ma5_pct")

    if break_open > 0 and today_close > 0:
        rebound_over_pct = round((today_close / break_open - 1.0) * 100.0, 2)
        metrics["rebound_over_break_pct"] = rebound_over_pct
        earlier_engulfed = any(
            anchor["trade_date"] < b["trade_date"] < day
            and b.get("close") is not None
            and float(b["close"]) >= break_open
            for b in bars
        )
        confirmed = (
            today_close >= break_open
            and today_pct >= 3.0
            and today_close >= today_open
            and not earlier_engulfed
            and (dist_ma5 is None or float(dist_ma5) >= 0.0)
        )
        metrics["rebound_confirmed"] = confirmed
    else:
        metrics["rebound_confirmed"] = False

    return metrics


POOLS = {
    "quality_screen": quality_screen_pool,
    "yangjia_emotion_pool": yangjia_emotion_pool,
    "zuoshou_rebound_pool": zuoshou_rebound_pool,
}


def pool_for(pool: str, con: duckdb.DuckDBPyConnection, day: dt.date, **kw) -> pl.DataFrame:
    """按明确登记的候选池读取时点样本。"""
    return POOLS[pool](con, day, **kw)
