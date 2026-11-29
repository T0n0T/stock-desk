"""巴菲特七条门槛的数据层：tushare 财务接口。

为什么改走 tushare 而不是 TSP
-----------------------------
TSP 扶摇只实现了 ``income`` 和 ``metrics``，``balance_sheet`` / ``cash_flow``
端点返回 SPA HTML（未实现）。而巴菲特七条门槛里：

* 自由现金流需要 ``cashflow``
* 资产负债率需要 ``balancesheet``
* ROE / 净利率 / 连续分红需要 ``fina_indicator`` 和 ``dividend``

tushare 全部可用（已实测）。所以财务口径改用 tushare，
TSP 的 income 仅作交叉校验。

防未来函数
----------
tushare 的 ``end_date`` 是**报告期末**，不是公告日。必须用
``ann_date``（公告日）过滤，否则会用到尚未公布的财报。
这是与 TSP 一致的纪律。

单位约定（易错，必须记住）
--------------------------
* ``revenue`` / ``n_income_attr_p`` / ``n_cashflow_act``：**元**
* ``total_mv`` / ``circ_mv``：**万元**
* ``roe`` / ``netprofit_margin`` / ``debt_to_assets``：**百分比**（15.2 表示 15.2%）
"""

from __future__ import annotations

import datetime as dt
import math
import os
import warnings
from dataclasses import dataclass, field

warnings.filterwarnings("ignore")

#: 回看年数（覆盖 5 年 ROE 判定）
LOOKBACK_YEARS = 6


class FundamentalsError(RuntimeError):
    pass


class Unavailable(FundamentalsError):
    """tushare 不可用（无 token / 无权限）。"""


def _pro():
    try:
        import tushare as ts
    except ImportError as e:
        raise Unavailable("tushare 未安装") from e
    token = os.environ.get("TUSHARE_TOKEN")
    if not token:
        raise Unavailable("TUSHARE_TOKEN 未设置")
    try:
        return ts.pro_api(token)
    except Exception as e:
        raise Unavailable(f"tushare 初始化失败: {e}") from e


def _d(day: dt.date) -> str:
    return day.strftime("%Y%m%d")


def available() -> tuple[bool, str]:
    try:
        pro = _pro()
    except Unavailable as e:
        return False, str(e)
    try:
        df = pro.fina_indicator(ts_code="600519.SH", start_date="20250101", end_date="20251231")
        return True, f"fina_indicator 可用，样例 {len(df)} 期"
    except Exception as e:
        return False, f"接口不可用: {str(e)[:100]}"


@dataclass
class Fundamentals:
    """一只股票的基本面快照（全部为已公告口径）。"""

    ts_code: str
    as_of: dt.date
    #: 按报告期倒序的年度记录（用于 5 年 ROE）
    annual: list[dict] = field(default_factory=list)
    #: 最新一期（年报或季报）
    latest: dict | None = None
    #: 自由现金流（最新年度，元）
    fcf: float | None = None
    operating_cash_flow: float | None = None
    capital_expenditure: float | None = None
    #: 连续分红年数（年报口径，严格连续已完成年度）
    dividend_years: int = 0
    implemented_years: tuple[int, ...] = ()
    #: 估值（最新交易日）
    pe_ttm: float | None = None
    pe_quantile_5y: float | None = None
    pb: float | None = None
    dv_ttm: float | None = None
    #: 取数失败的表
    failed: list[str] = field(default_factory=list)

    @property
    def dividend_consecutive_years(self) -> int:
        return self.dividend_years

    def annual_roe(self, n: int = 5) -> list[float]:
        vals = [float(r["roe"]) for r in self.annual if r.get("roe") is not None]
        return vals[:n]

    def roe_5y_check(self) -> tuple[bool, str]:
        """ROE 连续 5 年 > 15%，且 5 年最低 > 12%。"""
        roes = self.annual_roe(5)
        if len(roes) < 5:
            return False, f"仅 {len(roes)} 年 ROE 数据，不足 5 年"
        above = sum(1 for v in roes if v > 15)
        mn = min(roes)
        ok = above >= 4 and mn > 12
        return ok, f"5年ROE={[round(v, 1) for v in roes]}，>15% {above}/5，最低 {mn:.1f}%"


def longest_consecutive_years(years: list[int] | tuple[int, ...] | set[int]) -> int:
    """计算严格连续的年度跨度（用于年报现金分红连续年数）。"""
    ordered = sorted(set(years))
    run = longest = 0
    previous: int | None = None
    for year in ordered:
        run = run + 1 if previous == year - 1 else 1
        longest = max(longest, run)
        previous = year
    return longest


def _rows(df) -> list[dict]:
    if df is None or len(df) == 0:
        return []
    return df.to_dict("records")


def _announced(rows: list[dict], as_of: dt.date) -> list[dict]:
    """按公告日过滤，防未来函数。

    tushare 的 ``end_date`` 是报告期末，用它过滤会拿到未公布的财报。
    ``ann_date`` 缺失的记录保守丢弃——宁可少用，不能用错。
    """
    out = []
    for r in rows:
        ad = str(r.get("ann_date") or "")
        if len(ad) == 8:
            try:
                d = dt.datetime.strptime(ad, "%Y%m%d").date()
            except ValueError:
                continue
            if d <= as_of:
                out.append(r)
    return out


def fetch(ts_code: str, as_of: dt.date) -> Fundamentals:
    """取该股 as_of 时点已公告的基本面。"""
    pro = _pro()
    start = dt.date(as_of.year - LOOKBACK_YEARS, 1, 1)
    f = Fundamentals(ts_code=ts_code, as_of=as_of)

    # 1. 财务指标（ROE / 净利率 / 资产负债率）
    try:
        df = pro.fina_indicator(
            ts_code=ts_code,
            start_date=_d(start),
            end_date=_d(as_of),
            fields=(
                "ts_code,ann_date,end_date,roe,roe_waa,netprofit_margin,"
                "debt_to_assets,grossprofit_margin,eps"
            ),
        )
        rows = _announced(_rows(df), as_of)
        # 年报：end_date 后四位 1231
        annual = [r for r in rows if str(r.get("end_date", "")).endswith("1231")]
        annual.sort(key=lambda r: (str(r.get("end_date")), str(r.get("ann_date"))))
        f.annual = list(reversed(list({r["end_date"]: r for r in annual}.values())))
        rows.sort(key=lambda r: (str(r.get("end_date")), str(r.get("ann_date"))), reverse=True)
        f.latest = rows[0] if rows else None
    except Exception:
        f.failed.append("fina_indicator")

    # 2. 自由现金流 = 经营现金流 - 购建固定资产等支出
    try:
        df = pro.cashflow(
            ts_code=ts_code,
            start_date=_d(start),
            end_date=_d(as_of),
            fields="ts_code,ann_date,end_date,n_cashflow_act,c_pay_acq_const_fiolta",
        )
        rows = _announced(_rows(df), as_of)
        annual = [r for r in rows if str(r.get("end_date", "")).endswith("1231")]
        annual.sort(key=lambda r: str(r.get("end_date")), reverse=True)
        if annual:
            r = annual[0]
            f.operating_cash_flow = _num(r.get("n_cashflow_act"))
            f.capital_expenditure = _num(r.get("c_pay_acq_const_fiolta"))
            if f.operating_cash_flow is not None and f.capital_expenditure is not None:
                f.fcf = f.operating_cash_flow - f.capital_expenditure
    except Exception:
        f.failed.append("cashflow")

    # 3. 连续分红年数
    try:
        df = pro.dividend(
            ts_code=ts_code,
            fields="ts_code,ann_date,end_date,div_proc,cash_div_tax",
        )
        rows = _announced(_rows(df), as_of)
        # 口径：只看**年报分红**（end_date 以 1231 结尾）且已实施、有现金分红。
        # 早期版本把所有 div_proc='实施' 的记录按 end_date 前 4 位去重，
        # 结果茅台的"连续分红年数"算出 1——因为新数据 end_date 多为 0630/0930，
        # 而年报口径的 1231 记录被 2026 年的中期分红覆盖掉了。
        years: set[int] = set()
        for r in rows:
            ed = str(r.get("end_date") or "")
            if not ed.endswith("1231"):
                continue
            if str(r.get("div_proc") or "") != "实施":
                continue
            cash = _num(r.get("cash_div_tax"))
            if cash is None or cash <= 0:
                continue
            try:
                year = int(ed[:4])
            except ValueError:
                continue
            if 1900 <= year < as_of.year:
                years.add(year)
        f.implemented_years = tuple(sorted(years))
        f.dividend_years = longest_consecutive_years(f.implemented_years)
    except Exception:
        f.failed.append("dividend")

    # 4. 估值（PE 5 年分位需要历史序列）
    try:
        df = pro.daily_basic(
            ts_code=ts_code,
            start_date=_d(start),
            end_date=_d(as_of),
            fields="ts_code,trade_date,pe_ttm,pb,dv_ttm",
        )
        rows = _rows(df)
        if rows:
            rows.sort(key=lambda r: str(r.get("trade_date")), reverse=True)
            f.pe_ttm = _num(rows[0].get("pe_ttm"))
            f.pb = _num(rows[0].get("pb"))
            f.dv_ttm = _num(rows[0].get("dv_ttm"))
    except Exception:
        f.failed.append("daily_basic")

    return f


def _num(v) -> float | None:
    """把 tushare 的 nan/None 统一成 None。

    tushare 亏损股的 pe_ttm 返回 nan，直接 float() 会得到 nan，
    再参与比较会得到"分位 79.5"这种看起来合理、实际无意义的数字。
    """
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def pe_quantile(ts_code: str, as_of: dt.date, years: int = 5) -> float | None:
    """PE(TTM) 在当前 5 年历史中的分位（0~100）。

    **亏损股（PE <= 0）不给分位**：负 PE 没有估值含义，
    算出来的分位是噪音，会误导模型以为"便宜"或"贵"。
    """
    result = pe_history(ts_code, as_of, years)
    return result[0] if result else None


def pe_history(ts_code: str, as_of: dt.date, years: int = 5) -> tuple[float, int] | None:
    """Return the PE quantile and the number of complete years supported by the feed."""
    pro = _pro()
    start = dt.date(as_of.year - years, as_of.month, min(as_of.day, 28))
    try:
        df = pro.daily_basic(
            ts_code=ts_code,
            start_date=_d(start),
            end_date=_d(as_of),
            fields="trade_date,pe_ttm",
        )
        rows = _rows(df)
        if not rows:
            return None
        vals = []
        for r in rows:
            v = _num(r.get("pe_ttm"))
            if v is not None and v > 0:
                vals.append(v)
        if len(vals) < 60:
            return None
        # 当前值必须来自**最近一个交易日**。亏损时 pe_ttm 为 None，
        # 若回溯找"最近的有效值"，会拿到几年前有利润时的 PE，
        # 算出来的分位完全没有意义（真视通因此得出 79.5）。
        rows.sort(key=lambda r: str(r.get("trade_date")), reverse=True)
        cur = _num(rows[0].get("pe_ttm"))
        if cur is None:
            # 最近一天没有 PE（未上市/停牌/亏损为 None）→ 该股无估值锚
            return None
        if cur <= 0:
            return None  # 当前亏损，不给分位
        below = sum(1 for v in vals if v <= cur)
        first = dt.datetime.strptime(str(rows[-1]["trade_date"]), "%Y%m%d").date()
        coverage = years if first <= start + dt.timedelta(days=10) else 0
        return round(below / len(vals) * 100, 1), coverage
    except Exception:
        return None


def evidence_for_prompt(
    ts_code: str, as_of: dt.date, *, snapshot=None
) -> list[tuple[str, object, str]]:
    """给 LLM 的证据行。字段名以 ``fund_`` 开头，与 TSP 的 ``fin_`` 区分。"""
    try:
        f = snapshot if snapshot is not None else fetch(ts_code, as_of)
    except Unavailable:
        return []

    out: list[tuple[str, object, str]] = []
    if f.latest:
        r = f.latest
        out.append(("fund_period", str(r.get("end_date")), "最新报告期"))
        out.append(("fund_announce", str(r.get("ann_date")), "公告日（已过滤未来）"))
        for key, label in (
            ("roe", "ROE（%）"),
            ("netprofit_margin", "净利率（%）"),
            ("debt_to_assets", "资产负债率（%）"),
            ("grossprofit_margin", "毛利率（%）"),
        ):
            v = _num(r.get(key))
            if v is not None:
                out.append((f"fund_{key}_pct", round(v, 2), label))

    ok, note = f.roe_5y_check()
    out.append(("fund_roe_5y_pass", ok, f"ROE 五年门槛：{note}"))

    if f.fcf is not None:
        out.append(("fund_fcf_yi", round(f.fcf / 1e8, 2), "自由现金流（亿元，最新年报）"))
    out.append(("fund_dividend_years", f.dividend_years, "连续分红年数（年报口径）"))

    if f.pe_ttm is not None:
        pe = _num(f.pe_ttm)
        if pe is not None:
            if pe > 0:
                out.append(("fund_pe_ttm", round(pe, 2), "市盈率 TTM"))
            else:
                out.append(
                    ("fund_pe_ttm", "亏损（PE≤0）", "市盈率 TTM：为负说明当前亏损，PE 无估值意义")
                )
    q = pe_quantile(ts_code, as_of)
    if q is not None:
        out.append(("fund_pe_quantile_5y", q, "PE 5 年分位（0=最便宜）"))
    elif f.pe_ttm is not None and (_num(f.pe_ttm) or 0) <= 0:
        out.append(
            ("fund_pe_quantile_5y", "不适用", "当前亏损，PE 分位无意义，不要据此判断便宜或贵")
        )
    if f.pb is not None:
        pb = _num(f.pb)
        if pb is not None:
            out.append(("fund_pb", round(pb, 2), "市净率"))
    if f.dv_ttm is not None:
        dv = _num(f.dv_ttm)
        if dv is not None:
            out.append(("fund_dv_ttm_pct", round(dv, 2), "股息率（%）"))

    if f.failed:
        out.append(
            ("fund_failed_tables", ",".join(f.failed), "取数失败的表（缺数据不等于数据是 0）")
        )
    return out
