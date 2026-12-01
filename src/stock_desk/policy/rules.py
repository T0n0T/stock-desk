"""Pure, versioned policy evaluation. No I/O or model calls occur here."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from enum import Enum
from typing import Any

from pydantic import BaseModel

from stock_desk.investor.models import (
    ActionCheck,
    ActionIntent,
    EvidenceFact,
    Frozen,
    InvestorScope,
    PolicyContext,
    RuleResult,
)

ENTRY = ("buy", "increase")
POSITION_ACTIONS = (*ENTRY, "hold", "reduce", "exit")
ALL_ACTIONS = (*POSITION_ACTIONS, "observe", "cancel")


class RuleDefinition(Frozen):
    rule_id: str
    hard: bool = True
    actions: tuple[str, ...]
    requirement: str
    weight: int = 0


class StrategyPolicy(Frozen):
    investor: str
    strategy_version: str = "1"
    checker_revision: str = "investor-checker-1"
    rules: tuple[RuleDefinition, ...]


def _rule(rule_id, actions, requirement, *, hard=True, weight=0):
    return RuleDefinition(
        rule_id=rule_id, actions=actions, requirement=requirement, hard=hard, weight=weight
    )


COMMON_RULES = (
    _rule(
        "common.sources",
        ALL_ACTIONS,
        "Evidence must have source, business date and availability<=as_of",
    ),
    _rule("common.paused", ENTRY, "Explicitly paused investor cannot increase risk"),
    _rule(
        "common.position",
        POSITION_ACTIONS,
        "Dated sourced holdings; buy requires no position, other position actions require a position",
    ),
    _rule(
        "common.cash",
        ENTRY,
        "Sourced cash must be known; explicit quantity*limit price must fit cash",
    ),
    _rule(
        "common.plan",
        ENTRY,
        "Referenced plan with nonempty observation and invalidation conditions",
    ),
    _rule(
        "common.plan_conditions",
        ENTRY,
        "Free text plan conditions require verification",
        hard=False,
    ),
)

# ─────────────────────────── 1. 巴菲特（多估值锚 + 产业穿透） ───────────────────────────

BUFFETT_RULES = (
    _rule("buffett.ability_circle", ENTRY, "True understanding assessment and explanation"),
    _rule(
        "buffett.roe_5y",
        ENTRY,
        "5 consecutive distinct announced years; >=4 ROE>15 and min>12 (financial: >=4 ROE>10 and min>8)",
        weight=5,
    ),
    _rule(
        "buffett.fcf_positive",
        ENTRY,
        "Known operating cash flow minus known nonnegative capex>0 (financial archetype exempt)",
        weight=4,
    ),
    _rule(
        "buffett.moat",
        ENTRY,
        "5 dimensions each 0..8 with rationale/references/counterevidence; sum>=24",
        weight=4,
    ),
    _rule(
        "buffett.net_margin",
        ENTRY,
        "Net margin>15 percent with reporting period and basis",
        hard=False,
        weight=3,
    ),
    _rule(
        "buffett.debt_assets",
        ENTRY,
        "Debt/assets<50 percent (financial archetype exempt)",
        hard=False,
        weight=3,
    ),
    _rule(
        "buffett.valuation_anchor",
        ENTRY,
        "Multi-valuation margin of safety: PE 5Y quantile<50% (non-cyclical or PB_q<60%), OR PB<1.2/PB_q<40% with dv_ttm>=3.5%, OR FCF yield>=5% / PEG<=1.2",
        weight=3,
    ),
    _rule(
        "buffett.dividend_streak",
        ENTRY,
        "At least 5 consecutive implemented cash-dividend years",
        hard=False,
        weight=2,
    ),
    _rule("buffett.score", ENTRY, "Weighted score>=17 of 24"),
    _rule(
        "buffett.qualitative_review",
        ENTRY,
        "Qualitative assessments remain unverified truth",
        hard=False,
    ),
    _rule(
        "buffett.research_output",
        ("research",),
        "Missing critical evidence forbids bullish; conviction<=35; missing understanding implies pass/0",
    ),
)

# ─────────────────────────── 2. 炒股养家（情绪周期 + 主线人气龙头） ───────────────────────────

YANGJIA_RULES = (
    _rule("yangjia.phase", ENTRY, "Known phase launch/diffuse/climax; ebb forbids new risk"),
    _rule(
        "yangjia.mainline_or_leader",
        ENTRY,
        "Belongs to rolling limit-up mainline theme or recognized consecutive-board leader",
    ),
    _rule(
        "yangjia.climax_veto",
        ENTRY,
        "Climax phase forbids chasing/increasing risk (only exit/reduce/observe allowed)",
    ),
    _rule("yangjia.ma5", ENTRY, "MA5 distance decimal fraction is known", hard=False),
    _rule(
        "yangjia.conviction_cap",
        (*ENTRY, "research"),
        "conviction<=55 in climax; <=50 if missing MA5; <=20 below -0.10; bearish/<=35 below -0.03",
    ),
    _rule(
        "yangjia.research_output",
        ("research",),
        "Entry gates constrain bullish/neutral research; bearish/pass are valid risk views",
    ),
)

# ─────────────────────────── 3. 作手新一（主线人气龙头多日弱转强反包） ───────────────────────────

ZUOSHOU_RULES = (
    _rule("zuoshou.phase", ENTRY, "Known phase launch/diffuse/climax; ebb forbids new risk"),
    _rule(
        "zuoshou.popularity_or_mainline",
        ENTRY,
        "High-popularity stock (>=2 limit-ups in recent window) or mainline theme member",
    ),
    _rule(
        "zuoshou.rebound_confirmed",
        ENTRY,
        "Multi-day weak-to-strong rebound confirmed: today close engulfs prior break_open with strong move",
    ),
    _rule("zuoshou.climax_increase", ("increase",), "No increase in climax"),
    _rule("zuoshou.ma5", ENTRY, "MA5 distance decimal fraction is known and >=0", hard=False),
    _rule(
        "zuoshou.conviction_cap",
        (*ENTRY, "research"),
        "conviction<=55 in climax; <=50 if missing MA5; <=20 below -0.10; bearish/<=35 below -0.03",
    ),
    _rule(
        "zuoshou.research_output",
        ("research",),
        "Entry gates constrain bullish/neutral research; bearish/pass are valid risk views",
    ),
)


POLICIES = {
    ("buffett", "1"): StrategyPolicy(
        investor="buffett", strategy_version="1", rules=(*COMMON_RULES, *BUFFETT_RULES)
    ),
    ("yangjia", "1"): StrategyPolicy(
        investor="yangjia", strategy_version="1", rules=(*COMMON_RULES, *YANGJIA_RULES)
    ),
    ("zuoshou", "1"): StrategyPolicy(
        investor="zuoshou", strategy_version="1", rules=(*COMMON_RULES, *ZUOSHOU_RULES)
    ),
}


def get_policy(policy_id: str | InvestorScope, version: str = "1") -> StrategyPolicy:
    if isinstance(policy_id, InvestorScope):
        policy_id, version = policy_id.investor, policy_id.strategy_version
    try:
        return POLICIES[policy_id, version]
    except KeyError:
        raise ValueError(f"unknown strategy: {policy_id}/{version}") from None


def canonical_hash(value: Any) -> str:
    def normalize(item):
        if isinstance(item, BaseModel):
            return normalize(item.model_dump(mode="python"))
        if isinstance(item, Enum):
            return item.value
        if isinstance(item, (dt.date, dt.datetime)):
            return item.isoformat()
        if isinstance(item, dict):
            return {str(k): normalize(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [normalize(v) for v in item]
        return item

    raw = json.dumps(
        normalize(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def strict_number(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _date(value: Any) -> dt.date | None:
    if type(value) is dt.date:
        return value
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value)
        except ValueError:
            return None
    return None


class _Facts:
    def __init__(self, context: PolicyContext):
        self.context = context
        self.facts = {f.field: f for f in context.facts}
        self.assessments = {f.field: f for f in context.assessments}

    def fact(self, name, *, qualitative=False) -> EvidenceFact | None:
        fact = self.assessments.get(name) if qualitative else None
        fact = fact or self.facts.get(name)
        if fact is None or fact.trade_date is None or fact.available_on is None:
            return None
        if fact.trade_date > self.context.as_of or fact.available_on > self.context.as_of:
            return None
        return fact

    def value(self, name, *, qualitative=False):
        fact = self.fact(name, qualitative=qualitative)
        return fact.value if fact is not None else None

    def number(self, name):
        return strict_number(self.value(name))

    def boolean(self, name):
        value = self.value(name)
        return value if type(value) is bool else None

    def refs(self, *names):
        refs = [f.source_ref for name in names if (f := self.fact(name, qualitative=True))]
        return tuple(dict.fromkeys(refs))

    def today(self, name):
        fact = self.fact(name)
        return fact is not None and fact.trade_date == self.context.as_of


def _result(rule_id, status, reason, *, hard=True, refs=(), hint=None):
    return RuleResult(
        rule_id=rule_id,
        hard=hard,
        status=status,
        reason=reason,
        evidence_refs=refs,
        remediation=hint,
    )


def _boolean_result(rule_id, condition, reason, *, hard=True, refs=()):
    return _result(
        rule_id,
        "unknown" if condition is None else "pass" if condition else "fail",
        reason,
        hard=hard,
        refs=refs,
    )


def _roe(f: _Facts, *, archetype: str = "general_franchise"):
    rows = f.value("roe_5y")
    if not isinstance(rows, (tuple, list)) or len(rows) != 5:
        return None
    years, values = [], []
    for row in rows:
        if isinstance(row, BaseModel):
            row = row.model_dump()
        if not isinstance(row, dict):
            return None
        year, value = row.get("year"), strict_number(row.get("value"))
        if type(year) is not int or year < 1900 or year >= f.context.as_of.year or value is None:
            return None
        if row.get("available_on") is not None:
            available = _date(row["available_on"])
            if available is None or available > f.context.as_of or available.year <= year:
                return None
        years.append(year)
        values.append(value)
    if len(set(years)) != 5 or sorted(years) != list(range(min(years), min(years) + 5)):
        return None
    if archetype == "financial":
        return sum(value > 10 for value in values) >= 4 and min(values) > 8
    return sum(value > 15 for value in values) >= 4 and min(values) > 12


def _moat(f: _Facts):
    dimensions = f.value("moat_dimensions", qualitative=True)
    if isinstance(dimensions, dict):
        dimensions = dimensions.get("dimensions")
    if not isinstance(dimensions, (tuple, list)) or len(dimensions) != 5:
        return None
    expected = {"brand", "switching_costs", "network_effects", "scale", "technology"}
    names, scores = set(), []
    for dimension in dimensions:
        if isinstance(dimension, BaseModel):
            dimension = dimension.model_dump()
        if not isinstance(dimension, dict):
            return None
        name, score = dimension.get("name"), strict_number(dimension.get("score"))
        if (
            not isinstance(name, str)
            or name not in expected
            or name in names
            or score is None
            or not 0 <= score <= 8
        ):
            return None
        if not isinstance(dimension.get("rationale"), str) or not dimension["rationale"].strip():
            return None
        for field in ("source_refs", "counterevidence"):
            if not isinstance(dimension.get(field), (tuple, list)) or not dimension[field]:
                return None
            if not all(isinstance(s, str) and s.strip() for s in dimension[field]):
                return None
        names.add(name)
        scores.append(score)
    return sum(scores) >= 24


def _buffett_valuation(f: _Facts, archetype: str) -> bool | None:
    """多估值锚安全边际判定（解决银行/水电/周期股单一 PE 分位失灵问题）。"""
    pe = f.number("current_pe")
    pe_q = f.number("pe_quantile_5y")
    pe_years = f.number("pe_history_years")
    pe_consistent = f.boolean("pe_basis_consistent")
    pb = f.number("pb")
    pb_q = f.number("pb_quantile_5y")
    dv = f.number("dv_ttm")
    fcf_yield = f.number("fcf_yield_pct")
    peg = f.number("peg")

    checks: list[bool] = []

    # 通道 1：传统 PE 5 年分位 < 50%（周期股需 PB 分位不同时处于高位 >= 60%）
    if (
        pe is not None
        and pe > 0
        and pe_q is not None
        and 0 <= pe_q <= 100
        and pe_years is not None
        and pe_years >= 5
        and pe_consistent is True
    ):
        if archetype == "cyclical" and pb_q is not None and pb_q >= 60:
            checks.append(False)
        else:
            checks.append(pe_q < 50)

    # 通道 2：PB-红利通道（破净 PB<1.2 或 PB 5年分位<40%，且股息率 >= 3.5%）
    if dv is not None and (pb is not None or pb_q is not None):
        pb_cheap = (pb is not None and 0 < pb < 1.2) or (pb_q is not None and 0 <= pb_q < 40)
        checks.append(pb_cheap and dv >= 3.5)

    # 通道 3：大盘公用/红利合理估值（PE<=22 且股息率>=3.0%，适用于水电/公用事业等）
    if archetype == "utility_dividend" and pe is not None and pe > 0 and dv is not None:
        checks.append(pe <= 22 and dv >= 3.0)

    # 通道 4：FCF Yield >= 5% 或 PEG <= 1.2（成长/现金奶牛替代锚）
    if fcf_yield is not None:
        checks.append(fcf_yield >= 5.0)
    if peg is not None and peg > 0:
        checks.append(peg <= 1.2)

    if not checks:
        return None
    return any(checks)


def _buffett(f: _Facts) -> list[RuleResult]:
    raw_arch = f.value("sector_archetype")
    archetype = (
        str(raw_arch).strip()
        if isinstance(raw_arch, str)
        and str(raw_arch).strip()
        in {"financial", "utility_dividend", "cyclical", "general_franchise"}
        else "general_franchise"
    )
    is_financial = archetype == "financial"

    ability = f.value("ability_circle_understood", qualitative=True)
    explanation = f.value("ability_circle_explanation", qualitative=True)
    understood = ability if type(ability) is bool else None
    if understood is True and not (isinstance(explanation, str) and explanation.strip()):
        understood = None
    results = [
        _boolean_result(
            "buffett.ability_circle",
            understood,
            "能力圈须有说明和来源；该说明仍是投资人判断",
            refs=f.refs("ability_circle_understood", "ability_circle_explanation"),
        )
    ]
    results.append(
        _boolean_result(
            "buffett.roe_5y",
            _roe(f, archetype=archetype),
            "五个连续已公告年度，至少四年ROE>15%且最低>12%（金融行业：>=4年>10%且最低>8%）",
            refs=f.refs("roe_5y", "sector_archetype"),
        )
    )
    if is_financial:
        fcf: bool | None = True
    else:
        cfo, capex = f.number("operating_cash_flow"), f.number("capital_expenditure")
        fcf = None if cfo is None or capex is None or capex < 0 else cfo - capex > 0
    results.append(
        _boolean_result(
            "buffett.fcf_positive",
            fcf,
            "经营现金流减已知资本开支须为正（金融行业豁免）；缺资本开支不按零处理",
            refs=f.refs("operating_cash_flow", "capital_expenditure", "sector_archetype"),
        )
    )
    results.append(
        _boolean_result(
            "buffett.moat",
            _moat(f),
            "五项护城河各0..8且总分>=24；分项须有理由、来源和反证",
            refs=f.refs("moat_dimensions"),
        )
    )
    margin = f.number("net_margin")
    period = _date(f.value("net_margin_period"))
    basis = f.value("net_margin_basis")
    margin_pass = (
        None
        if margin is None
        or period is None
        or period > f.context.as_of
        or not isinstance(basis, str)
        or not basis.strip()
        else margin > 15
    )
    results.append(
        _boolean_result(
            "buffett.net_margin",
            margin_pass,
            "净利率>15%并有财报期和口径",
            hard=False,
            refs=f.refs("net_margin", "net_margin_period", "net_margin_basis"),
        )
    )
    if is_financial:
        debt_pass: bool | None = True
    else:
        debt = f.number("debt_to_assets")
        debt_pass = None if debt is None or debt < 0 else debt < 50
    results.append(
        _boolean_result(
            "buffett.debt_assets",
            debt_pass,
            "资产负债率<50%（金融行业豁免）",
            hard=False,
            refs=f.refs("debt_to_assets", "sector_archetype"),
        )
    )
    results.append(
        _boolean_result(
            "buffett.valuation_anchor",
            _buffett_valuation(f, archetype),
            "多估值锚安全边际：PE5年分位<50%（周期股须PB分位<60%），或破净/低PB+高股息>=3.5%，或FCF收益率>=5%/PEG<=1.2",
            refs=f.refs(
                "current_pe",
                "pe_quantile_5y",
                "pe_history_years",
                "pe_basis_consistent",
                "pb",
                "pb_quantile_5y",
                "dv_ttm",
                "fcf_yield_pct",
                "peg",
                "sector_archetype",
            ),
        )
    )
    dividend = f.value("dividend_years")
    streak = None
    if (
        isinstance(dividend, (tuple, list))
        and all(type(y) is int and 1900 <= y < f.context.as_of.year for y in dividend)
        and len(set(dividend)) == len(dividend)
        and f.boolean("dividends_implemented") is True
    ):
        ordered = sorted(dividend)
        run = longest = 0
        previous = None
        for year in ordered:
            run = run + 1 if previous == year - 1 else 1
            longest = max(longest, run)
            previous = year
        streak = longest >= 5
    results.append(
        _boolean_result(
            "buffett.dividend_streak",
            streak,
            "须有五个连续已实施现金分红年度；离散年数不可替代连续性",
            hard=False,
            refs=f.refs("dividend_years", "dividends_implemented"),
        )
    )
    weights = {r.rule_id: r.weight for r in BUFFETT_RULES if r.weight}
    score = sum(weights.get(r.rule_id, 0) for r in results if r.status == "pass")
    unknown_weight = sum(weights.get(r.rule_id, 0) for r in results if r.status == "unknown")
    score_status = "pass" if score >= 17 else "fail" if score + unknown_weight < 17 else "unknown"
    results.append(
        _result(
            "buffett.score",
            score_status,
            f"已证实加权得分{score}/24，未知项最多{unknown_weight}分；要求>=17",
            refs=tuple(dict.fromkeys(ref for r in results for ref in r.evidence_refs)),
        )
    )
    results.append(
        _result(
            "buffett.qualitative_review",
            "unknown",
            "护城河、能力圈与商业理解属于定性判断待核实；完整材料不证明判断为真",
            hard=False,
            refs=f.refs("moat_dimensions", "ability_circle_explanation"),
        )
    )
    return results


def _phase(f):
    value = f.value("mkt_phase")
    return (
        value
        if isinstance(value, str)
        and value in {"launch", "diffuse", "climax", "ebb"}
        and f.today("mkt_phase")
        else None
    )


def _cap(f, prefix: str):
    conviction = f.number("conviction")
    stance = f.value("stance")
    rule_id = f"{prefix}.conviction_cap"
    if (
        conviction is None
        or not 0 <= conviction <= 100
        or not conviction.is_integer()
        or not isinstance(stance, str)
        or stance not in {"bullish", "neutral", "bearish", "pass"}
    ):
        return _result(
            rule_id,
            "unknown",
            "缺少有效原始研究方向与信心",
            refs=f.refs("conviction", "stance"),
        )
    cap = 100
    phase = _phase(f)
    distance = f.number("dist_ma5_pct") if f.today("dist_ma5_pct") else None
    if phase == "climax":
        cap = min(cap, 55)
    if distance is None:
        cap = min(cap, 50)
    elif distance < -0.10:
        cap = min(cap, 20)
    elif distance < -0.03:
        cap = min(cap, 35)
    direction_ok = distance is None or distance >= -0.03 or stance == "bearish"
    status = "pass" if conviction <= cap and direction_ok else "fail"
    return _result(
        rule_id,
        status,
        f"研究信心上限{cap}；明显跌破MA5应为bearish，距离使用小数口径",
        refs=f.refs("mkt_phase", "dist_ma5_pct", "conviction", "stance"),
    )


def _yangjia(f):
    phase = _phase(f)
    mainline = f.boolean("theme_is_mainline") if f.today("theme_is_mainline") else None
    board_height = f.number("board_height") if f.today("board_height") else None
    if mainline is True or (board_height is not None and board_height >= 2):
        mainline_or_leader: bool | None = True
    elif mainline is False and (board_height is None or board_height < 2):
        mainline_or_leader = False
    else:
        mainline_or_leader = None
    distance = f.number("dist_ma5_pct") if f.today("dist_ma5_pct") else None
    return [
        _boolean_result(
            "yangjia.phase",
            None if phase is None else phase != "ebb",
            "已知当日情绪，退潮期(ebb)空仓禁止新增风险",
            refs=f.refs("mkt_phase"),
        ),
        _boolean_result(
            "yangjia.mainline_or_leader",
            mainline_or_leader,
            "须属于近5日涨停资金合力主线题材或高辨识度连板龙头(board_height>=2)",
            refs=f.refs("theme_is_mainline", "board_height"),
        ),
        _boolean_result(
            "yangjia.climax_veto",
            None if phase is None else phase != "climax",
            "情绪一致高潮期(climax)禁止追高开仓或加仓，只做兑现/观察",
            refs=f.refs("mkt_phase"),
        ),
        _boolean_result(
            "yangjia.ma5",
            None if distance is None else True,
            "缺MA5不代表站稳；信心须封顶50",
            hard=False,
            refs=f.refs("dist_ma5_pct"),
        ),
        _cap(f, "yangjia"),
    ]


def _zuoshou(f):
    phase = _phase(f)
    mainline = f.boolean("theme_is_mainline") if f.today("theme_is_mainline") else None
    recent_lu = f.number("recent_lu_count") if f.today("recent_lu_count") else None
    if mainline is True or (recent_lu is not None and recent_lu >= 2):
        pop_ok: bool | None = True
    elif mainline is False and (recent_lu is not None and recent_lu < 2):
        pop_ok = False
    else:
        pop_ok = None

    rebound = f.boolean("rebound_confirmed") if f.today("rebound_confirmed") else None
    break_open = f.number("break_open") if f.today("break_open") else None
    close_val = f.number("close_qfq") if f.today("close_qfq") else None
    if rebound is None and break_open is not None and close_val is not None and break_open > 0:
        rebound = close_val >= break_open

    distance = f.number("dist_ma5_pct") if f.today("dist_ma5_pct") else None
    return [
        _boolean_result(
            "zuoshou.phase",
            None if phase is None else phase != "ebb",
            "已知当日情绪，退潮期(ebb)禁止新增风险",
            refs=f.refs("mkt_phase"),
        ),
        _boolean_result(
            "zuoshou.popularity_or_mainline",
            pop_ok,
            "须具备高人气基因（近窗口涨停>=2次）或命中涨停题材主线",
            refs=f.refs("theme_is_mainline", "recent_lu_count"),
        ),
        _boolean_result(
            "zuoshou.rebound_confirmed",
            rebound,
            "须确认多日弱转强反包：当日收盘反包前期断板阴线开盘价(break_open)",
            refs=f.refs("rebound_confirmed", "break_date", "break_open", "close_qfq"),
        ),
        _boolean_result(
            "zuoshou.climax_increase",
            None if phase is None else phase != "climax",
            "高潮期禁止加仓",
            refs=f.refs("mkt_phase"),
        ),
        _boolean_result(
            "zuoshou.ma5",
            None if distance is None else distance >= 0,
            "弱转强反包应站稳5日线（dist_ma5_pct>=0）；缺MA5信心封顶50",
            hard=False,
            refs=f.refs("dist_ma5_pct"),
        ),
        _cap(f, "zuoshou"),
    ]


def _common(intent, context):
    all_facts = (*context.facts, *context.assessments)
    future = any(
        (fact.trade_date and fact.trade_date > context.as_of)
        or (fact.available_on and fact.available_on > context.as_of)
        for fact in all_facts
    )
    missing_time = any(fact.trade_date is None or fact.available_on is None for fact in all_facts)
    missing_source = not intent.source_refs and intent.action in {"observe", "cancel"}
    source_status = "fail" if future else "unknown" if missing_time or missing_source else "pass"
    account = context.account
    dated_account = (
        bool(account.source_refs) and account.as_of is not None and account.as_of <= context.as_of
    )
    position = None
    if dated_account and account.position_known:
        position = account.has_position is (intent.action != "buy")
    cash = None
    if dated_account and account.cash_known and account.cash is not None:
        cash = True
        if intent.quantity is not None and intent.limit_price is not None:
            cash = intent.quantity * intent.limit_price <= account.cash
    plan = bool(
        context.plan_observation
        and context.plan_invalidation
        and any(ref.startswith("plan:") for ref in intent.source_refs)
    )
    sources_reason = (
        "observe/cancel 仅校验来源事实的业务日期、可用日期与引用合法性，不代表满足入场策略门槛"
        if intent.action in {"observe", "cancel"}
        else "来源事实必须有业务日期和可用日期，检查日无未来信息，且动作须引用来源"
    )
    return [
        _result(
            "common.sources",
            source_status,
            sources_reason,
            refs=tuple(dict.fromkeys(f.source_ref for f in all_facts)),
        ),
        _boolean_result("common.paused", not account.paused, "显式暂停时禁止新增风险"),
        _boolean_result(
            "common.position",
            position,
            "须有来源和日期的持仓视图；buy须无仓，increase/reduce/exit/hold须有仓",
            refs=account.source_refs,
        ),
        _boolean_result(
            "common.cash",
            cash,
            "现金须来自有日期的账户视图；明确意图金额不得超过现金",
            refs=account.source_refs,
        ),
        _boolean_result(
            "common.plan",
            plan,
            "入场需要引用含观察条件与失效条件的预案",
            refs=tuple(ref for ref in intent.source_refs if ref.startswith("plan:")),
        ),
        _result(
            "common.plan_conditions",
            "unknown",
            "自由文字观察/失效条件不能机械判真，待核实",
            hard=False,
            refs=tuple(ref for ref in intent.source_refs if ref.startswith("plan:")),
        ),
    ]


def _short_term_research(
    f, prefix: str, rules_list, gate_ids: set[str], gate_refs: tuple[str, ...]
):
    results = [_cap(f, prefix)]
    stance, conviction = f.value("stance"), f.number("conviction")
    valid_stance = isinstance(stance, str) and stance in {"bullish", "neutral", "bearish", "pass"}
    valid_conviction = conviction is not None and conviction.is_integer() and 0 <= conviction <= 100
    if not valid_stance or not valid_conviction:
        gate: bool | None = False
    elif stance in {"bearish", "pass"}:
        gate = True
    else:
        gates = [r.status for r in rules_list if r.rule_id in gate_ids]
        gate = False if "fail" in gates else None if "unknown" in gates else True
    if _phase(f) == "ebb" and stance == "pass" and conviction != 0:
        gate = False
    results.append(
        _boolean_result(
            f"{prefix}.research_output",
            gate,
            "入场环境禁令约束bullish/neutral判断；bearish/pass可表达风险观点",
            refs=gate_refs,
        )
    )
    return results


def _research(f, investor, strategy_version="1"):
    if investor == "yangjia":
        rules_list = _yangjia(f)
        # climax 期允许 neutral（谨慎观察/兑现提示），仅禁止 bullish；ebb 期禁止 bullish/neutral
        phase = _phase(f)
        stance = f.value("stance")
        gate_ids = {"yangjia.phase", "yangjia.mainline_or_leader"}
        if phase == "climax" and stance == "bullish":
            gate_ids.add("yangjia.climax_veto")
        return _short_term_research(
            f,
            "yangjia",
            rules_list,
            gate_ids,
            f.refs("stance", "conviction", "mkt_phase", "theme_is_mainline", "board_height"),
        )
    if investor == "zuoshou":
        rules_list = _zuoshou(f)
        return _short_term_research(
            f,
            "zuoshou",
            rules_list,
            {"zuoshou.phase", "zuoshou.popularity_or_mainline", "zuoshou.rebound_confirmed"},
            f.refs(
                "stance",
                "conviction",
                "mkt_phase",
                "theme_is_mainline",
                "recent_lu_count",
                "rebound_confirmed",
                "break_open",
                "close_qfq",
            ),
        )
    buffett_results = _buffett(f)
    critical = [
        r
        for r in buffett_results
        if r.rule_id in {"buffett.roe_5y", "buffett.fcf_positive", "buffett.moat"}
    ]
    missing = any(r.status == "unknown" for r in critical)
    ability = next(r for r in buffett_results if r.rule_id == "buffett.ability_circle")
    conviction, stance = f.number("conviction"), f.value("stance")
    valid_stance = isinstance(stance, str) and stance in {"bullish", "neutral", "bearish", "pass"}
    valid_conviction = conviction is not None and conviction.is_integer() and 0 <= conviction <= 100
    if not valid_stance or not valid_conviction:
        valid = False
    elif ability.status == "fail":
        valid = stance == "pass" and conviction == 0
    elif ability.status == "unknown":
        valid = None
    else:
        valid = not missing or (conviction <= 35 and stance != "bullish")
    return [
        _boolean_result(
            "buffett.research_output",
            valid,
            "方向与信心须合法；能力圈不理解时须pass/0；关键原始证据缺失时不许bullish且信心<=35",
            refs=f.refs(
                "conviction",
                "stance",
                "roe_5y",
                "moat_dimensions",
                "operating_cash_flow",
                "capital_expenditure",
                "ability_circle_understood",
                "ability_circle_explanation",
            ),
        )
    ]


def _overall(results):
    if any(r.hard and r.status == "fail" for r in results):
        return "blocked"
    if any(r.hard and r.status == "unknown" for r in results):
        return "needs_evidence"
    if any(not r.hard and r.status != "pass" for r in results):
        return "review_required"
    return "pass"


def _evaluate(intent, context, policy, *, research=False):
    # Revalidation also prevents a model_copy(update=...) from bypassing contracts.
    intent = ActionIntent.model_validate(intent.model_dump(mode="python"))
    context = PolicyContext.model_validate(context.model_dump(mode="python"))
    get_policy(intent.scope)
    if intent.scope != context.scope or (policy.investor, policy.strategy_version) != (
        intent.scope.investor,
        intent.scope.strategy_version,
    ):
        raise ValueError("policy/context/action scope identity mismatch")
    if intent.as_of != context.as_of:
        raise ValueError("policy/context/action as_of mismatch")
    f = _Facts(context)
    results = _common(intent, context)
    action_kind = "research" if research else intent.action
    if research:
        results = [r for r in results if r.rule_id == "common.sources"] + _research(
            f, policy.investor, policy.strategy_version
        )
    elif action_kind in ENTRY:
        if policy.investor == "buffett":
            results += _buffett(f)
        elif policy.investor == "yangjia":
            results += _yangjia(f)
        elif policy.investor == "zuoshou":
            results += _zuoshou(f)
    definitions = {r.rule_id: r for r in policy.rules}
    applicable = {
        r.rule_id
        for r in policy.rules
        if action_kind in r.actions or (research and r.rule_id == "common.sources")
    }
    results = [
        r.model_copy(update={"hard": definitions[r.rule_id].hard})
        for r in results
        if r.rule_id in applicable
    ]
    not_applicable = tuple(r.rule_id for r in policy.rules if r.rule_id not in applicable)
    rules_hash = canonical_hash(policy)
    context_dump = context.model_dump(mode="python")
    context_dump["facts"] = sorted(context_dump["facts"], key=lambda fact: fact["field"])
    context_dump["assessments"] = sorted(
        context_dump["assessments"], key=lambda fact: fact["field"]
    )
    input_hash = canonical_hash(
        {"intent": intent, "context": context_dump, "policy": policy, "research": research}
    )
    return ActionCheck(
        action_id=intent.action_id,
        strategy_version=policy.strategy_version,
        checker_revision=policy.checker_revision,
        input_hash=input_hash,
        rules_hash=rules_hash,
        checked_at=intent.as_of,
        status=_overall(results),
        results=tuple(results),
        not_applicable=not_applicable,
    )


def evaluate_action(
    intent: ActionIntent, context: PolicyContext, policy: StrategyPolicy
) -> ActionCheck:
    return _evaluate(intent, context, policy)


def evaluate_research(
    intent: ActionIntent, context: PolicyContext, policy: StrategyPolicy
) -> ActionCheck:
    """Audit original research claims with their own applicability, without trading."""
    return _evaluate(intent, context, policy, research=True)
