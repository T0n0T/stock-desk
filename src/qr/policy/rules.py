"""Pure, versioned policy evaluation. No I/O or model calls occur here."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from enum import Enum
from typing import Any

from pydantic import BaseModel

from qr.investor.models import (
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
BUFFETT_RULES = (
    _rule("buffett.ability_circle", ENTRY, "True understanding assessment and explanation"),
    _rule(
        "buffett.roe_5y",
        ENTRY,
        "5 consecutive distinct announced years; >=4 ROE>15; min>12",
        weight=5,
    ),
    _rule(
        "buffett.fcf_positive",
        ENTRY,
        "Known operating cash flow minus known nonnegative capex>0",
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
    _rule("buffett.debt_assets", ENTRY, "Debt/assets<50 percent", hard=False, weight=3),
    _rule(
        "buffett.pe_quantile",
        ENTRY,
        "Current PE>0, >=5 years consistent PE basis, percentile [0,50)",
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
WEAK_RULES = (
    _rule("weak_to_strong.phase", ENTRY, "Known phase launch/diffuse/climax; ebb forbids new risk"),
    _rule("weak_to_strong.mainline", ENTRY, "True mainline membership on as_of"),
    _rule(
        "weak_to_strong.timeline",
        ENTRY,
        "T0 limit-up; T1 broken; T0/T1/T2 adjacent known trading sessions; T2=as_of",
    ),
    _rule("weak_to_strong.climax_increase", ("increase",), "No increase in climax"),
    _rule("weak_to_strong.ma5", ENTRY, "MA5 distance decimal fraction is known", hard=False),
    _rule(
        "weak_to_strong.conviction_cap",
        (*ENTRY, "research"),
        "conviction<=55 in climax; <=50 if missing MA5; <=20 below -0.10; bearish/<=35 below -0.03",
    ),
    _rule(
        "weak_to_strong.shape",
        (*ENTRY, "research"),
        "Long lower shadow -12 and gap-recover -8 are qualitative penalties to review",
        hard=False,
    ),
    _rule(
        "weak_to_strong.research_output",
        ("research",),
        "Entry gates constrain bullish/neutral research; bearish/pass are valid risk views",
    ),
)


POLICIES = {
    (policy_id, "1"): StrategyPolicy(investor=policy_id, rules=(*COMMON_RULES, *rules))
    for policy_id, rules in (("buffett", BUFFETT_RULES), ("weak_to_strong", WEAK_RULES))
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


def _roe(f: _Facts):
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


def _buffett(f: _Facts) -> list[RuleResult]:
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
            _roe(f),
            "五个连续已公告年度，至少四年ROE>15%，最低>12%",
            refs=f.refs("roe_5y"),
        )
    )
    cfo, capex = f.number("operating_cash_flow"), f.number("capital_expenditure")
    fcf = None if cfo is None or capex is None or capex < 0 else cfo - capex > 0
    results.append(
        _boolean_result(
            "buffett.fcf_positive",
            fcf,
            "经营现金流减已知资本开支须为正；缺资本开支不按零处理",
            refs=f.refs("operating_cash_flow", "capital_expenditure"),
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
    debt = f.number("debt_to_assets")
    results.append(
        _boolean_result(
            "buffett.debt_assets",
            None if debt is None or debt < 0 else debt < 50,
            "资产负债率<50%",
            hard=False,
            refs=f.refs("debt_to_assets"),
        )
    )
    pe, quantile, years = (
        f.number("current_pe"),
        f.number("pe_quantile_5y"),
        f.number("pe_history_years"),
    )
    pe_pass = None
    if (
        pe is not None
        and pe > 0
        and quantile is not None
        and 0 <= quantile <= 100
        and years is not None
        and years >= 5
        and f.boolean("pe_basis_consistent") is True
    ):
        pe_pass = quantile < 50
    results.append(
        _boolean_result(
            "buffett.pe_quantile",
            pe_pass,
            "当前PE为正，同口径五年样本充分，分位<50%",
            refs=f.refs("current_pe", "pe_quantile_5y", "pe_history_years", "pe_basis_consistent"),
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


def _timeline(f):
    limit_up, broken = f.boolean("limit_up_t0"), f.boolean("broken_t1")
    if limit_up is False or broken is False:
        return False
    if limit_up is None or broken is None:
        return None
    t0, t1, t2 = (_date(f.value(name)) for name in ("t0_date", "t1_date", "t2_date"))
    sessions = f.value("trading_sessions")
    if None in (t0, t1, t2) or not isinstance(sessions, (tuple, list)):
        return None
    dates = [_date(day) for day in sessions]
    if any(day is None for day in dates) or len(set(dates)) != len(dates) or dates != sorted(dates):
        return None
    if not all(day in dates for day in (t0, t1, t2)):
        return None
    return (
        t2 == f.context.as_of
        and dates.index(t1) == dates.index(t0) + 1
        and dates.index(t2) == dates.index(t1) + 1
    )


def _cap(f):
    conviction = f.number("conviction")
    stance = f.value("stance")
    if (
        conviction is None
        or not 0 <= conviction <= 100
        or not conviction.is_integer()
        or not isinstance(stance, str)
        or stance not in {"bullish", "neutral", "bearish", "pass"}
    ):
        return _result(
            "weak_to_strong.conviction_cap",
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
        "weak_to_strong.conviction_cap",
        status,
        f"研究信心上限{cap}；明显跌破MA5应为bearish，距离使用小数口径",
        refs=f.refs("mkt_phase", "dist_ma5_pct", "conviction", "stance"),
    )


def _weak(f):
    phase = _phase(f)
    mainline = f.boolean("theme_is_mainline") if f.today("theme_is_mainline") else None
    distance = f.number("dist_ma5_pct") if f.today("dist_ma5_pct") else None
    shape = [
        (name, penalty)
        for name, penalty in (("t1_long_lower_shadow", 12), ("t1_gap_up_recover", 8))
        if f.boolean(name) is True
    ]
    return [
        _boolean_result(
            "weak_to_strong.phase",
            None if phase is None else phase != "ebb",
            "已知当日情绪，退潮禁止新增风险",
            refs=f.refs("mkt_phase"),
        ),
        _boolean_result(
            "weak_to_strong.mainline", mainline, "属于当日主线", refs=f.refs("theme_is_mainline")
        ),
        _boolean_result(
            "weak_to_strong.timeline",
            _timeline(f),
            "T0涨停→T1断板→T2观察；必须是相邻已知交易日",
            refs=f.refs(
                "limit_up_t0", "broken_t1", "t0_date", "t1_date", "t2_date", "trading_sessions"
            ),
        ),
        _boolean_result(
            "weak_to_strong.climax_increase",
            None if phase is None else phase != "climax",
            "高潮禁止加仓",
            refs=f.refs("mkt_phase"),
        ),
        _boolean_result(
            "weak_to_strong.ma5",
            None if distance is None else True,
            "缺MA5不代表站稳；信心须封顶50",
            hard=False,
            refs=f.refs("dist_ma5_pct"),
        ),
        _cap(f),
        _result(
            "weak_to_strong.shape",
            "unknown" if shape else "pass",
            "; ".join(f"{name}经验减{penalty}分待核实" for name, penalty in shape)
            or "没有来源已确认的形态减分",
            hard=False,
            refs=f.refs("t1_long_lower_shadow", "t1_gap_up_recover"),
        ),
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


def _research(f, investor):
    if investor == "weak_to_strong":
        results = [_cap(f)]
        weak = _weak(f)
        results.append(next(r for r in weak if r.rule_id == "weak_to_strong.shape"))
        stance, conviction = f.value("stance"), f.number("conviction")
        valid_stance = isinstance(stance, str) and stance in {
            "bullish",
            "neutral",
            "bearish",
            "pass",
        }
        valid_conviction = (
            conviction is not None and conviction.is_integer() and 0 <= conviction <= 100
        )
        if not valid_stance or not valid_conviction:
            gate = False
        elif stance in {"bearish", "pass"}:
            gate = True
        else:
            gates = [
                r.status
                for r in weak
                if r.rule_id
                in {"weak_to_strong.phase", "weak_to_strong.mainline", "weak_to_strong.timeline"}
            ]
            gate = False if "fail" in gates else None if "unknown" in gates else True
        if _phase(f) == "ebb" and stance == "pass" and conviction != 0:
            gate = False
        results.append(
            _boolean_result(
                "weak_to_strong.research_output",
                gate,
                "入场环境禁令约束bullish/neutral判断；bearish/pass可表达风险观点",
                refs=f.refs("stance", "conviction", "mkt_phase", "theme_is_mainline"),
            )
        )
        return results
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
            f, policy.investor
        )
    elif action_kind in ENTRY:
        results += _buffett(f) if policy.investor == "buffett" else _weak(f)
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
