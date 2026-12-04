"""Host-side adapters for dated research evidence.

Legacy ``Decision`` objects contain a useful evidence projection, but they do
not prove structured five-year financial sequences or trading-day timelines.
This module only promotes facts that can be decoded without guessing.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from typing import Any

from stock_desk.contracts import DbEvidence, Decision, RunReport
from stock_desk.investor.models import ActionIntent, EvidenceFact, InvestorScope, PolicyContext
from stock_desk.policy.rules import evaluate_research, get_policy


def _hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def _bool(value: Any) -> bool | None:
    if type(value) is bool:
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    if type(value) in (int, float) and value in (0, 1):
        return bool(value)
    return None


def _number(value: Any) -> int | float | None:
    if type(value) in (int, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
        if not math.isfinite(number):
            return None
        return int(number) if number.is_integer() else number
    return None


def _decode(field: str, value: Any) -> Any:
    bool_fields = {
        "ability_circle_understood",
        "theme_is_mainline",
        "rebound_confirmed",
        "pe_basis_consistent",
        "dividends_implemented",
    }
    number_fields = {
        "open",
        "high",
        "low",
        "close",
        "close_qfq",
        "open_qfq",
        "high_qfq",
        "low_qfq",
        "pre_close",
        "vol",
        "total_mv_wan",
        "circ_mv_wan",
        "dist_ma5_pct",
        "mkt_limit_up_count",
        "mkt_limit_up_ma5",
        "mkt_up_count",
        "mkt_down_count",
        "mkt_up_ratio",
        "mkt_limit_down_count",
        "mkt_median_pct_chg",
        "conviction",
        "net_margin",
        "debt_to_assets",
        "current_pe",
        "pe_quantile_5y",
        "pe_history_years",
        "pb",
        "pb_quantile_5y",
        "dv_ttm",
        "fcf_annual_latest",
        "fcf_5y_sum",
        "fcf_ttm",
        "fcf_yield_pct",
        "fcf_ttm_yield_pct",
        "peg",
        "ni_cagr_pct",
        "operating_cash_flow",
        "capital_expenditure",
        "pct_chg",
        "amount",
        "turnover_rate",
        "board_height",
        "recent_lu_count",
        "max_board",
        "break_open",
        "rebound_over_break_pct",
        "emotion_score",
        "rebound_score",
        "valuation_score",
        "fd_amount",
        "open_times",
        "limit_times",
        "lhb_net_amount",
        "lhb_buy",
        "lhb_sell",
        "lhb_net_rate",
        "hm_net_amount",
        "inst_seat_count",
        "inst_net_buy",
    }
    if field in bool_fields:
        return _bool(value)
    if field in number_fields:
        return _number(value)
    if field in {
        "mkt_phase",
        "stance",
        "sector_archetype",
        "valuation_channel",
        "leader_role",
        "break_date",
        "break_day_kind",
        "limit_tag",
        "theme_matched",
        "limit_type",
        "first_time",
        "last_time",
        "up_stat",
        "lhb_reason",
        "hm_names",
    }:
        return value
    # Raw financial arrays, score summaries and model-supplied claims are not
    # promoted as proof of the structured conditions.
    if field in {
        "roe_5y",
        "moat_dimensions",
        "dividend_years",
        "fund_roe_5y_pass",
        "fund_dividend_years",
        "fund_fcf_yi",
    }:
        return None
    return value


_STRUCTURED_SOURCES = {
    ("tushare.fina_indicator", "roe_5y"),
    ("tushare.dividend", "dividend_years"),
    ("stock_limit_list_ths", "trading_sessions"),
}


def facts_from_evidence(
    evidence_items: tuple[DbEvidence, ...], *, trusted_feed: bool = False
) -> tuple[EvidenceFact, ...]:
    by_field: dict[str, EvidenceFact] = {}
    for evidence in evidence_items:
        value = _decode(evidence.field, evidence.value)
        if trusted_feed and (evidence.table, evidence.field) in _STRUCTURED_SOURCES:
            value = json.loads(evidence.value) if isinstance(evidence.value, str) else None
        available = evidence.trade_date
        by_field[evidence.field] = EvidenceFact(
            field=evidence.field,
            value=value,
            source_ref=f"{evidence.table}:{evidence.field}",
            trade_date=evidence.trade_date,
            available_on=available,
            source_hash=_hash(
                {
                    "table": evidence.table,
                    "field": evidence.field,
                    "value": evidence.value,
                    "trade_date": evidence.trade_date,
                }
            ),
        )
    return tuple(by_field.values())


def context_from_decision(decision: Decision, scope: InvestorScope) -> PolicyContext:
    if scope.investor != decision.agent:
        raise ValueError("decision and scope identity mismatch")
    facts = list(facts_from_evidence(decision.db_evidence))
    # Host derives research output fields from the typed Decision envelope;
    # KbClaim text itself never becomes a data fact.
    for field, value in (("stance", decision.stance.value), ("conviction", decision.conviction)):
        facts.append(
            EvidenceFact(
                field=field,
                value=value,
                source_ref=f"decision:{decision.agent}:{decision.ts_code}",
                trade_date=decision.trade_date,
                available_on=decision.trade_date,
                source_hash=_hash(
                    {"field": field, "value": value, "trade_date": decision.trade_date}
                ),
            )
        )
    return PolicyContext(
        scope=scope,
        as_of=decision.trade_date,
        facts=tuple(facts),
    )


def context_from_run(report: RunReport, scope: InvestorScope, ts_code: str) -> PolicyContext:
    matches = [
        d
        for d in report.decisions
        if d.agent == scope.investor and d.ts_code == ts_code and d.trade_date <= report.trade_date
    ]
    if not matches:
        raise ValueError("decision not found in report")
    context = context_from_decision(max(matches, key=lambda d: d.trade_date), scope)
    try:
        started_at = dt.datetime.fromisoformat(report.started_at)
        finished_at = (
            dt.datetime.fromisoformat(report.finished_at) if report.finished_at else started_at
        )
        if finished_at < started_at:
            raise ValueError("run finished before it started")
    except (TypeError, ValueError) as exc:
        raise ValueError("run needs a valid source availability timestamp") from exc
    available = max(started_at.date(), finished_at.date())
    source_hash = _hash(report.model_dump(mode="json"))
    return context.model_copy(
        update={
            "facts": tuple(
                fact.model_copy(
                    update={
                        "available_on": max(fact.available_on, available),
                        "source_hash": source_hash,
                        "source_ref": f"run:{report.run_id}:{fact.source_ref}",
                    }
                )
                for fact in context.facts
            )
        }
    )


def audit_decision(decision: Decision, scope: InvestorScope):
    context = context_from_decision(decision, scope)
    action = ActionIntent(
        action_id=f"decision:{decision.agent}:{decision.ts_code}:{decision.trade_date}",
        scope=scope,
        ts_code=decision.ts_code,
        as_of=decision.trade_date,
        action="observe",
        reason="original research decision audit",
        source_refs=(f"decision:{decision.agent}:{decision.ts_code}",),
    )
    return evaluate_research(action, context, get_policy(scope))
