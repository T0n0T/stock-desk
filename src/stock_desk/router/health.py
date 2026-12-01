"""Deterministic investor account-health evaluation."""

from __future__ import annotations

from datetime import date

from stock_desk.router.models import (
    InvestorDefinition,
    InvestorStatus,
    PerformanceSnapshot,
    PerformanceWindow,
)


def evaluate_health(
    definition: InvestorDefinition,
    snapshots: list[PerformanceSnapshot],
    as_of: date,
) -> InvestorStatus:
    policy = definition.review_policy
    if definition.paused:
        return InvestorStatus(state="paused", as_of=as_of, reason="投资人已显式暂停")

    rows = sorted(
        (
            s
            for s in snapshots
            if s.source == "paper"
            and s.trade_date <= as_of
            and s.investor == definition.investor
            and s.account_id == definition.account_id
            and s.strategy_version == definition.strategy_version
        ),
        key=lambda s: s.trade_date,
    )
    needed = policy.window_size + 1
    if len({s.trade_date for s in rows}) != len(rows):
        raise ValueError("duplicate snapshot dates")
    if len(rows) < needed:
        return InvestorStatus(
            state="insufficient_data",
            as_of=as_of,
            reason=f"模拟盘净值样本不足：需要 {needed} 个快照，当前 {len(rows)} 个",
        )

    window = rows[-needed:]
    start, end = window[0], window[-1]
    span = (end.trade_date - start.trade_date).days
    age = (as_of - end.trade_date).days
    if span > policy.max_window_days:
        return InvestorStatus(
            state="insufficient_data",
            as_of=as_of,
            reason=f"收益窗口跨度 {span} 天，超过上限 {policy.max_window_days} 天",
        )
    if age != 0:
        return InvestorStatus(
            state="insufficient_data",
            as_of=as_of,
            reason=f"最新模拟盘快照已陈旧 {age} 天",
        )

    if start.unit_nav == 0:
        return InvestorStatus(
            state="insufficient_data", as_of=as_of, reason="窗口起点单位净值为零，无法计算收益"
        )

    total_return = end.unit_nav / start.unit_nav - 1.0
    perf = PerformanceWindow(
        start_date=start.trade_date,
        end_date=end.trade_date,
        intervals=needed - 1,
        total_return=total_return,
        source_refs=tuple(s.source_ref for s in window),
    )
    state = "needs_review" if total_return < policy.return_threshold else "healthy"
    reason = (
        f"最近 {needed - 1} 个估值间隔收益 {total_return:+.2%}，低于复盘阈值"
        if state == "needs_review"
        else f"最近 {needed - 1} 个估值间隔收益 {total_return:+.2%}，达到复盘阈值"
    )
    return InvestorStatus(state=state, as_of=as_of, reason=reason, window=perf)
