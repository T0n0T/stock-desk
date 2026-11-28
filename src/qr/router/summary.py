"""Top-level router: typed aggregation and review requests, without network calls."""

from __future__ import annotations

import hashlib
import json

from qr.contracts import RunReport
from qr.router.health import evaluate_health
from qr.router.models import (
    DailyPlan,
    InvestorDefinition,
    InvestorReport,
    OptimizationRequest,
    RouterReport,
)
from qr.router.state import StateStore


def builtin_definitions() -> list[InvestorDefinition]:
    from qr.agents.base import all_investors

    return [
        InvestorDefinition(
            investor=w.name,
            display_name=w.display_name,
            strategy_version=getattr(w, "strategy_version", "1"),
            mode=getattr(w, "strategy_mode", "persona"),
            account_id=f"{w.name}-paper",
        )
        for w in all_investors()
    ]


def build_report(
    run: RunReport,
    definitions: list[InvestorDefinition],
    store: StateStore,
    *,
    plans: tuple[DailyPlan, ...] = (),
    persist: bool = True,
) -> RouterReport:
    if run.schema_version != 1:
        raise ValueError("unsupported RunReport schema version")
    for item in (*run.decisions, *run.briefs):
        if item.schema_version != 1 or item.trade_date != run.trade_date:
            raise ValueError("worker result version/date does not match report")
        if any(e.trade_date > run.trade_date for e in item.db_evidence):
            raise ValueError("worker result contains future evidence")
    names = {d.investor for d in definitions}
    if len(names) != len(definitions):
        raise ValueError("duplicate investor definitions")
    if any(d.agent not in names for d in run.decisions):
        raise ValueError("run contains unknown investor")
    for plan in plans:
        definition = next((d for d in definitions if d.investor == plan.investor), None)
        if (
            definition is None
            or plan.strategy_version != definition.strategy_version
            or plan.trade_date != run.trade_date
            or plan.run_id != run.run_id
        ):
            raise ValueError("plan identity/date/run does not match report")

    investors = []
    with store.transaction(write=persist):
        for definition in definitions:
            snapshots = store.snapshots(definition, run.trade_date)
            status = evaluate_health(definition, snapshots, run.trade_date)
            requests = store.requests(definition, run.trade_date)
            pending = [r for r in requests if r.proposal is None]
            answered = [r for r in requests if r.proposal is not None]
            cooldown = bool(
                answered
                and (run.trade_date - max(r.proposal.submitted_on for r in answered)).days
                < definition.review_policy.cooldown_days
            )

            already_asked_today = any(r.created_on == run.trade_date for r in requests)
            if (
                status.state == "needs_review"
                and not pending
                and not cooldown
                and not already_asked_today
            ):
                window = status.window
                assert window is not None
                seed = json.dumps(
                    [
                        definition.investor,
                        definition.account_id,
                        definition.strategy_version,
                        run.trade_date.isoformat(),
                        window.end_date.isoformat(),
                    ],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                req = OptimizationRequest(
                    request_id="review-" + hashlib.sha256(seed.encode()).hexdigest()[:20],
                    investor=definition.investor,
                    strategy_version=definition.strategy_version,
                    account_id=definition.account_id,
                    created_on=run.trade_date,
                    source_run_id=run.run_id,
                    window=window,
                    questions=(
                        (
                            f"最近 {window.intervals} 个估值间隔收益为 {window.total_return:+.2%}。"
                            "请解释收益下降与当前策略假设的关系。"
                        ),
                        "请检查选股池、过滤条件、持有期限与风险假设，提出明确的优化候选。",
                        "请给出按同版本数据验证改动的方案；策略规则修改单独版本化。",
                    ),
                )
                if persist:
                    req = store.create_request(req)
                requests.append(req)
            if persist:
                store.save_status(definition, status)
            investors.append(
                InvestorReport(
                    definition=definition,
                    status=status,
                    decisions=tuple(d for d in run.decisions if d.agent == definition.investor),
                    plans=tuple(p for p in plans if p.investor == definition.investor),
                    latest_snapshot=snapshots[-1] if snapshots else None,
                    requests=tuple(requests),
                )
            )
    return RouterReport(source_run=run, investors=tuple(investors), preview=not persist)
