"""Read-only projections for the Router model."""

from heapq import nsmallest
from operator import itemgetter

REPORT_TEXT_LIMIT = 500
LIST_ITEM_LIMIT = 180
COMPACT_ACTIONS_LIMIT = 8
COMPACT_PLANS_LIMIT = 4
COMPACT_BRIEFS_LIMIT = 20
COMPACT_DECISIONS_LIMIT = 12
COMPACT_EVENTS_LIMIT = 6
COMPACT_REQUESTS_LIMIT = 3
COMPACT_ADVISORY_LIMIT = 10
COMPACT_PROBATION_LIMIT = 10
COMPACT_COUNTERFACTUAL_DAYS = 5
COMPACT_DIFFS_PER_DAY = 6
COMPACT_EXPLANATIONS_LIMIT = 4
COMPACT_METRICS_LIMIT = 4
COMPACT_NOTES_LIMIT = 3
COMPACT_FACTOR_VALUES_LIMIT = 6


def _clip(value, limit=LIST_ITEM_LIMIT):
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _check(check):
    return {
        "status": check.status,
        "checker": check.checker_revision,
        "input_hash": check.input_hash[:12],
        "rules": len(check.results),
        "failed": [
            {"rule": result.rule_id, "status": result.status, "reason": _clip(result.reason, 100)}
            for result in check.results
            if result.status != "pass"
        ][:5],
        "not_applicable": len(check.not_applicable),
    }


def _decision(decision):
    return {
        "ts_code": decision.ts_code,
        "stance": decision.stance,
        "conviction": decision.conviction,
        "thesis": _clip(decision.thesis, 220),
        "risks": [_clip(risk, 100) for risk in decision.risks[:2]],
        "evidence": len(decision.db_evidence),
        "kb_claims": [
            {"claim": _clip(claim.claim, 100), "confidence": claim.confidence}
            for claim in decision.kb_claims[:2]
        ],
    }


def _brief(brief):
    return {
        "ts_code": brief.ts_code,
        "summary": _clip(brief.summary, 200),
        "key_points": [_clip(point, 100) for point in brief.key_points[:2]],
        "evidence": len(brief.db_evidence),
        "kb_claims": len(brief.kb_claims),
        "source_observations": [
            {
                "source": _clip(obs.source, 80),
                "status": obs.status,
                **(
                    {"item_count": obs.item_count, "raw_count": obs.raw_count}
                    if obs.item_count or obs.raw_count
                    else {}
                ),
            }
            for obs in brief.source_observations[:5]
        ],
        "degraded_reason": _clip(brief.degraded_reason, 120) if brief.degraded_reason else None,
    }


def _plan(plan):
    return {
        "ts_code": plan.ts_code,
        "trade_date": plan.trade_date.isoformat(),
        "observations": [_clip(item, 100) for item in plan.observation_conditions[:2]],
        "invalidations": [_clip(item, 100) for item in plan.invalidation_conditions[:2]],
        "observation_count": len(plan.observation_conditions),
        "invalidation_count": len(plan.invalidation_conditions),
    }


def _action(audit):
    return {
        "ts_code": audit.action.ts_code,
        "as_of": audit.action.as_of.isoformat(),
        "action": audit.action.action,
        "reason": _clip(audit.action.reason, 120),
        "source_refs": list(audit.action.source_refs[:3]),
        "quantity": audit.action.quantity,
        "limit_price": audit.action.limit_price,
        **({"stop_price": audit.action.stop_price} if audit.action.stop_price is not None else {}),
        "check": {
            "status": audit.check.status,
            "failed": [
                {
                    "rule": result.rule_id,
                    "status": result.status,
                    "reason": _clip(result.reason, 80),
                }
                for result in audit.check.results
                if result.status != "pass"
            ][:3],
        },
    }


def _request(request):
    return {
        "request_id": request.request_id,
        "created_on": request.created_on.isoformat(),
        "questions": [_clip(question, 120) for question in request.questions[:2]],
        "answered": request.proposal is not None,
        "changes": [_clip(change, 120) for change in request.proposal.changes[:3]]
        if request.proposal
        else [],
    }


def _status(status):
    window = status.window
    return {
        "state": status.state,
        "reason": _clip(status.reason, 240),
        "window": (
            {
                "start_date": window.start_date.isoformat(),
                "end_date": window.end_date.isoformat(),
                "intervals": window.intervals,
                "total_return": window.total_return,
            }
            if window
            else None
        ),
    }


def compact_report(report):
    """Project the typed report into a model-sized summary.

    The full report stays in the persisted JSON/Markdown artifacts. Returning it
    verbatim to the Router overflows the model message budget and Deep Agents
    offloads it to a file that the Router's own tool allowlist cannot read.
    """
    run = report.source_run
    investors = []
    for item in report.investors:
        behind_book = list(zip(item.decisions, item.research_audits))
        actions = sorted(
            item.actions,
            key=lambda audit: (
                audit.action.as_of != run.trade_date,
                -audit.action.as_of.toordinal(),
                audit.action.action in {"observe", "cancel"},
                -audit.recorded_at.timestamp(),
            ),
        )
        plans_by_code = {}
        for plan in item.plans:
            latest = plans_by_code.get(plan.ts_code)
            if latest is None or plan.trade_date >= latest.trade_date:
                plans_by_code[plan.ts_code] = plan
        plans = sorted(
            plans_by_code.values(), key=lambda plan: (plan.trade_date, plan.ts_code), reverse=True
        )
        current_actions_by_code = {}
        current_observations_by_code = {}
        for audit in reversed(item.actions):
            if audit.action.as_of != run.trade_date:
                continue
            destination = (
                current_observations_by_code
                if audit.action.action == "observe"
                else current_actions_by_code
            )
            destination.setdefault(audit.action.ts_code, audit)
        current_decisions = list(current_actions_by_code.values())
        current_decisions.extend(
            audit
            for code, audit in current_observations_by_code.items()
            if code not in current_actions_by_code
        )
        current_decisions.sort(key=lambda audit: audit.action.action in {"observe", "cancel"})
        current_decisions = current_decisions[:COMPACT_ACTIONS_LIMIT]
        selected_action_ids = {audit.action.action_id for audit in current_decisions}
        remaining_actions = [
            audit for audit in actions if audit.action.action_id not in selected_action_ids
        ]
        compact_actions = [
            *current_decisions,
            *remaining_actions[: max(0, COMPACT_ACTIONS_LIMIT - len(current_decisions))],
        ]
        compact_plans = plans[:COMPACT_PLANS_LIMIT]
        investors.append(
            {
                "investor": item.definition.investor,
                "display_name": item.definition.display_name,
                "strategy_version": item.definition.strategy_version,
                "status": _status(item.status),
                "decisions": [
                    _decision(decision) for decision in item.decisions[:COMPACT_DECISIONS_LIMIT]
                ],
                "decisions_total": len(item.decisions),
                "omitted_decisions": max(
                    0, len(item.decisions) - min(len(item.decisions), COMPACT_DECISIONS_LIMIT)
                ),
                "plans": [_plan(plan) for plan in compact_plans],
                "plans_total": len(item.plans),
                "omitted_plans": max(0, len(item.plans) - len(compact_plans)),
                "actions": [_action(action) for action in compact_actions],
                "actions_total": len(item.actions),
                "omitted_actions": max(0, len(item.actions) - len(compact_actions)),
                "research_audits": [
                    {"ts_code": decision.ts_code, **_check(check)}
                    for decision, check in behind_book[:COMPACT_DECISIONS_LIMIT]
                ],
                "checker_unavailable": _clip(item.checker_unavailable, 120)
                if item.checker_unavailable
                else None,
                "watchlist": list(item.watchlist[:20]),
                "positions_known": False,
                "held_codes": None,
                "events": [
                    {"kind": event.kind, "ts_code": event.ts_code, "body": _clip(event.body, 120)}
                    for event in item.research_events[-COMPACT_EVENTS_LIMIT:]
                ],
                "requests": [
                    _request(request) for request in item.requests[-COMPACT_REQUESTS_LIMIT:]
                ],
                "latest_snapshot": (
                    {
                        "trade_date": item.latest_snapshot.trade_date.isoformat(),
                        "unit_nav": item.latest_snapshot.unit_nav,
                        "cash": item.latest_snapshot.cash,
                        "equity": item.latest_snapshot.equity,
                    }
                    if item.latest_snapshot
                    else None
                ),
            }
        )
    result = {
        "run": {
            "run_id": run.run_id,
            "trade_date": run.trade_date.isoformat(),
            "status": run.status.value,
            "errors": [_clip(error, 180) for error in run.errors[:5]],
            "budget": {"used": run.budget.used_llm_calls, "max": run.budget.max_llm_calls},
        },
        "briefs": [_brief(brief) for brief in run.briefs[:COMPACT_BRIEFS_LIMIT]],
        "investors": investors,
        "preview": report.preview,
    }
    if report.evolution_summary is not None:
        summary = report.evolution_summary
        result["evolution"] = {
            "recent_advisories": [
                _compact_advisory(advisory)
                for advisory in summary.recent_advisories[:COMPACT_ADVISORY_LIMIT]
            ],
            "probations": [
                _compact_probation(item) for item in summary.probations[:COMPACT_PROBATION_LIMIT]
            ],
        }
    return result


def _compact_advisory(advisory) -> dict:
    return {
        "advisory_id": advisory.advisory_id,
        "request_id": advisory.request_id,
        "investor": advisory.investor,
        "account_id": advisory.account_id,
        "strategy_version": advisory.strategy_version,
        "created_on": advisory.created_on.isoformat(),
        "experiment_id": advisory.experiment_id,
        "attempt_stats": advisory.attempt_stats.model_dump(mode="json", exclude={"schema_version"}),
        "factor_explanations": [
            {
                "factor_id": factor.factor_id,
                "factor_version": factor.factor_version,
                "economic_rationale": _clip(factor.economic_rationale),
                "suitable_regime": _clip(factor.suitable_regime),
                "invalidation_conditions": [
                    _clip(cond, 120) for cond in factor.invalidation_conditions[:3]
                ],
            }
            for factor in advisory.factor_explanations[:COMPACT_EXPLANATIONS_LIMIT]
        ],
        "holdout_verdict": advisory.holdout_verdict,
        "holdout_metrics": [
            metric.model_dump(mode="json", exclude={"schema_version"})
            for metric in advisory.holdout_metrics[:COMPACT_METRICS_LIMIT]
        ],
        "recommended_action": advisory.recommended_action,
        "style_fit_note": _clip(advisory.style_fit_note),
        "summary": _clip(advisory.summary, REPORT_TEXT_LIMIT),
    }


def _compact_probation(item) -> dict:
    payload = {
        **item.model_dump(mode="json", exclude={"schema_version", "counterfactual_details"}),
        "progress": item.progress,
    }
    if item.status != "observing":
        if item.style_fit_note is not None:
            payload["style_fit_note"] = _clip(item.style_fit_note)
        recent_days = item.counterfactual_details[-COMPACT_COUNTERFACTUAL_DAYS:]
        payload["counterfactual_details"] = [
            {
                "observation_id": day.observation_id,
                "probation_id": day.probation_id,
                "trade_date": day.trade_date.isoformat(),
                "baseline_nav": day.baseline_nav,
                "evaluated_codes": list(day.evaluated_codes[:COMPACT_DIFFS_PER_DAY]),
                "counterfactual_diffs": [
                    {
                        "ts_code": diff.ts_code,
                        "baseline_action": diff.baseline_action,
                        "candidate_effect": diff.candidate_effect,
                        "reason": _clip(diff.reason, 140),
                        "factor_values": {
                            _clip(key, 60): value
                            for key, value in nsmallest(
                                COMPACT_FACTOR_VALUES_LIMIT,
                                diff.factor_values.items(),
                                key=itemgetter(0),
                            )
                        },
                        "horizon_days": diff.horizon_days,
                        "settled_on": diff.settled_on.isoformat() if diff.settled_on else None,
                        "realized_return_delta": diff.realized_return_delta,
                    }
                    for diff in day.counterfactual_diffs[:COMPACT_DIFFS_PER_DAY]
                ],
                "settled_return_delta": day.settled_return_delta,
                "notes": [_clip(note, 140) for note in day.notes[:COMPACT_NOTES_LIMIT]],
            }
            for day in recent_days
        ]
    return payload


def router_tools(report):
    def router_status() -> dict:
        """Read selected investor health, pending review requests and current audit status."""
        return {
            item.definition.investor: {
                "status": item.status.model_dump(mode="json"),
                "pending": [
                    request.model_dump(mode="json")
                    for request in item.requests
                    if request.proposal is None
                ],
                "actions": [_action(audit) for audit in item.actions[-5:]],
            }
            for item in report().investors
        }

    def report_summary() -> dict:
        """Read a compact typed aggregate of runs, briefs, judgments and audits."""
        return compact_report(report())

    return [router_status, report_summary]
