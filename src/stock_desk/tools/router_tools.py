"""Read-only projections for the Router model."""

from heapq import nsmallest
from operator import itemgetter

REPORT_TEXT_LIMIT = 500
LIST_ITEM_LIMIT = 180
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
            {"rule": result.rule_id, "status": result.status, "reason": _clip(result.reason, 140)}
            for result in check.results
            if result.status != "pass"
        ],
        "not_applicable": len(check.not_applicable),
    }


def _decision(decision):
    return {
        "ts_code": decision.ts_code,
        "stance": decision.stance,
        "conviction": decision.conviction,
        "thesis": _clip(decision.thesis, REPORT_TEXT_LIMIT),
        "risks": [_clip(risk, 140) for risk in decision.risks[:4]],
        "evidence": len(decision.db_evidence),
        "kb_claims": [
            {"claim": _clip(claim.claim, 140), "confidence": claim.confidence}
            for claim in decision.kb_claims[:3]
        ],
    }


def _brief(brief):
    return {
        "ts_code": brief.ts_code,
        "summary": _clip(brief.summary, REPORT_TEXT_LIMIT),
        "key_points": [_clip(point, 160) for point in brief.key_points[:4]],
        "evidence": len(brief.db_evidence),
        "kb_claims": len(brief.kb_claims),
        "source_observations": [
            {
                "source": obs.source,
                "status": obs.status,
                "item_count": obs.item_count,
                "raw_count": obs.raw_count,
            }
            for obs in brief.source_observations
        ],
        "degraded_reason": brief.degraded_reason,
    }


def _plan(plan):
    return {
        "ts_code": plan.ts_code,
        "observations": [_clip(item, 160) for item in plan.observation_conditions[:3]],
        "invalidations": [_clip(item, 160) for item in plan.invalidation_conditions[:3]],
        "observation_count": len(plan.observation_conditions),
        "invalidation_count": len(plan.invalidation_conditions),
    }


def _action(audit):
    return {
        "ts_code": audit.action.ts_code,
        "action": audit.action.action,
        "reason": _clip(audit.action.reason, 200),
        "source_refs": list(audit.action.source_refs[:6]),
        "check": _check(audit.check),
    }


def _request(request):
    return {
        "request_id": request.request_id,
        "created_on": request.created_on.isoformat(),
        "questions": [_clip(question, 180) for question in request.questions],
        "answered": request.proposal is not None,
        "changes": list(request.proposal.changes) if request.proposal else [],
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
        investors.append(
            {
                "investor": item.definition.investor,
                "display_name": item.definition.display_name,
                "strategy_version": item.definition.strategy_version,
                "status": _status(item.status),
                "decisions": [_decision(decision) for decision in item.decisions],
                "plans": [_plan(plan) for plan in item.plans],
                "actions": [_action(action) for action in item.actions],
                "research_audits": [
                    {"ts_code": decision.ts_code, **_check(check)}
                    for decision, check in behind_book
                ],
                "checker_unavailable": item.checker_unavailable,
                "watchlist": list(item.watchlist),
                "events": [
                    {"kind": event.kind, "ts_code": event.ts_code, "body": _clip(event.body, 180)}
                    for event in item.research_events[-6:]
                ],
                "requests": [_request(request) for request in item.requests],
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
            "errors": list(run.errors),
            "budget": {"used": run.budget.used_llm_calls, "max": run.budget.max_llm_calls},
        },
        "briefs": [_brief(brief) for brief in run.briefs],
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
