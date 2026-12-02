"""Read-only projections for the Router model."""

REPORT_TEXT_LIMIT = 500
LIST_ITEM_LIMIT = 180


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
                {
                    **advisory.model_dump(mode="json", exclude={"schema_version"}),
                    "summary": _clip(advisory.summary, REPORT_TEXT_LIMIT),
                    "style_fit_note": _clip(advisory.style_fit_note),
                }
                for advisory in summary.recent_advisories
            ],
            "probations": [
                {
                    **item.model_dump(mode="json", exclude={"schema_version"}),
                    "progress": item.progress,
                }
                for item in summary.probations
            ],
        }
    return result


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
