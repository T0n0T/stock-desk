"""Top-level router: typed aggregation and review requests, without network calls."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date
from shlex import quote
from typing import TYPE_CHECKING

from stock_desk.contracts import RunReport
from stock_desk.investor.models import ActionIntent, InvestorScope
from stock_desk.policy.evidence import context_from_run
from stock_desk.policy.rules import canonical_hash, evaluate_research, get_policy
from stock_desk.router.health import evaluate_health
from stock_desk.router.models import (
    CounterfactualDayDigest,
    DailyPlan,
    EvolutionAdvisoryDigest,
    EvolutionReportSummary,
    InvestorDefinition,
    InvestorReport,
    OptimizationRequest,
    ProbationReportItem,
    RouterReport,
)
from stock_desk.store.repository import InvestorAssessment, InvestorRepository
from stock_desk.store.sqlite import StateStore
from stock_desk.tools.investor_tools import InvestorTools

if TYPE_CHECKING:
    from stock_desk.evolution.models import EvolutionAdvisory, ProbationRecord
    from stock_desk.evolution.store import EvolutionStore


_RECENT_ADVISORY_LIMIT = 10
_PROBATION_PRIORITY = {"flagged_degraded": 0, "ready_for_decision": 1, "observing": 2}


def builtin_definitions() -> list[InvestorDefinition]:
    from stock_desk.roles.loader import load_roles

    return [role.definition() for role in load_roles().values() if role.kind == "investor"]


def build_report(
    run: RunReport,
    definitions: list[InvestorDefinition],
    store: StateStore,
    *,
    plans: tuple[DailyPlan, ...] = (),
    persist: bool = True,
    evolution_store: EvolutionStore | None = None,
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
    repository = InvestorRepository(store)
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
            scope = InvestorScope(
                investor=definition.investor,
                account_id=definition.account_id,
                strategy_version=definition.strategy_version,
            )
            events = tuple(repository.events(scope, run.trade_date, current=True))
            actions = tuple(repository.actions(scope, run.trade_date, current=True))
            own_decisions = tuple(d for d in run.decisions if d.agent == definition.investor)
            audits, checker_unavailable = [], None
            try:
                policy = get_policy(scope)
            except ValueError as exc:
                checker_unavailable = str(exc)
            else:
                for decision in own_decisions:
                    decision_ref = f"decision:{run.run_id}:{scope.investor}:{decision.ts_code}"
                    run_ref = f"run:{run.run_id}"
                    packages = repository.packages(scope, run.trade_date, decision.ts_code)
                    available_refs = {ref for package in packages for ref in package.source_refs}
                    if {decision_ref, run_ref} <= available_refs:
                        context = repository.resolve_context(
                            scope,
                            decision.ts_code,
                            run.trade_date,
                            (run_ref, decision_ref),
                            definition=definition,
                        )
                        if not context.assessments:
                            # The investor may have saved the qualitative assessment
                            # after the decision; bind the latest same-day assessment
                            # facts so the independent research audit can check them.
                            latest = {}
                            for event in repository.events(
                                scope, run.trade_date, decision.ts_code, current=True
                            ):
                                if event.kind == "assessment":
                                    for fact in InvestorAssessment.model_validate_json(
                                        event.body
                                    ).facts(event):
                                        latest[fact.field] = fact
                            if latest:
                                context = repository.resolve_context(
                                    scope,
                                    decision.ts_code,
                                    run.trade_date,
                                    (run_ref, decision_ref),
                                    definition=definition,
                                    assessments=tuple(latest.values()),
                                )
                    else:
                        context = context_from_run(run, scope, decision.ts_code)
                    intent = ActionIntent(
                        action_id="research-"
                        + canonical_hash([run.run_id, scope, decision.ts_code])[:40],
                        scope=scope,
                        ts_code=decision.ts_code,
                        as_of=run.trade_date,
                        action="observe",
                        reason="independent original research audit",
                        source_refs=(f"decision:{run.run_id}:{scope.investor}:{decision.ts_code}",),
                    )
                    audits.append(evaluate_research(intent, context, policy))
            stored_plans = tuple(
                DailyPlan.model_validate_json(e.body) for e in events if e.kind == "plan"
            )
            investors.append(
                InvestorReport(
                    definition=definition,
                    status=status,
                    decisions=own_decisions,
                    plans=tuple(p for p in plans if p.investor == definition.investor)
                    + stored_plans,
                    tools_available=repository.available,
                    watchlist=InvestorTools(definition, run.trade_date, store).state().watchlist,
                    research_events=events,
                    thesis_changes=tuple(e for e in events if e.kind == "thesis_review"),
                    actions=actions,
                    research_audits=tuple(audits),
                    checker_unavailable=checker_unavailable,
                    latest_snapshot=snapshots[-1] if snapshots else None,
                    requests=tuple(requests),
                )
            )
    evolution_summary = None
    if evolution_store is not None:
        scopes = {
            InvestorScope(
                investor=d.investor, account_id=d.account_id, strategy_version=d.strategy_version
            )
            for d in definitions
        }
        evolution_summary = _evolution_summary(evolution_store, scopes, run.trade_date)
    return RouterReport(
        source_run=run,
        investors=tuple(investors),
        preview=not persist,
        evolution_summary=evolution_summary,
    )


def _evolution_summary(
    store: EvolutionStore, scopes: set[InvestorScope], as_of: date
) -> EvolutionReportSummary:
    with store.transaction(write=False):
        holdouts = {
            experiment.experiment_id: experiment
            for experiment in store.list_experiments(stage="holdout", as_of=as_of)
            if experiment.scope in scopes
        }
        advisories = {
            advisory.advisory_id: advisory
            for advisory in store.list_advisories(as_of=as_of)
            if advisory.scope in scopes
        }
        recent = []
        for advisory in list(reversed(advisories.values()))[:_RECENT_ADVISORY_LIMIT]:
            holdout = holdouts.get(advisory.experiment_id) if advisory.experiment_id else None
            if holdout and (
                holdout.scope != advisory.scope or holdout.request_id != advisory.request_id
            ):
                holdout = None
            recent.append(EvolutionAdvisoryDigest.from_advisory(advisory, holdout))
        probations = []
        for probation in store.list_probations(as_of=as_of):
            holdout = holdouts.get(probation.experiment_id)
            if (
                holdout is None
                or holdout.verdict != "pass"
                or holdout.scope != probation.scope
                or holdout.request_id != probation.request_id
            ):
                continue
            advisory = advisories.get(probation.advisory_id)
            item = _probation_report(store, probation, advisory, as_of)
            if item is not None:
                probations.append(item)
    probations.sort(key=lambda item: _PROBATION_PRIORITY[item.status])
    return EvolutionReportSummary(recent_advisories=tuple(recent), probations=tuple(probations))


def _probation_report(
    store: EvolutionStore,
    probation: ProbationRecord,
    advisory: EvolutionAdvisory | None,
    as_of: date,
) -> ProbationReportItem | None:
    status = store.latest_probation_status(probation.probation_id, as_of=as_of)
    if status not in {"observing", "ready_for_decision", "flagged_degraded"}:
        return None

    observations = store.list_probation_observations(probation.probation_id, as_of=as_of)
    effects = Counter(
        diff.candidate_effect
        for observation in observations
        for diff in observation.counterfactual_diffs
    )
    settled = [
        observation.settled_return_delta
        for observation in observations
        if observation.settled_return_delta is not None
    ]
    comparison = {}
    if status != "observing":
        navs = [
            observation.baseline_nav
            for observation in observations
            if observation.baseline_nav is not None
        ]
        style_fit_note = (
            advisory.style_fit_note
            if advisory
            and advisory.scope == probation.scope
            and advisory.experiment_id == probation.experiment_id
            else None
        )
        comparison = {
            "baseline_nav_change": navs[-1] / navs[0] - 1
            if len(navs) >= 2 and navs[0] > 0
            else None,
            "counterfactual_details": tuple(
                CounterfactualDayDigest.from_observation(observation)
                for observation in observations
            ),
            "style_fit_note": style_fit_note,
            "decide_command": (
                f"stock-desk evolution decide {quote(probation.experiment_id)} "
                f"--evolution-db {quote(str(store.path))} "
                "--action '<approve|reject|defer>' --reviewer '<reviewer>' --rationale '<rationale>'"
            ),
        }
    return ProbationReportItem(
        probation_id=probation.probation_id,
        experiment_id=probation.experiment_id,
        request_id=probation.request_id,
        investor=probation.scope.investor,
        account_id=probation.scope.account_id,
        strategy_version=probation.scope.strategy_version,
        status=status,
        completed_trading_days=len(observations),
        target_trading_days=probation.target_trading_days,
        would_block=effects["would_block"],
        would_highlight=effects["would_highlight"],
        settled_return_delta=sum(settled) if settled else None,
        **comparison,
    )
