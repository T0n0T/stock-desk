"""Investor-facing capabilities bound by the host to one identity and report date.

No raw database, evidence importer, policy context, NAV setter or identity selector
is exposed by these methods. This Python interface is not an OS sandbox.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from collections.abc import Callable
from decimal import Decimal
from typing import TYPE_CHECKING

from pydantic import Field, model_serializer

from stock_desk.broker.models import BrokerAccountView
from stock_desk.broker.service import PaperBroker
from stock_desk.broker.store import BrokerStore
from stock_desk.contracts import Decision, KbClaim, Stance
from stock_desk.factors.models import FactorCitation
from stock_desk.investor.models import (
    AccountContext,
    ActionAudit,
    ActionIntent,
    ActionKind,
    ActivePlanView,
    Frozen,
    InvestorScope,
    PlanStatusKind,
    PlanStatusUpdate,
    RecentDecisionView,
    ResearchEvent,
    Text,
    ThesisReview,
)
from stock_desk.ledger.service import PaperLedger
from stock_desk.policy.rules import evaluate_action, get_policy
from stock_desk.router.health import evaluate_health
from stock_desk.router.models import (
    DailyPlan,
    EvolutionAdvisoryDigest,
    InvestorDefinition,
    InvestorStatus,
    OptimizationProposal,
    OptimizationRequest,
    PerformanceSnapshot,
)
from stock_desk.store.repository import (
    EvidencePackage,
    InvestorAssessment,
    InvestorRepository,
    record_id,
    utc_now,
)

if TYPE_CHECKING:
    from stock_desk.evolution.store import EvolutionStore


class ToolState(Frozen):
    scope: InvestorScope
    as_of: dt.date
    tools_available: bool
    status: InvestorStatus
    latest_snapshot: PerformanceSnapshot | None = None
    account: AccountContext
    broker: BrokerAccountView | None = None
    pending_requests: tuple[OptimizationRequest, ...] = ()
    watchlist: tuple[str, ...] = ()
    active_plans: tuple[ActivePlanView, ...] = ()
    recent_decisions: tuple[RecentDecisionView, ...] = ()
    evolution_advisories: tuple[dict, ...] = ()

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        result = handler(self)
        if self.broker is None:
            result.pop("broker", None)
        if not self.evolution_advisories:
            result.pop("evolution_advisories", None)
        return result


class ToolHistory(Frozen):
    tools_available: bool
    events: tuple[ResearchEvent, ...] = ()
    actions: tuple[ActionAudit, ...] = ()
    evidence_packages: tuple[EvidencePackage, ...] = ()


class _Watch(Frozen):
    watching: bool = Field(strict=True)
    reason: Text


class _ReviewAnswer(Frozen):
    analysis: Text
    changes: tuple[Text, ...] = Field(min_length=1)
    validation_plan: Text


class _DecisionItem(Frozen):
    ts_code: str
    stance: Stance
    conviction: int = Field(ge=0, le=100)
    thesis: str
    risks: list[str] | None = None
    kb_claims: list[KbClaim] | None = None
    factor_citations: list[FactorCitation] | None = None


class _ActionItem(Frozen):
    ts_code: str
    action: ActionKind
    reason: str
    idempotency_key: str
    source_refs: list[str] | None = None
    quantity: int | None = None
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    supersedes_action_id: str | None = None


class _CarryForwardItem(Frozen):
    ts_code: str
    prior_event_id: str


_CLOSED_PLAN_STATUSES = frozenset({"triggered", "invalidated", "expired", "superseded"})


class InvestorTools:
    def __init__(
        self,
        definition: InvestorDefinition,
        as_of: dt.date,
        store,
        *,
        clock=utc_now,
        broker_store: BrokerStore | None = None,
        evolution_store: EvolutionStore | None = None,
    ):
        self.definition = InvestorDefinition.model_validate(definition.model_dump(mode="python"))
        self.scope = InvestorScope(
            investor=definition.investor,
            account_id=definition.account_id,
            strategy_version=definition.strategy_version,
        )
        self.as_of = dt.date.fromisoformat(str(as_of))
        self._store, self._repo, self._clock = store, InvestorRepository(store), clock
        self._broker = PaperBroker(broker_store, PaperLedger(store)) if broker_store else None
        self._evolution_store = evolution_store

    @staticmethod
    def record_batch(items: list[dict], item_type: type[Frozen], record: Callable) -> dict:
        """Apply a single-item tool independently to each validated input in order."""
        if not isinstance(items, list):
            raise TypeError("items must be a list")
        results = []
        failed = 0
        for index, item in enumerate(items):
            try:
                args = item_type.model_validate(item)
                result = record(**args.model_dump(mode="python"))
            except (TypeError, ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
                results.append({"index": index, "error": str(exc)})
                failed += 1
            else:
                results.append({"index": index, "result": result})
        return {
            "results": results,
            "summary": {"succeeded": len(results) - failed, "failed": failed},
        }

    @staticmethod
    def _project_active_plans(events: list[ResearchEvent]) -> tuple[ActivePlanView, ...]:
        replaced = {e.supersedes_id for e in events if e.supersedes_id}
        plans_by_id: dict[str, tuple[ResearchEvent, DailyPlan]] = {}
        latest_status: dict[str, tuple[ResearchEvent, PlanStatusUpdate]] = {}
        for event in events:
            if event.kind == "plan":
                plans_by_id[event.event_id] = (event, DailyPlan.model_validate_json(event.body))
            elif event.kind == "plan_status":
                update = PlanStatusUpdate.model_validate_json(event.body)
                latest_status[update.plan_event_id] = (event, update)
        active: list[ActivePlanView] = []
        for plan_id, (plan_event, plan) in plans_by_id.items():
            if plan_id in replaced:
                continue
            status_entry = latest_status.get(plan_id)
            if status_entry is not None:
                status_event, update = status_entry
                if update.status in _CLOSED_PLAN_STATUSES:
                    continue
                status: PlanStatusKind = update.status
                updated_on = status_event.business_date
                status_reason = update.reason
                next_review = update.next_review_date
            else:
                status = "active"
                updated_on = plan_event.business_date
                status_reason = None
                next_review = None
            active.append(
                ActivePlanView(
                    plan_event_id=plan_id,
                    ts_code=plan.ts_code,
                    created_on=plan.trade_date,
                    status=status,
                    status_updated_on=updated_on,
                    status_reason=status_reason,
                    observation_conditions=plan.observation_conditions,
                    invalidation_conditions=plan.invalidation_conditions,
                    next_review_date=next_review,
                    source_refs=plan_event.source_refs,
                )
            )
        return tuple(active)

    @staticmethod
    def _project_recent_decisions(
        events: list[ResearchEvent], *, limit: int = 10
    ) -> tuple[RecentDecisionView, ...]:
        latest_by_code: dict[str, RecentDecisionView] = {}
        for event in events:
            if event.kind != "decision":
                continue
            decision = Decision.model_validate_json(event.body)
            latest_by_code[decision.ts_code] = RecentDecisionView(
                event_id=event.event_id,
                ts_code=decision.ts_code,
                trade_date=decision.trade_date,
                stance=decision.stance.value,
                conviction=decision.conviction,
                thesis=decision.thesis[:240],
            )
        ordered = sorted(
            latest_by_code.values(),
            key=lambda item: (item.trade_date, item.ts_code),
            reverse=True,
        )
        return tuple(ordered[:limit])

    def state(self) -> ToolState:
        broker = self._broker.account_view(self.scope, self.as_of) if self._broker else None
        advisories = self._project_evolution_advisories()
        with self._store.transaction(write=False):
            snapshots = self._store.snapshots(self.definition, self.as_of)
            all_events = self._repo.events(self.scope, self.as_of)
            watches = {}
            for event in all_events:
                if event.kind == "watch":
                    watches[event.ts_code] = _Watch.model_validate_json(event.body).watching
            return ToolState(
                scope=self.scope,
                as_of=self.as_of,
                tools_available=self._repo.available,
                status=evaluate_health(self.definition, snapshots, self.as_of),
                latest_snapshot=snapshots[-1] if snapshots else None,
                account=self._repo.account_context(self.definition, self.as_of),
                broker=broker,
                pending_requests=tuple(
                    r
                    for r in self._store.requests(self.definition, self.as_of)
                    if r.proposal is None
                ),
                watchlist=tuple(sorted(code for code, watching in watches.items() if watching)),
                active_plans=self._project_active_plans(all_events),
                recent_decisions=self._project_recent_decisions(all_events),
                evolution_advisories=advisories,
            )

    def _project_evolution_advisories(self) -> tuple[dict, ...]:
        store = self._evolution_store
        if store is None:
            return ()

        summaries = []
        with store.transaction(write=False):
            for advisory in reversed(
                store.list_advisories(investor=self.scope.investor, as_of=self.as_of)
            ):
                if (
                    advisory.scope != self.scope
                    or not advisory.experiment_id
                    or advisory.attempt_stats.holdout_passed == 0
                ):
                    continue
                probation = store.get_probation_by_experiment(
                    advisory.experiment_id, as_of=self.as_of
                )
                if (
                    probation is None
                    or probation.scope != self.scope
                    or probation.advisory_id != advisory.advisory_id
                    or probation.request_id != advisory.request_id
                ):
                    continue
                status = store.latest_probation_status(probation.probation_id, as_of=self.as_of)
                if status not in {"observing", "ready_for_decision"}:
                    continue
                holdout = store.get_experiment(advisory.experiment_id)
                if (
                    holdout is None
                    or holdout.stage != "holdout"
                    or holdout.verdict != "pass"
                    or holdout.evaluated_on > self.as_of
                    or holdout.scope != self.scope
                    or holdout.request_id != advisory.request_id
                ):
                    continue
                digest = EvolutionAdvisoryDigest.from_advisory(advisory, holdout)
                summaries.append(
                    {
                        **digest.model_dump(mode="json", exclude={"schema_version"}),
                        "probation_status": status,
                    }
                )
                if len(summaries) == 3:
                    break
        return tuple(summaries)

    def history(self, ts_code=None, *, current=False) -> ToolHistory:
        if ts_code is not None:
            ResearchEvent.valid_code(ts_code)
        with self._store.transaction(write=False):
            return ToolHistory(
                tools_available=self._repo.available,
                events=tuple(self._repo.events(self.scope, self.as_of, ts_code, current=current)),
                actions=tuple(self._repo.actions(self.scope, self.as_of, ts_code, current=current)),
                evidence_packages=tuple(self._repo.packages(self.scope, self.as_of, ts_code)),
            )

    def assessment_facts(self, ts_code):
        """Return this investor's latest same-day assessment facts for a stock."""
        ResearchEvent.valid_code(ts_code)
        with self._store.transaction(write=False):
            facts = {}
            for event in self._repo.events(self.scope, self.as_of, ts_code, current=True):
                if event.kind == "assessment":
                    for fact in InvestorAssessment.model_validate_json(event.body).facts(event):
                        facts[fact.field] = fact
            return tuple(facts.values())

    def _moment(self, dry_run):
        now = self._clock()
        if not isinstance(now, dt.datetime):
            raise TypeError("host clock must return datetime")
        if self.as_of > now.date():
            raise ValueError("future business date")
        if not dry_run and self.as_of != now.date() and not self._store.temporary_replay:
            raise ValueError("historical writes require an explicit temporary replay store")
        if not dry_run and not self._repo.available:
            raise ValueError("investor tools unavailable: no state database")
        return now

    def _event(
        self,
        ts_code,
        kind,
        body,
        *,
        source_refs=(),
        idempotency_key,
        supersedes_id=None,
        dry_run=False,
    ):
        now = self._moment(dry_run)
        request = {
            "ts_code": ts_code,
            "kind": kind,
            "body": body,
            "source_refs": tuple(source_refs),
            "business_date": self.as_of,
            "supersedes_id": supersedes_id,
        }
        with self._store.transaction(write=not dry_run):
            event = ResearchEvent(
                event_id=record_id("event", self.scope, idempotency_key),
                scope=self.scope,
                ts_code=ts_code,
                kind=kind,
                body=body,
                source_refs=tuple(source_refs),
                business_date=self.as_of,
                available_on=now.date(),
                recorded_at=now,
                supersedes_id=supersedes_id,
            )
            return self._repo.append_event(
                event, idempotency_key=idempotency_key, request=request, dry_run=dry_run
            )

    def append_note(
        self, ts_code, body, *, source_refs=(), idempotency_key, supersedes_id=None, dry_run=False
    ):
        return self._event(
            ts_code,
            "note",
            body,
            source_refs=source_refs,
            idempotency_key=idempotency_key,
            supersedes_id=supersedes_id,
            dry_run=dry_run,
        )

    def watch(
        self,
        ts_code,
        watching,
        *,
        reason,
        idempotency_key,
        source_refs=(),
        dry_run=False,
    ):
        payload = _Watch(watching=watching, reason=reason)
        return self._event(
            ts_code,
            "watch",
            payload.model_dump_json(),
            source_refs=source_refs,
            idempotency_key=idempotency_key,
            dry_run=dry_run,
        )

    def save_assessment(
        self,
        ts_code,
        assessment: InvestorAssessment,
        *,
        source_refs,
        idempotency_key,
        supersedes_id=None,
        dry_run=False,
    ):
        assessment = InvestorAssessment.model_validate(assessment.model_dump(mode="python"))
        if not source_refs:
            raise ValueError("assessment needs source references")
        refs = tuple(source_refs)
        if assessment.moat is not None:
            refs += tuple(
                ref for dimension in assessment.moat.dimensions for ref in dimension.source_refs
            )
        refs = tuple(dict.fromkeys(refs))
        with self._store.transaction(write=not dry_run):
            self._repo.validate_refs(refs, self.scope, ts_code, self.as_of, strict=True)
            return self._event(
                ts_code,
                "assessment",
                assessment.model_dump_json(),
                source_refs=refs,
                idempotency_key=idempotency_key,
                supersedes_id=supersedes_id,
                dry_run=dry_run,
            )

    def review_thesis(self, ts_code, review: ThesisReview, *, idempotency_key, dry_run=False):
        review = ThesisReview.model_validate(review.model_dump(mode="python"))
        if (
            not review.evidence_refs
            or not review.invalidation_conditions
            or any(
                not value.strip()
                for value in (*review.evidence_refs, *review.invalidation_conditions)
            )
        ):
            raise ValueError("hypothesis review needs evidence and invalidation conditions")
        if review.next_review_date is not None and review.next_review_date < self.as_of:
            raise ValueError("next review date is in the past")
        with self._store.transaction(write=not dry_run):
            hypothesis = self._repo.reference(
                review.hypothesis_ref, self.scope, ts_code, self.as_of
            )
            if not isinstance(hypothesis, ResearchEvent) or hypothesis.kind not in {
                "note",
                "thesis_review",
            }:
                raise ValueError("hypothesis must reference a research note or review")
            self._repo.validate_refs(
                review.evidence_refs, self.scope, ts_code, self.as_of, strict=True
            )
            return self._event(
                ts_code,
                "thesis_review",
                review.model_dump_json(),
                source_refs=(review.hypothesis_ref, *review.evidence_refs),
                idempotency_key=idempotency_key,
                dry_run=dry_run,
            )

    def save_plan(
        self,
        ts_code,
        *,
        run_ref,
        observation_conditions,
        invalidation_conditions,
        idempotency_key,
        supersedes_id=None,
        dry_run=False,
    ):
        with self._store.transaction(write=not dry_run):
            package = self._repo.reference(run_ref, self.scope, ts_code, self.as_of)
            if (
                not isinstance(package, EvidencePackage)
                or not run_ref.startswith(("run:", "decision:"))
                or package.context.as_of != self.as_of
            ):
                raise ValueError("plan requires a same-date, same-scope run/decision reference")
            run_refs = [ref for ref in package.source_refs if ref.startswith("run:")]
            if len(run_refs) != 1:
                raise ValueError("plan run is not uniquely identified")
            plan = DailyPlan(
                investor=self.scope.investor,
                strategy_version=self.scope.strategy_version,
                trade_date=self.as_of,
                run_id=run_refs[0][4:],
                ts_code=ts_code,
                observation_conditions=tuple(observation_conditions),
                invalidation_conditions=tuple(invalidation_conditions),
            )
            return self._event(
                ts_code,
                "plan",
                plan.model_dump_json(),
                source_refs=(run_ref,),
                idempotency_key=idempotency_key,
                supersedes_id=supersedes_id,
                dry_run=dry_run,
            )

    def update_plan_status(
        self,
        ts_code,
        plan_event_id: str,
        status: PlanStatusKind,
        *,
        reason: str,
        idempotency_key: str,
        source_refs=(),
        next_review_date: dt.date | None = None,
        dry_run: bool = False,
    ) -> ResearchEvent:
        if next_review_date is not None and next_review_date < self.as_of:
            raise ValueError("next review date is in the past")
        update = PlanStatusUpdate(
            plan_event_id=plan_event_id,
            status=status,
            reason=reason,
            next_review_date=next_review_date,
        )
        plan_ref = f"plan:{plan_event_id}"
        refs = tuple(dict.fromkeys((plan_ref, *source_refs)))
        with self._store.transaction(write=not dry_run):
            target = self._repo.reference(plan_ref, self.scope, ts_code, self.as_of)
            if not isinstance(target, ResearchEvent) or target.kind != "plan":
                raise ValueError("plan_event_id must reference an existing plan")
            self._repo.validate_refs(refs, self.scope, ts_code, self.as_of, strict=True)
            return self._event(
                ts_code,
                "plan_status",
                update.model_dump_json(),
                source_refs=refs,
                idempotency_key=idempotency_key,
                dry_run=dry_run,
            )

    def _action(
        self,
        ts_code,
        action,
        reason,
        *,
        source_refs,
        quantity,
        limit_price,
        stop_price,
        idempotency_key,
        supersedes_action_id,
        dry_run,
        persist,
    ):
        now = self._moment(dry_run or not persist)
        refs = tuple(source_refs)
        if supersedes_action_id and f"action:{supersedes_action_id}" not in refs:
            refs += (f"action:{supersedes_action_id}",)
        intent = ActionIntent(
            action_id=record_id("action", self.scope, idempotency_key),
            scope=self.scope,
            ts_code=ts_code,
            as_of=self.as_of,
            action=action,
            reason=reason,
            source_refs=refs,
            quantity=quantity,
            limit_price=limit_price,
            stop_price=stop_price,
        )
        intent_payload = (
            intent
            if intent.stop_price is not None
            else intent.model_dump(mode="json", exclude={"stop_price"})
        )
        request = {"action": intent_payload, "supersedes_action_id": supersedes_action_id}
        with self._store.transaction(write=persist and not dry_run):
            old = self._repo.existing("action_audits", self.scope, idempotency_key, request)
            if old and persist:
                return ActionAudit.model_validate_json(old)
            if action == "cancel" and not supersedes_action_id:
                raise ValueError("cancel requires an own unimplemented intent")
            if supersedes_action_id:
                previous = self._repo.reference(
                    f"action:{supersedes_action_id}", self.scope, ts_code, self.as_of
                )
                current = self._repo.actions(self.scope, self.as_of, ts_code, current=True)
                if previous not in current or previous.action.action == "cancel":
                    raise ValueError("intent is already superseded or withdrawn")
            context = self._repo.resolve_context(
                self.scope, ts_code, self.as_of, refs, definition=self.definition
            )
            check = evaluate_action(intent, context, get_policy(self.scope))
            if not persist:
                return check
            audit = ActionAudit(
                action=intent,
                check=check,
                recorded_at=now,
                supersedes_action_id=supersedes_action_id,
            )
            return self._repo.append_action(
                audit,
                context=context,
                idempotency_key=idempotency_key,
                request=request,
                dry_run=dry_run,
            )

    def check_action(
        self,
        ts_code,
        action,
        reason,
        *,
        source_refs=(),
        quantity=None,
        limit_price=None,
        stop_price=None,
        idempotency_key,
        supersedes_action_id=None,
    ):
        return self._action(
            ts_code,
            action,
            reason,
            source_refs=source_refs,
            quantity=quantity,
            limit_price=limit_price,
            stop_price=stop_price,
            idempotency_key=idempotency_key,
            supersedes_action_id=supersedes_action_id,
            dry_run=True,
            persist=False,
        )

    def record_action(
        self,
        ts_code,
        action,
        reason,
        *,
        source_refs=(),
        quantity=None,
        limit_price=None,
        stop_price=None,
        idempotency_key,
        supersedes_action_id=None,
        dry_run=False,
    ):
        return self._action(
            ts_code,
            action,
            reason,
            source_refs=source_refs,
            quantity=quantity,
            limit_price=limit_price,
            stop_price=stop_price,
            idempotency_key=idempotency_key,
            supersedes_action_id=supersedes_action_id,
            dry_run=dry_run,
            persist=True,
        )

    def respond_review(self, request_id, *, analysis, changes, validation_plan, dry_run=False):
        self._moment(dry_run)
        answer = _ReviewAnswer(
            analysis=analysis, changes=tuple(changes), validation_plan=validation_plan
        )
        with self._store.transaction(write=not dry_run):
            requests = self._store.requests(self.definition, self.as_of)
            matches = [request for request in requests if request.request_id == request_id]
            if len(matches) != 1:
                raise ValueError("review request is not visible in this scope")
            proposal = OptimizationProposal(
                request_id=request_id,
                investor=self.scope.investor,
                strategy_version=self.scope.strategy_version,
                account_id=self.scope.account_id,
                submitted_on=self.as_of,
                **answer.model_dump(),
            )
            if matches[0].proposal and matches[0].proposal != proposal:
                raise ValueError("proposal conflict")
            if not dry_run:
                self._store.answer(proposal)
                if self._evolution_store is not None and not self._evolution_store.read_only:
                    self._evolution_store.save_work_event(
                        request_id=request_id,
                        scope=self.scope,
                        event_date=self.as_of,
                        status="queued",
                    )
            return proposal


def investor_tools(
    bound: InvestorTools,
    research,
    save_decision,
    *,
    factor_sheet=None,
    allowed_codes=None,
    review_only: bool = False,
    premarket_brief=None,
    carry_forward=None,
):
    def _ensure_allowed(ts_code: str) -> None:
        if allowed_codes is None:
            return
        allowed = set(allowed_codes(bound.scope))
        if ts_code not in allowed:
            raise ValueError(
                f"security {ts_code} is outside this investor's allowed scope; allowed: "
                + (", ".join(sorted(allowed)) or "none")
            )

    def state() -> ToolState:
        """Read your account, investor health, watchlist, review requests and evolution advisories."""
        return bound.state()

    def history(ts_code: str | None = None, current: bool = False) -> ToolHistory:
        """Read your visible research notes, source packages, and action audits."""
        return bound.history(ts_code, current=current)

    def respond_review(
        request_id: str, analysis: str, changes: list[str], validation_plan: str
    ) -> OptimizationProposal:
        """Answer your own visible review request with hypotheses and a validation plan."""
        return bound.respond_review(
            request_id, analysis=analysis, changes=changes, validation_plan=validation_plan
        )

    if review_only:
        return [state, history, respond_review]

    def update_plan_status(
        ts_code: str,
        plan_event_id: str,
        status: PlanStatusKind,
        reason: str,
        idempotency_key: str,
        source_refs: list[str] | None = None,
        next_review_date: dt.date | None = None,
    ) -> ResearchEvent:
        """Append a lifecycle status update for one of your own conditional plans.

        status must be one of: active, confirmed, deferred, triggered, invalidated, expired, superseded.
        Closed statuses (triggered/invalidated/expired/superseded) remove the plan from active_plans.
        """
        _ensure_allowed(ts_code)
        return bound.update_plan_status(
            ts_code,
            plan_event_id,
            status,
            reason=reason,
            idempotency_key=idempotency_key,
            source_refs=source_refs or (),
            next_review_date=next_review_date,
        )

    def append_note(
        ts_code: str,
        body: str,
        idempotency_key: str,
        source_refs: list[str] | None = None,
        supersedes_id: str | None = None,
    ) -> ResearchEvent:
        """Append or supersede your own dated research note."""
        _ensure_allowed(ts_code)
        return bound.append_note(
            ts_code,
            body,
            source_refs=source_refs or (),
            idempotency_key=idempotency_key,
            supersedes_id=supersedes_id,
        )

    def check_action(
        ts_code: str,
        action: ActionKind,
        reason: str,
        idempotency_key: str,
        source_refs: list[str] | None = None,
        quantity: int | None = None,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
        supersedes_action_id: str | None = None,
    ):
        """Recompute strategy checks on an intended action from scoped sources and account facts.

        limit_price is optional (None = market-on-open); stop_price is optional for reduce/exit
        intraday conditional stop-loss triggers (fills only if next-session low <= stop_price).
        source_refs must be existing evidence:/run:/event:/decision: references,
        never raw table:field names.
        """
        _ensure_allowed(ts_code)
        return bound.check_action(
            ts_code,
            action,
            reason,
            source_refs=source_refs or (),
            quantity=quantity,
            limit_price=limit_price,
            stop_price=stop_price,
            idempotency_key=idempotency_key,
            supersedes_action_id=supersedes_action_id,
        )

    def record_action(
        ts_code: str,
        action: ActionKind,
        reason: str,
        idempotency_key: str,
        source_refs: list[str] | None = None,
        quantity: int | None = None,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
        supersedes_action_id: str | None = None,
    ) -> ActionAudit:
        """Append an intent audit, recomputing every rule using the supplied source references.

        limit_price is optional (None = market-on-open); stop_price is optional for reduce/exit
        intraday conditional stop-loss triggers (fills only if next-session low <= stop_price).
        source_refs must be existing evidence:/run:/event:/decision: references,
        never raw table:field names.
        """
        if premarket_brief is not None and action not in {"observe", "hold", "cancel"}:
            raise ValueError(
                "premarket only supports observe, hold, cancel, and update_plan_status; "
                "new trade orders must be submitted in post-market daily"
            )
        _ensure_allowed(ts_code)
        return bound.record_action(
            ts_code,
            action,
            reason,
            source_refs=source_refs or (),
            quantity=quantity,
            limit_price=limit_price,
            stop_price=stop_price,
            idempotency_key=idempotency_key,
            supersedes_action_id=supersedes_action_id,
        )

    def batch_record_actions(items: list[dict]) -> dict:
        """Record several action audits independently in input order, with full checks per item.

        Each item uses record_action inputs: ts_code, action, reason, idempotency_key,
        and optional source_refs, quantity, limit_price, stop_price, supersedes_action_id.
        """
        return bound.record_batch(items, _ActionItem, record_action)

    if premarket_brief is not None:

        def overnight_brief() -> dict:
            """Read pre-market overnight global indices (Yahoo Finance) and cls.cn news."""
            return premarket_brief()

        return [
            state,
            history,
            overnight_brief,
            update_plan_status,
            append_note,
            check_action,
            record_action,
            batch_record_actions,
        ]

    def assigned_research() -> dict:
        """Read research assigned to you for this run, including source references and factor sheets."""
        return research(bound.scope)

    def read_factor_sheet(ts_code: str) -> dict:
        """Read host-computed strategy factors for an assigned candidate to ground your explanation."""
        if factor_sheet is None:
            return {"ts_code": ts_code, "factors": []}
        return factor_sheet(bound.scope, ts_code)

    def record_decision(
        ts_code: str,
        stance: Stance,
        conviction: int,
        thesis: str,
        risks: list[str] | None = None,
        kb_claims: list[KbClaim] | None = None,
        factor_citations: list[FactorCitation] | None = None,
    ) -> dict:
        """Record a research judgment on an assigned candidate, with confidence from 0 to 100.

        Optionally attach factor_citations referencing host-computed factor_id/factor_version
        and observed_value from factor_sheet; fabricated values are rejected by the host.
        """
        if factor_citations is not None:
            return save_decision(
                bound,
                ts_code,
                stance,
                conviction,
                thesis,
                risks or [],
                kb_claims or [],
                factor_citations,
            )
        return save_decision(
            bound, ts_code, stance, conviction, thesis, risks or [], kb_claims or []
        )

    def batch_record_decisions(items: list[dict]) -> dict:
        """Record several assigned judgments independently in input order.

        Each item uses record_decision inputs: ts_code, stance, conviction, thesis,
        and optional risks, kb_claims, factor_citations.
        """
        return bound.record_batch(items, _DecisionItem, record_decision)

    def carry_forward_decision(ts_code: str, prior_event_id: str) -> dict:
        """Reuse an eligible neutral/bearish judgment and record a checked observe audit."""
        return carry_forward(bound, ts_code, prior_event_id)

    def batch_carry_forward(items: list[dict]) -> dict:
        """Carry forward eligible items independently. Each takes ts_code and prior_event_id."""
        return bound.record_batch(items, _CarryForwardItem, carry_forward_decision)

    def watch(
        ts_code: str,
        watching: bool,
        reason: str,
        idempotency_key: str,
        source_refs: list[str] | None = None,
    ) -> ResearchEvent:
        """Add or remove a symbol from your watchlist with a reason and optional source refs."""
        _ensure_allowed(ts_code)
        return bound.watch(
            ts_code,
            watching,
            reason=reason,
            source_refs=source_refs or (),
            idempotency_key=idempotency_key,
        )

    def review_thesis(ts_code: str, review: ThesisReview, idempotency_key: str) -> ResearchEvent:
        """Append a structured update to your investment thesis."""
        _ensure_allowed(ts_code)
        return bound.review_thesis(ts_code, review, idempotency_key=idempotency_key)

    def save_assessment(
        ts_code: str,
        assessment: InvestorAssessment,
        idempotency_key: str,
        source_refs: list[str] | None = None,
        supersedes_id: str | None = None,
    ) -> ResearchEvent:
        """Save a sourced qualitative assessment of ability circle or moat.

        source_refs must be existing evidence:/run:/event:/decision: references,
        never raw table:field names.
        """
        _ensure_allowed(ts_code)
        return bound.save_assessment(
            ts_code,
            assessment,
            source_refs=source_refs or (),
            idempotency_key=idempotency_key,
            supersedes_id=supersedes_id,
        )

    def save_plan(
        ts_code: str,
        run_ref: str,
        observation_conditions: list[str],
        invalidation_conditions: list[str],
        idempotency_key: str,
        supersedes_id: str | None = None,
    ) -> ResearchEvent:
        """Append a conditional plan with both observation and invalidation conditions.

        run_ref must be the exact run_ref returned by assigned_research.
        """
        _ensure_allowed(ts_code)
        return bound.save_plan(
            ts_code,
            run_ref=run_ref,
            observation_conditions=observation_conditions,
            invalidation_conditions=invalidation_conditions,
            idempotency_key=idempotency_key,
            supersedes_id=supersedes_id,
        )

    tools = [
        state,
        history,
        assigned_research,
        read_factor_sheet,
        record_decision,
        batch_record_decisions,
        append_note,
        watch,
        review_thesis,
        save_assessment,
        save_plan,
        update_plan_status,
        check_action,
        record_action,
        batch_record_actions,
        respond_review,
    ]
    if carry_forward is not None:
        tools.extend((carry_forward_decision, batch_carry_forward))
    return tools
