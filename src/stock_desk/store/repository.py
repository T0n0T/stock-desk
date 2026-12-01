"""Host repository for immutable investor records and trusted evidence imports.

This object is a host capability, not part of an investor's tool collection.
The host alone imports numeric facts and chooses historical source availability.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from typing import Literal

from pydantic import Field, model_serializer, model_validator

from stock_desk.contracts import RunReport, SourceObservation
from stock_desk.investor.models import (
    AccountContext,
    ActionAudit,
    EvidenceFact,
    Frozen,
    Identifier,
    InvestorScope,
    MoatAssessment,
    PolicyContext,
    ResearchEvent,
    Text,
)
from stock_desk.ledger.service import PaperLedger
from stock_desk.policy.evidence import context_from_run
from stock_desk.policy.rules import canonical_hash
from stock_desk.router.models import DailyPlan, InvestorDefinition
from stock_desk.store.schema import TABLES
from stock_desk.store.sqlite import StateStore


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def scope_key(scope: InvestorScope) -> tuple[str, str, str]:
    return scope.investor, scope.account_id, scope.strategy_version


def record_id(kind: str, scope: InvestorScope, key: str) -> str:
    if not isinstance(key, str) or not key.strip() or len(key) > 256:
        raise ValueError("idempotency_key must be nonempty and at most 256 characters")
    return f"{kind}-{canonical_hash([scope, key])[:40]}"


class EvidencePackage(Frozen):
    package_id: Identifier
    scope: InvestorScope
    ts_code: Text
    context: PolicyContext
    source_refs: tuple[Text, ...] = Field(min_length=1)
    source_observations: tuple[SourceObservation, ...] = ()
    business_date: dt.date
    available_on: dt.date
    recorded_at: dt.datetime
    content_hash: Identifier
    purpose: Literal["source", "action_input"] = "source"

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        payload = handler(self)
        if not self.source_observations:
            payload.pop("source_observations", None)
        return payload

    @model_validator(mode="after")
    def consistent(self):
        if self.context.scope != self.scope or self.context.as_of != self.business_date:
            raise ValueError("evidence context identity/date mismatch")
        if self.available_on < self.business_date:
            raise ValueError("evidence availability precedes business date")
        return self


class InvestorAssessment(Frozen):
    """Investor judgments only. Scores are qualitative, never financial facts."""

    ability_circle_understood: bool | None = Field(default=None, strict=True)
    ability_circle_explanation: Text | None = None
    moat: MoatAssessment | None = None

    @model_validator(mode="after")
    def meaningful(self):
        if (self.ability_circle_understood is None) != (self.ability_circle_explanation is None):
            raise ValueError("ability-circle judgment needs both boolean and explanation")
        if self.ability_circle_understood is None and self.moat is None:
            raise ValueError("assessment is empty")
        return self

    def facts(self, event: ResearchEvent) -> tuple[EvidenceFact, ...]:
        values = {}
        if self.ability_circle_understood is not None:
            values.update(
                ability_circle_understood=self.ability_circle_understood,
                ability_circle_explanation=self.ability_circle_explanation,
            )
        if self.moat is not None:
            values["moat_dimensions"] = self.moat.model_dump(mode="python")["dimensions"]
        return tuple(
            EvidenceFact(
                field=field,
                value=value,
                source_ref=f"event:{event.event_id}",
                trade_date=event.business_date,
                available_on=event.available_on,
                source_hash=canonical_hash(event),
            )
            for field, value in values.items()
        )


def _merge_accounts(sources: list[AccountContext], *, paused: bool) -> AccountContext:
    """Check original dated views before selecting one coherent freshest view.

    AccountContext has a single date, so merging old cash with current holdings
    would misdate at least one field. Only complementary fields from the same
    date can be combined; absent fields in the freshest view remain unknown.
    """
    by_date: dict[dt.date, AccountContext] = {}
    for source in sources:
        if (
            not source.source_refs
            or source.as_of is None
            or not (source.cash_known or source.position_known or source.nav_known)
        ):
            continue
        current = by_date.get(source.as_of, AccountContext(as_of=source.as_of, paused=paused))
        updates = {"paused": paused}
        for known, value in (("cash_known", "cash"), ("position_known", "has_position")):
            if not getattr(source, known):
                continue
            if getattr(current, known) and getattr(current, value) != getattr(source, value):
                raise ValueError(f"conflicting account evidence: {value}")
            updates.update({known: True, value: getattr(source, value)})
        updates.update(
            source_refs=tuple(sorted(set(current.source_refs + source.source_refs))),
            nav_known=current.nav_known or source.nav_known,
        )
        by_date[source.as_of] = current.model_copy(update=updates)
    return by_date[max(by_date)] if by_date else AccountContext(paused=paused)


class InvestorRepository:
    def __init__(self, store: StateStore):
        self.store = store

    @property
    def available(self) -> bool:
        names = {
            row[0]
            for row in self.store.con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        return set(TABLES) <= names

    def existing(self, table, scope, key, request):
        """Compare caller payload only, excluding service timestamps and IDs."""
        if table not in TABLES:
            raise ValueError("invalid record table")
        if not self.available:
            return None
        row = self.store.con.execute(
            f"SELECT request_hash,payload FROM {table} "
            "WHERE investor=? AND account=? AND version=? AND idempotency_key=?",
            (*scope_key(scope), key),
        ).fetchone()
        if row and row[0] != canonical_hash(request):
            raise ValueError("idempotency conflict")
        return row[1] if row else None

    def _insert(self, table, record, key, request):
        if not self.available:
            raise ValueError("investor tools unavailable: no state database")
        if table == "action_audits":
            identifier, scope, stock = (
                record.action.action_id,
                record.action.scope,
                record.action.ts_code,
            )
            business, available = record.action.as_of, record.recorded_at.date()
        else:
            identifier = record.event_id if table == "research_events" else record.package_id
            scope, stock = record.scope, record.ts_code
            business, available = record.business_date, record.available_on
        self.store.con.execute(
            f"INSERT INTO {table} VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                identifier,
                *scope_key(scope),
                stock,
                str(business),
                str(available),
                key,
                canonical_hash(request),
                record.model_dump_json(),
            ),
        )

    def _rows(self, table, scope, as_of, stock=None):
        if not self.available:
            return []
        sql = f"SELECT payload FROM {table} WHERE investor=? AND account=? AND version=? "
        args = [*scope_key(scope), str(as_of), str(as_of)]
        sql += "AND business_date<=? AND available_on<=? "
        if stock is not None:
            sql += "AND stock=? "
            args.append(stock)
        return [
            row[0] for row in self.store.con.execute(sql + "ORDER BY business_date,rowid", args)
        ]

    def events(self, scope, as_of, ts_code=None, *, current=False) -> list[ResearchEvent]:
        events = [
            ResearchEvent.model_validate_json(row)
            for row in self._rows("research_events", scope, as_of, ts_code)
        ]
        if current:
            replaced = {event.supersedes_id for event in events}
            events = [event for event in events if event.event_id not in replaced]
        return events

    def actions(self, scope, as_of, ts_code=None, *, current=False) -> list[ActionAudit]:
        actions = [
            ActionAudit.model_validate_json(row)
            for row in self._rows("action_audits", scope, as_of, ts_code)
        ]
        if current:
            replaced = {audit.supersedes_action_id for audit in actions}
            actions = [audit for audit in actions if audit.action.action_id not in replaced]
        return actions

    def packages(self, scope, as_of, ts_code=None) -> list[EvidencePackage]:
        packages = [
            EvidencePackage.model_validate_json(row)
            for row in self._rows("evidence_packages", scope, as_of, ts_code)
        ]
        # Archived resolved inputs must never become active source facts.
        return [package for package in packages if package.purpose == "source"]

    def audit_context(self, scope, action_id, as_of) -> PolicyContext:
        """Read the exact immutable input of a visible audit, independent of live state.

        The deterministic sidecar alias is ``action-input:<action_id>``. It is
        intentionally excluded from packages()/reference(), so a later action
        cannot treat an archived account view as a fresh source package.
        """
        audits = [
            audit for audit in self.actions(scope, as_of) if audit.action.action_id == action_id
        ]
        if len(audits) != 1:
            raise ValueError("audit is not visible in this scope")
        audit = audits[0]
        packages = [
            EvidencePackage.model_validate_json(row)
            for row in self._rows("evidence_packages", scope, as_of, audit.action.ts_code)
        ]
        matches = [
            package
            for package in packages
            if package.purpose == "action_input"
            and package.source_refs == (f"action-input:{action_id}",)
        ]
        if len(matches) != 1:
            raise ValueError("archived audit input is unavailable")
        return matches[0].context

    def reference(self, ref, scope, stock, as_of):
        """Resolve exact same-scope, same-stock, business-and-availability-visible refs."""
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError("empty reference")
        if ":" not in ref:
            raise ValueError(
                f"reference needs a prefix such as event:/action:/evidence:/run:/decision/: {ref}"
            )
        prefix, _, identifier = ref.partition(":")
        if prefix in {"event", "plan"}:
            matches = [
                e
                for e in self.events(scope, as_of, stock)
                if e.event_id == identifier and (prefix != "plan" or e.kind == "plan")
            ]
        elif prefix == "action":
            matches = [
                a for a in self.actions(scope, as_of, stock) if a.action.action_id == identifier
            ]
        else:
            matches = [
                p
                for p in self.packages(scope, as_of, stock)
                if ref == f"evidence:{p.package_id}" or ref in p.source_refs
            ]
        if len(matches) != 1:
            raise ValueError(f"reference not uniquely visible in this scope/stock: {ref}")
        return matches[0]

    def validate_refs(self, refs, scope, stock, as_of, *, strict=False):
        for ref in refs:
            if strict or ref.partition(":")[0] in {
                "event",
                "plan",
                "action",
                "evidence",
                "run",
                "decision",
            }:
                self.reference(ref, scope, stock, as_of)

    def append_event(self, event: ResearchEvent, *, idempotency_key, request, dry_run=False):
        """Host append primitive; investor input validation lives in InvestorTools."""
        old = self.existing("research_events", event.scope, idempotency_key, request)
        if old:
            return ResearchEvent.model_validate_json(old)
        self.validate_refs(event.source_refs, event.scope, event.ts_code, event.business_date)
        if event.supersedes_id:
            previous = self.reference(
                f"event:{event.supersedes_id}", event.scope, event.ts_code, event.business_date
            )
            if previous.kind != event.kind:
                raise ValueError("supersession must retain event type")
            if previous.event_id not in {
                e.event_id
                for e in self.events(event.scope, event.business_date, event.ts_code, current=True)
            }:
                raise ValueError("event already superseded")
        if not dry_run:
            self._insert("research_events", event, idempotency_key, request)
        return event

    def import_evidence(
        self,
        context: PolicyContext,
        ts_code: str,
        *,
        source_refs,
        idempotency_key: str,
        source_observations: tuple[SourceObservation, ...] = (),
        available_on=None,
        clock: Callable[[], dt.datetime] = utc_now,
        dry_run=False,
    ) -> EvidencePackage:
        """Trusted host API. No caller-provided package IDs or content hashes."""
        context = PolicyContext.model_validate(context.model_dump(mode="python"))
        # Reuse the security code validator without constructing an investor action.
        ResearchEvent.valid_code(ts_code)
        dates = [
            context.as_of,
            *(
                value
                for f in (*context.facts, *context.assessments)
                for value in (f.available_on, f.trade_date)
                if value is not None
            ),
        ]
        availability = max(dates) if available_on is None else available_on
        if availability < max(dates):
            raise ValueError("package availability precedes contained evidence")
        if context.account.as_of and context.account.as_of > availability:
            raise ValueError("account view is from the future")
        observations = tuple(source_observations)
        request = {
            "context": context,
            "ts_code": ts_code,
            "source_refs": tuple(source_refs),
            "available_on": availability,
        }
        if observations:
            request["source_observations"] = observations
        with self.store.transaction(write=not dry_run):
            old = self.existing("evidence_packages", context.scope, idempotency_key, request)
            if old:
                return EvidencePackage.model_validate_json(old)
            package = EvidencePackage(
                package_id=record_id("evidence", context.scope, idempotency_key),
                scope=context.scope,
                ts_code=ts_code,
                context=context,
                source_refs=tuple(source_refs),
                source_observations=observations,
                business_date=context.as_of,
                available_on=availability,
                recorded_at=clock(),
                content_hash=canonical_hash(request),
            )
            if not dry_run:
                self._insert("evidence_packages", package, idempotency_key, request)
            return package

    def import_run(
        self, report: RunReport, scope: InvestorScope, ts_code: str, *, clock=utc_now, dry_run=False
    ) -> EvidencePackage:
        context = context_from_run(report, scope, ts_code)
        # Empty fact sets still need the report's actual publication timestamp.
        dates = [dt.datetime.fromisoformat(report.started_at).date()]
        if report.finished_at:
            dates.append(dt.datetime.fromisoformat(report.finished_at).date())
        dates.extend(f.available_on for f in context.facts if f.available_on)
        return self.import_evidence(
            context,
            ts_code,
            source_refs=(
                f"run:{report.run_id}",
                f"decision:{report.run_id}:{scope.investor}:{ts_code}",
            ),
            idempotency_key=f"run:{report.run_id}:{ts_code}",
            available_on=max(dates),
            clock=clock,
            dry_run=dry_run,
        )

    def account_context(self, definition, as_of, ts_code=None):
        scope = InvestorScope(
            investor=definition.investor,
            account_id=definition.account_id,
            strategy_version=definition.strategy_version,
        )
        ledger = PaperLedger(self.store).state(scope, as_of)
        if ledger is not None:
            return AccountContext(
                as_of=as_of,
                source_refs=ledger.source_refs,
                paused=definition.paused,
                cash_known=True,
                cash=float(ledger.cash),
                position_known=True,
                has_position=any(
                    ts_code is None or pos.ts_code == ts_code for pos in ledger.positions
                ),
                nav_known=ledger.unit_nav is not None,
                equity=float(ledger.equity) if ledger.equity is not None else None,
                positions=ledger.positions,
            )
        snapshots = self.store.snapshots(definition, as_of)
        latest = snapshots[-1] if snapshots else None
        if latest is None:
            return AccountContext(paused=definition.paused)
        return AccountContext(
            as_of=latest.trade_date,
            source_refs=(latest.source_ref,),
            paused=definition.paused,
            cash_known=True,
            cash=latest.cash,
            nav_known=True,
        )

    def resolve_context(
        self, scope, ts_code, as_of, source_refs, *, definition: InvestorDefinition, assessments=()
    ) -> PolicyContext:
        if scope_key(scope) != (
            definition.investor,
            definition.account_id,
            definition.strategy_version,
        ):
            raise ValueError("definition scope mismatch")
        packages, plans, assessment_events = {}, {}, {}
        for ref in source_refs:
            record = self.reference(ref, scope, ts_code, as_of)
            if isinstance(record, EvidencePackage):
                packages[record.package_id] = record
            elif isinstance(record, ResearchEvent) and record.kind == "plan":
                plans[record.event_id] = record
            elif isinstance(record, ResearchEvent) and record.kind == "assessment":
                assessment_events[record.event_id] = record
        if len(plans) > 1:
            raise ValueError("multiple plan references are ambiguous")
        facts, judgments = {}, {}
        authoritative = self.account_context(definition, as_of, ts_code)
        account_sources = [authoritative]
        for package in packages.values():
            for fact in package.context.facts:
                if fact.field in facts and facts[fact.field] != fact:
                    raise ValueError(f"conflicting evidence field: {fact.field}")
                facts[fact.field] = fact
            for fact in package.context.assessments:
                if fact.field in judgments and judgments[fact.field] != fact:
                    raise ValueError(f"conflicting assessment field: {fact.field}")
                judgments[fact.field] = fact
            account_sources.append(package.context.account)
        account = (
            authoritative
            if authoritative.positions is not None
            else _merge_accounts(account_sources, paused=definition.paused)
        )

        def merge_assessment(assessment):
            if assessment.field in facts:
                raise ValueError(f"conflicting assessment field: {assessment.field}")
            existing = judgments.get(assessment.field)
            if existing is not None and existing != assessment:
                raise ValueError(f"conflicting assessment field: {assessment.field}")
            judgments[assessment.field] = assessment

        for event in assessment_events.values():
            for assessment in InvestorAssessment.model_validate_json(event.body).facts(event):
                merge_assessment(assessment)
        for assessment in assessments:
            merge_assessment(assessment)
        observation, invalidation = (), ()
        if plans:
            plan = DailyPlan.model_validate_json(next(iter(plans.values())).body)
            observation, invalidation = plan.observation_conditions, plan.invalidation_conditions
        return PolicyContext(
            scope=scope,
            as_of=as_of,
            facts=tuple(facts.values()),
            assessments=tuple(judgments.values()),
            account=account,
            plan_observation=observation,
            plan_invalidation=invalidation,
        )

    def append_action(
        self, audit, *, context: PolicyContext, idempotency_key, request, dry_run=False
    ):
        """Atomically archive the resolved context and append the recomputed audit."""
        with self.store.transaction(write=not dry_run):
            old = self.existing("action_audits", audit.action.scope, idempotency_key, request)
            if old:
                return ActionAudit.model_validate_json(old)
            if context.scope != audit.action.scope or context.as_of != audit.action.as_of:
                raise ValueError("audit context scope/date mismatch")
            alias = f"action-input:{audit.action.action_id}"
            archived_input = {"action_id": audit.action.action_id, "context": context}
            package = EvidencePackage(
                package_id=record_id("evidence", audit.action.scope, alias),
                scope=audit.action.scope,
                ts_code=audit.action.ts_code,
                context=context,
                source_refs=(alias,),
                business_date=audit.action.as_of,
                available_on=audit.recorded_at.date(),
                recorded_at=audit.recorded_at,
                content_hash=canonical_hash(archived_input),
                purpose="action_input",
            )
            if not dry_run:
                self._insert("evidence_packages", package, alias, archived_input)
                self._insert("action_audits", audit, idempotency_key, request)
            return audit
