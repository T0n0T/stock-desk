"""Host sequencing and durable output for the Deep Agents workflow."""

import datetime as dt
import inspect
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

from duckdb import BinderException as DuckDBBinderException
from duckdb import CatalogException as DuckDBCatalogException
from duckdb import Error as DuckDBError
from langgraph.errors import GraphRecursionError
from openai import OpenAIError

from stock_desk.broker.models import MarketBar, TimeInForce
from stock_desk.broker.service import PaperBroker
from stock_desk.broker.store import BrokerStore
from stock_desk.contracts import (
    DEFAULT_MAX_MODEL_CALLS,
    Budget,
    Decision,
    JobKind,
    JobStatus,
    RunReport,
)
from stock_desk.evolution.models import AttemptStats, EvolutionAdvisory, evolution_id
from stock_desk.evolution.probation import ProbationTracker
from stock_desk.evolution.splits import EvolutionSplit, resolve_three_way_split
from stock_desk.evolution.store import EvolutionStore
from stock_desk.factors.builtin import DEFAULT_REGISTRY
from stock_desk.factors.models import FactorBundle, FactorCitation, FactorContext
from stock_desk.harness.delta import REVIEW_FACT, DeltaEvaluator, PriorReview
from stock_desk.harness.factory import CallBudget, compile_role
from stock_desk.harness.model import resolve_model
from stock_desk.investor.models import (
    EvidenceFact,
    InvestorScope,
    PlanStatusUpdate,
    PolicyContext,
    ResearchEvent,
)
from stock_desk.ledger.service import PaperLedger
from stock_desk.policy.evidence import context_from_decision, facts_from_evidence
from stock_desk.research import stock_cache
from stock_desk.research.overnight import OvernightBrief, OvernightCollector
from stock_desk.research.pools import (
    quality_screen_pool,
    yangjia_emotion_pool,
    zuoshou_rebound_pool,
)
from stock_desk.roles.loader import load_roles
from stock_desk.router.models import RouterReport
from stock_desk.router.summary import build_report
from stock_desk.store.repository import InvestorRepository
from stock_desk.store.sqlite import DEFAULT_DB, StateStore
from stock_desk.tools.evolution_tools import EvolutionToolSession, evolution_tools
from stock_desk.tools.investor_tools import InvestorTools, investor_tools
from stock_desk.tools.research_tools import ResearchData, research_tools
from stock_desk.tools.router_tools import router_tools

_PHASE_ERRORS = (
    ValueError,
    RuntimeError,
    OSError,
    OpenAIError,
    sqlite3.Error,
    DuckDBError,
    GraphRecursionError,
)


def market_now() -> dt.datetime:
    return dt.datetime.now(ZoneInfo("Asia/Shanghai"))


def _positive_price(value: float | str | None) -> Decimal | None:
    if value is None:
        return None
    try:
        price = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return price if price.is_finite() and price > 0 else None


@contextmanager
def _workspace(
    path: Path,
    *,
    dry_run: bool,
    temporary_replay: bool,
    as_of: dt.date | None = None,
):
    if not dry_run:
        with StateStore(path, threaded=True, temporary_replay=temporary_replay) as store:
            yield store
        return
    with (
        TemporaryDirectory(prefix="stock-desk-preview-") as folder,
        StateStore(Path(folder) / "state.sqlite3", threaded=True, temporary_replay=True) as store,
    ):
        if path.exists():
            with StateStore(path, read_only=True) as source:
                if as_of is not None:
                    source.copy_as_of(store, as_of)
                else:
                    source.con.backup(store.con)
        yield store


@contextmanager
def _broker_workspace(path: Path | None, *, dry_run: bool):
    if path is None:
        yield None
        return
    if not dry_run:
        with BrokerStore(path, threaded=True) as store:
            yield store
        return
    with (
        TemporaryDirectory(prefix="stock-desk-broker-preview-") as folder,
        BrokerStore(Path(folder) / "broker.sqlite3", threaded=True) as store,
    ):
        if path.exists():
            with BrokerStore(path, read_only=True) as source:
                source.con.backup(store.con)
        yield store


@contextmanager
def _evolution_workspace(
    path: Path | None,
    *,
    dry_run: bool,
    temporary_replay: bool = False,
    as_of: dt.date | None = None,
):
    if path is None:
        yield None
        return
    if not dry_run:
        with EvolutionStore(path, threaded=True, temporary_replay=temporary_replay) as store:
            yield store
        return
    with (
        TemporaryDirectory(prefix="stock-desk-evolution-preview-") as folder,
        EvolutionStore(
            Path(folder) / "evolution.sqlite3",
            threaded=True,
            temporary_replay=True,
        ) as store,
    ):
        if path.exists():
            with EvolutionStore(path, read_only=True) as source:
                if as_of is not None:
                    source.copy_as_of(store, as_of)
                else:
                    source.con.backup(store.con)
        yield store


def _pool_universe_for_window(
    con,
    pool_name: str | None,
    dates: Sequence[dt.date],
) -> tuple[str, ...]:
    raw_pool_fn = {
        "quality_screen": quality_screen_pool,
        "yangjia_emotion_pool": yangjia_emotion_pool,
        "zuoshou_rebound_pool": zuoshou_rebound_pool,
    }.get(pool_name or "")
    if raw_pool_fn is None:
        return ()
    supports_pit = "point_in_time" in inspect.signature(raw_pool_fn).parameters
    codes: dict[str, None] = {}
    for day in dates:
        try:
            frame = (
                raw_pool_fn(con, day, top_n=10, point_in_time=True)
                if supports_pit
                else raw_pool_fn(con, day, top_n=10)
            )
        except (DuckDBCatalogException, DuckDBBinderException):
            return ()
        except DuckDBError as exc:
            raise RuntimeError(f"pool {pool_name} failed on {day.isoformat()}: {exc}") from exc
        if "ts_code" not in frame.columns:
            continue
        for raw in frame["ts_code"].to_list():
            code = str(raw or "").strip()
            if code and code not in codes:
                codes[code] = None
    return tuple(codes)


class _Run:
    def __init__(
        self,
        model,
        roles,
        definitions,
        store,
        data,
        as_of,
        clock,
        max_calls,
        dry_run,
        *,
        broker_store: BrokerStore | None = None,
        evolution_store: EvolutionStore | None = None,
        parallel_investors: bool = True,
        max_workers: int = 3,
        delta_cache: bool = True,
    ):
        self.model, self.roles, self.definitions, self.store = model, roles, definitions, store
        self.data, self.as_of, self.clock = data, as_of, clock
        self.dry_run = dry_run
        self.evolution_store = evolution_store
        self.parallel_investors = parallel_investors
        self.max_workers = max_workers
        self.delta_cache = delta_cache
        self.delta_evaluator = DeltaEvaluator()
        self.budget = CallBudget(max_calls, RLock())
        self._state_lock = RLock()
        self.repository = InvestorRepository(store)
        self.run_id = f"harness-{uuid4().hex}"
        self.started = self.clock().isoformat()
        self.briefs, self.decisions, self.assigned = {}, {}, {}
        self.follow_up_owners: dict[str, set[InvestorScope]] = {}
        self.follow_up_meta: dict[str, dict] = {}
        self.factor_bundles: dict[tuple[InvestorScope, str], FactorBundle] = {}
        self.research_complete: dict[InvestorScope, bool] = {}
        self.errors = []
        self.investors = {
            definition.investor: InvestorTools(
                definition,
                as_of,
                store,
                clock=clock,
                broker_store=broker_store,
                evolution_store=evolution_store,
            )
            for definition in definitions
        }

    def _collect_follow_up_targets(self) -> dict[str, dict]:
        """Collect per-investor open positions, working orders, watchlist and active plans."""
        owners: dict[str, set[InvestorScope]] = {}
        meta: dict[str, dict] = {}
        for name, bound in self.investors.items():
            state = bound.state()
            reasons_by_code: dict[str, set[str]] = {}
            if state.account.positions:
                for pos in state.account.positions:
                    reasons_by_code.setdefault(pos.ts_code, set()).add("position")
            if state.broker is not None:
                for pos in state.broker.positions:
                    reasons_by_code.setdefault(pos.ts_code, set()).add("position")
                for order in state.broker.working_orders:
                    reasons_by_code.setdefault(order.ts_code, set()).add("working_order")
            for code in state.watchlist:
                reasons_by_code.setdefault(code, set()).add("watchlist")
            for plan in state.active_plans:
                reasons_by_code.setdefault(plan.ts_code, set()).add("active_plan")
            for code, reasons in reasons_by_code.items():
                owners.setdefault(code, set()).add(bound.scope)
                entry = meta.setdefault(code, {"investors": [], "reasons": []})
                if name not in entry["investors"]:
                    entry["investors"].append(name)
                for reason in sorted(reasons):
                    if reason not in entry["reasons"]:
                        entry["reasons"].append(reason)
        self.follow_up_owners = owners
        self.follow_up_meta = {
            code: {
                "investors": sorted(info["investors"]),
                "reasons": sorted(info["reasons"]),
            }
            for code, info in sorted(meta.items())
        }
        return self.follow_up_meta

    def _save_analysis(self, brief, matching, extra_facts):
        ResearchEvent.valid_code(brief.ts_code)
        run_ref = f"run:{self.run_id}"
        assigned = {}
        follow_up_scopes = self.follow_up_owners.get(brief.ts_code, set())
        with self.store.transaction():
            self.store.save_brief(self.run_id, brief, self.clock().date())
            for name, bound in self.investors.items():
                pool = self.roles[name].pool
                in_pool = pool in matching
                is_owner = bound.scope in follow_up_scopes
                if not in_pool and not is_owner:
                    continue
                if in_pool:
                    _, pool_facts, hits = matching[pool]
                else:
                    follow_up_fn = getattr(self.data, "follow_up_evidence", None)
                    pool_facts = follow_up_fn(pool, brief.ts_code) if callable(follow_up_fn) else ()
                    hits = ()
                evidence = tuple(dict.fromkeys((*pool_facts, *extra_facts)))
                context = PolicyContext(
                    scope=bound.scope,
                    as_of=self.as_of,
                    facts=facts_from_evidence(evidence, trusted_feed=True),
                )
                package = self.repository.import_evidence(
                    context,
                    brief.ts_code,
                    source_refs=(run_ref,),
                    idempotency_key=f"brief:{self.run_id}:{brief.ts_code}",
                    source_observations=brief.source_observations,
                    clock=self.clock,
                    available_on=self.clock().date(),
                )
                scoped_brief = brief.model_copy(update={"db_evidence": evidence})
                assigned[bound.scope] = (scoped_brief, hits, package.package_id)
        self.briefs[brief.ts_code] = brief
        for scope, item in assigned.items():
            self.assigned.setdefault(scope, {})[brief.ts_code] = item
        return {"ts_code": brief.ts_code, "run_ref": run_ref}

    def _factor_bundle_for(self, scope: InvestorScope, code: str) -> FactorBundle | None:
        with self._state_lock:
            key = (scope, code)
            if key in self.factor_bundles:
                return self.factor_bundles[key]
            assigned = self.assigned.get(scope, {}).get(code)
            if assigned is None:
                return None
            brief, _, _ = assigned
            role = self.roles.get(scope.investor)
            bindings = role.factors if role else ()
            if not bindings:
                return None
            ctx = FactorContext(evidence=brief.db_evidence)
            bundle = DEFAULT_REGISTRY.compute_bundle(bindings, ctx, code, self.as_of)
            self.factor_bundles[key] = bundle
            return bundle

    def _factor_sheet_for(self, scope: InvestorScope, code: str) -> dict:
        available = self.assigned.get(scope, {})
        if code not in available:
            raise ValueError(
                "security has no research assigned to this investor; assigned: "
                + (", ".join(sorted(available)) or "none")
            )
        bundle = self._factor_bundle_for(scope, code)
        if bundle is None:
            return {"ts_code": code, "as_of": self.as_of.isoformat(), "factors": []}
        obs_by_key = {(o.factor_id, o.factor_version): o for o in bundle.observations}
        rows = []
        for binding in bundle.bindings:
            obs = obs_by_key.get((binding.factor_id, binding.factor_version))
            spec = DEFAULT_REGISTRY.get(binding.factor_id, binding.factor_version).spec
            rows.append(
                {
                    "factor_id": binding.factor_id,
                    "factor_version": binding.factor_version,
                    "name": spec.name,
                    "category": spec.category,
                    "role": binding.role,
                    "interpretation": binding.interpretation,
                    "unit": spec.unit,
                    "value": obs.value if obs else None,
                    "label": obs.label if obs else None,
                    "display_value": obs.display_value if obs else None,
                    "status": obs.status if obs else "missing",
                    "available_on": obs.available_on.isoformat() if obs else self.as_of.isoformat(),
                    "source_refs": list(obs.source_refs) if obs else [],
                    "inputs_hash": obs.inputs_hash if obs else "",
                }
            )
        return {
            "ts_code": code,
            "as_of": self.as_of.isoformat(),
            "investor": scope.investor,
            "strategy_version": scope.strategy_version,
            "factors": rows,
        }

    def _allowed_codes_for(self, scope: InvestorScope) -> set[str]:
        allowed = set(self.assigned.get(scope, {}))
        bound = self.investors.get(scope.investor)
        if bound is not None and bound.scope == scope:
            state = bound.state()
            allowed.update(state.watchlist)
            allowed.update(plan.ts_code for plan in state.active_plans)
            if state.account.positions:
                allowed.update(pos.ts_code for pos in state.account.positions)
            if state.broker is not None:
                allowed.update(pos.ts_code for pos in state.broker.positions)
                allowed.update(order.ts_code for order in state.broker.working_orders)
        return allowed

    def _research_for(self, scope: InvestorScope) -> dict:
        assigned = self.assigned.get(scope, {})
        if not assigned:
            return {}
        exposed = self._exposed_codes(self.investors[scope.investor])
        result = {}
        for code, (brief, hits, package_id) in assigned.items():
            result[code] = {
                "brief": brief.model_dump(mode="json"),
                "filter_hits": [hit.model_dump(mode="json") for hit in hits],
                "run_ref": f"run:{self.run_id}",
                "package": f"evidence:{package_id}",
                "delta": self._delta_for(scope, code, code in exposed).as_dict(),
                "factor_sheet": self._factor_sheet_for(scope, code),
                "source_observations": [
                    obs.model_dump(mode="json") for obs in brief.source_observations
                ],
                "evidence_sources": [src.model_dump(mode="json") for src in brief.evidence_sources],
            }
        return result

    @staticmethod
    def _exposed_codes(bound):
        state = bound.state()
        exposed = set()
        exposed.update(pos.ts_code for pos in (state.account.positions or ()))
        exposed.update(plan.ts_code for plan in state.active_plans)
        if state.broker is not None:
            exposed.update(pos.ts_code for pos in state.broker.positions)
            exposed.update(order.ts_code for order in state.broker.working_orders)
        return exposed

    def _delta_for(self, scope, code, exposed):
        brief, hits, _ = self.assigned[scope][code]
        prior = latest_full = None
        events = self.repository.events(scope, self.as_of, code, current=True)
        metadata = {
            ref: fact.value
            for package in self.repository.packages(scope, self.as_of, code)
            if package.business_date < self.as_of
            for fact in package.context.facts
            if fact.field == REVIEW_FACT
            for ref in package.source_refs
        }
        for event in reversed(events):
            if event.kind != "decision" or event.business_date >= self.as_of:
                continue
            decision = Decision.model_validate_json(event.body)
            if decision.trade_date != event.business_date or not decision.llm_called:
                continue
            review = {}
            for ref in event.source_refs:
                if ref.startswith("run:"):
                    review = metadata.get(f"review:decision:{ref[4:]}:{scope.investor}:{code}", {})
                    break
            previous = PriorReview(
                as_of=decision.trade_date,
                event_id=event.event_id,
                stance=decision.stance.value,
                conviction=decision.conviction,
                thesis=decision.thesis,
                evidence=decision.db_evidence,
                pool_member=review.get("pool_member"),
                review_mode=review.get("mode", "full"),
            )
            prior = prior or previous
            if previous.review_mode == "full":
                latest_full = previous
                break
        prior_actionable = prior is not None and any(
            audit.action.action in {"buy", "increase", "reduce", "exit"}
            and audit.action.as_of >= prior.as_of
            for audit in self.repository.actions(scope, self.as_of, code)
        )
        return self.delta_evaluator.evaluate(
            code,
            self.as_of,
            brief.db_evidence,
            prior=prior,
            latest_review=latest_full,
            exposed=exposed,
            prior_actionable=prior_actionable,
            enabled=self.delta_cache,
            pool_member=any(hit.passed for hit in hits),
        )

    def _carry_forward_decision(self, bound, code, prior_event_id):
        if not self.delta_cache:
            raise ValueError("carry-forward is disabled")
        assigned = self.assigned.get(bound.scope, {}).get(code)
        if assigned is None:
            raise ValueError("security has no research assigned to this investor")
        delta = self._delta_for(bound.scope, code, code in self._exposed_codes(bound))
        if delta.review_mode != "carry_forward":
            raise ValueError("stock is not eligible for carry-forward")
        previous = delta.prior_review
        if previous is None or previous["event_id"] != prior_event_id:
            raise ValueError("prior decision does not match the host-eligible review")
        if previous["stance"] not in {"neutral", "bearish"}:
            raise ValueError("only neutral or bearish decisions may be carried forward")

        brief, _, package_id = assigned
        decision = Decision(
            agent=bound.scope.investor,
            ts_code=code,
            trade_date=self.as_of,
            stance=previous["stance"],
            conviction=previous["conviction"],
            thesis=f"沿用 {prior_event_id} 的判断：{previous['summary_excerpt']}",
            db_evidence=brief.db_evidence,
            llm_called=False,
            degraded_reason="delta_cache: evidence unchanged",
        )
        provenance = (f"evidence:{package_id}", f"event:{prior_event_id}")
        with self.store.transaction():
            decision_ref, event = self._persist_decision(bound, decision, source_refs=provenance)
            audit = bound.record_action(
                code,
                "observe",
                "沿用时点未变化的中性/看空研究判断",
                source_refs=(
                    f"evidence:{package_id}",
                    f"event:{prior_event_id}",
                    f"event:{event.event_id}",
                ),
                idempotency_key=f"carry-forward:{self.run_id}:{code}",
            )
        with self._state_lock:
            self.decisions[bound.scope, code] = decision
        return {
            "decision_ref": decision_ref,
            "event_id": event.event_id,
            "action_id": audit.action.action_id,
            "check_status": audit.check.status,
        }

    def _persist_decision(self, bound, decision, *, review=None, source_refs=()):
        code = decision.ts_code
        scope = bound.scope
        ref = f"decision:{self.run_id}:{scope.investor}:{code}"
        context = context_from_decision(decision.model_copy(update={"db_evidence": ()}), scope)
        if assessments := bound.assessment_facts(code):
            context = context.model_copy(update={"assessments": assessments})
        with self.store.transaction():
            self.repository.import_evidence(
                context,
                code,
                source_refs=(ref,),
                idempotency_key=ref,
                available_on=self.clock().date(),
                clock=self.clock,
            )
            event = bound._event(
                code,
                "decision",
                decision.model_dump_json(),
                source_refs=(f"run:{self.run_id}", *source_refs),
                idempotency_key=ref,
            )
            if review is not None:
                review_ref = f"review:{ref}"
                marker = EvidenceFact(
                    field=REVIEW_FACT,
                    value=review,
                    source_ref=f"event:{event.event_id}",
                    trade_date=self.as_of,
                    available_on=event.available_on,
                )
                self.repository.import_evidence(
                    PolicyContext(scope=scope, as_of=self.as_of, facts=(marker,)),
                    code,
                    source_refs=(review_ref,),
                    idempotency_key=review_ref,
                    available_on=event.available_on,
                    clock=self.clock,
                )
        return ref, event

    def _save_decision(
        self,
        bound,
        code,
        stance,
        conviction,
        thesis,
        risks,
        kb_claims,
        factor_citations=(),
    ):
        available = self.assigned.get(bound.scope, {})
        assigned = available.get(code)
        if assigned is None:
            raise ValueError(
                "security has no research assigned to this investor; assigned: "
                + (", ".join(sorted(available)) or "none")
            )
        brief, hits, _ = assigned
        validated_citations: tuple[FactorCitation, ...] = tuple(
            c if isinstance(c, FactorCitation) else FactorCitation.model_validate(c)
            for c in (factor_citations or ())
        )
        uncovered_hard_gates: tuple[str, ...] = ()
        bundle = self._factor_bundle_for(bound.scope, code)
        if bundle is not None and validated_citations:
            uncovered_hard_gates = bundle.validate_citations(validated_citations)
        elif bundle is not None:
            uncovered_hard_gates = bundle.missing_hard_gates(())
        decision = Decision(
            agent=bound.scope.investor,
            ts_code=code,
            trade_date=self.as_of,
            stance=stance,
            conviction=conviction,
            thesis=thesis,
            risks=tuple(risks),
            kb_claims=tuple(kb_claims),
            db_evidence=brief.db_evidence,
            factor_citations=tuple(c.model_dump(mode="json") for c in validated_citations),
            llm_called=True,
        )
        scope = bound.scope
        with self._state_lock:
            already_recorded = (scope, code) in self.decisions
        review = None
        if not already_recorded:
            mode = self._delta_for(scope, code, code in self._exposed_codes(bound)).review_mode
            review = {
                "mode": "incremental" if mode == "incremental" else "full",
                "pool_member": any(hit.passed for hit in hits),
            }
        ref, event = self._persist_decision(bound, decision, review=review)
        with self._state_lock:
            self.decisions[scope, code] = decision
        result = {"decision_ref": ref, "event_id": event.event_id}
        if uncovered_hard_gates:
            result["uncovered_hard_gate_factors"] = list(uncovered_hard_gates)
        return result

    def report(self, *, persist=False):
        with self._state_lock:
            decisions = tuple(
                self.decisions[bound.scope, code]
                for bound in self.investors.values()
                for code in sorted(self.assigned.get(bound.scope, {}))
                if (bound.scope, code) in self.decisions
            )
        status = JobStatus.DEGRADED if self.errors else JobStatus.DONE
        run = RunReport(
            run_id=self.run_id,
            trade_date=self.as_of,
            kind=JobKind.DAILY_SIGNAL,
            started_at=self.started,
            finished_at=self.clock().isoformat(),
            status=status,
            briefs=tuple(self.briefs[code] for code in sorted(self.briefs)),
            decisions=decisions,
            budget=Budget(max_llm_calls=self.budget.limit, used_llm_calls=self.budget.used),
            errors=tuple(self.errors),
        )
        return build_report(
            run,
            self.definitions,
            self.store,
            persist=persist,
            evolution_store=self.evolution_store,
        ).model_copy(update={"preview": self.dry_run})

    def phase(self, stage, instructions, children=()):
        try:
            graph = compile_role(
                self.roles["router"],
                self.model,
                router_tools(self.report),
                self.budget,
                instruction=f"阶段 {stage}。当前业务日期 {self.as_of}。{instructions}",
                subagents=children,
            )
            result = graph.invoke(
                {"messages": [("user", f"完成 {stage} 阶段的任务。")]},
                config={"recursion_limit": 80},
            )
            return result["messages"][-1].text.strip()
        except _PHASE_ERRORS as exc:
            self.errors.append(f"{stage}: {type(exc).__name__}: {exc}")
            return None

    def child(self, name, tools, instruction):
        role = self.roles[name]
        graph = compile_role(role, self.model, tools, self.budget, instruction=instruction)
        return {"name": name, "description": role.description, "runnable": graph}

    def _run_children_parallel(self, stage, children):
        if not children:
            return

        def invoke(child):
            child["runnable"].invoke(
                {
                    "messages": [
                        ("user", f"完成 {stage} 阶段的任务。请遵循当前阶段的工具与流程说明。")
                    ]
                },
                config={"recursion_limit": 80},
            )

        with ThreadPoolExecutor(max_workers=min(len(children), self.max_workers)) as pool:
            futures = [pool.submit(invoke, child) for child in children]
            # Publish errors on the host thread in investor definition order.
            for child, future in zip(children, futures, strict=True):
                try:
                    future.result()
                except Exception as exc:  # noqa: BLE001 - isolate each investor graph failure
                    self.errors.append(f"{stage}/{child['name']}: {type(exc).__name__}: {exc}")

    def _investor_phase(self, stage, instructions, children):
        if self.parallel_investors:
            self._run_children_parallel(stage, children)
        else:
            self.phase(stage, instructions, children)

    def daily(self):
        pools = {self.roles[name].pool for name in self.investors}
        follow_up = self._collect_follow_up_targets()
        observed = {}
        follow_up_hint = (
            f"同时调用 follow_up_targets 获取存量跟踪标的 {sorted(follow_up)}，逐一补充行情/公告证据并调用 save_analysis。"
            if follow_up
            else ""
        )
        research = self.child(
            "researcher",
            research_tools(self.data, pools, self._save_analysis, observed, follow_up=follow_up),
            f"研究日 {self.as_of}。先查询所有启用候选池 {sorted(pools)}，{follow_up_hint}再对每个池的全部候选及存量跟踪标的逐一调用 save_analysis；即使结论是回避，也要保存事实、理由与证据缺口。",
        )
        research_result = self.phase(
            "research", "调用 researcher 子角色生成并保存投研摘要。", [research]
        )
        if unseen := pools - observed.keys():
            self.errors.append(f"research: missed candidate pools {', '.join(sorted(unseen))}")
        for name, bound in self.investors.items():
            pool = self.roles[name].pool
            pool_codes = set(observed.get(pool, ()))
            scope_follow_up = {
                code for code, owners in self.follow_up_owners.items() if bound.scope in owners
            }
            expected_for_scope = pool_codes | scope_follow_up
            self.research_complete[bound.scope] = (
                research_result is not None
                and pool in observed
                and expected_for_scope.issubset(self.briefs.keys())
            )
        expected_codes = {code for rows in observed.values() for code in rows} | set(follow_up)
        if not self.briefs:
            if expected_codes:
                self.errors.append("research: no analysis briefs saved")
            return
        unsaved = expected_codes - self.briefs.keys()
        if unsaved:
            self.errors.append(
                f"research: no analysis briefs saved for {', '.join(sorted(unsaved))}"
            )
        active_scopes = {
            bound.scope
            for bound in self.investors.values()
            if bound.scope in self.assigned or self._has_open_follow_up(bound)
        }
        children = [
            self.child(
                name,
                investor_tools(
                    bound,
                    self._research_for,
                    self._save_decision,
                    factor_sheet=self._factor_sheet_for,
                    allowed_codes=self._allowed_codes_for,
                    carry_forward=self._carry_forward_decision,
                ),
                f"业务日期 {self.as_of}。先调用 state 查看持仓、挂单、关注清单、active_plans 和 recent_decisions，再读取 assigned_research 与 factor_sheet。按 delta.review_mode 完整分析 full 标的，对 incremental 标的只重审 reasons 指出的变化项；仅对 carry_forward 标的可调用 carry_forward_decision 或 batch_carry_forward 并提供 prior_review.event_id。常规 observe 判断/动作可批量调用 batch_record_decisions 与 batch_record_actions。所有交易动作仍须逐项完整分析，record_action 会重新运行确定性策略检查。历史 active_plans 须按当日事实调用 update_plan_status。条件预案引用 run_ref，动作可同时引用 run_ref 和 decision_ref。只能操作 assigned_research 返回的标的或自身持仓/挂单/关注清单/未结案预案标的。",
            )
            for name, bound in self.investors.items()
            if bound.scope in active_scopes
        ]
        if not children:
            return
        self._investor_phase(
            "invest",
            "对每个投资人子角色调用 task，要求各自读取 assigned_research，按 delta.review_mode 分析并记录判断与动作审计；不要复制其他投资人的候选清单。",
            children,
        )
        missing = {
            f"{scope.investor}/{code}"
            for scope, assignments in self.assigned.items()
            for code in assignments
            if (scope, code) not in self.decisions
        }
        if missing:
            self.errors.append(f"invest: no decisions saved for {', '.join(sorted(missing))}")

    @staticmethod
    def _has_open_follow_up(bound: InvestorTools) -> bool:
        state = bound.state()
        if state.watchlist or state.active_plans or state.account.positions:
            return True
        return bool(
            state.broker is not None and (state.broker.positions or state.broker.working_orders)
        )

    @staticmethod
    def _has_premarket_exposure(bound: InvestorTools) -> bool:
        state = bound.state()
        if state.active_plans or state.account.positions:
            return True
        return bool(
            state.broker is not None and (state.broker.positions or state.broker.working_orders)
        )

    def premarket(
        self,
        *,
        broker: PaperBroker | None = None,
        overnight_brief: OvernightBrief | None = None,
        overnight_proxy: str | None = None,
    ) -> dict:
        """Pre-market review: wake investors with open plans/orders/positions and auto-cancel invalidated buy orders."""
        exposed = [
            (name, bound)
            for name, bound in self.investors.items()
            if self._has_premarket_exposure(bound)
        ]
        if not exposed:
            return {"as_of": self.as_of.isoformat(), "woken": [], "cancelled_orders": []}

        brief = overnight_brief
        if brief is None:
            brief = OvernightCollector(proxy=overnight_proxy).collect(self.as_of)
        brief_dict = brief.to_dict()

        children = [
            self.child(
                name,
                investor_tools(
                    bound,
                    None,
                    None,
                    allowed_codes=self._allowed_codes_for,
                    premarket_brief=lambda b=brief_dict: b,
                ),
                f"盘前复核（业务日期 {self.as_of}，开盘前）。先调用 state 查看持仓、broker.working_orders、active_plans，再调用 overnight_brief 获取隔夜美股/外盘行情与财联社电报。对每条 active_plans 逐一判断是否维持（update_plan_status -> confirmed）、推迟（deferred）或失效（invalidated）；若决定撤回未成交挂单，可直接调用 record_action(action='cancel', supersedes_action_id=原动作ID) 或将对应预案标为 deferred/invalidated（宿主将自动撤销关联的未成交买入/加仓挂单）。盘前 record_action 仅允许 observe、hold、cancel，且可用 update_plan_status；禁止记录 buy、increase、reduce、exit 等新交易动作，新交易订单须在盘后 daily 提交。严禁虚构盘中行情。",
            )
            for name, bound in exposed
        ]
        self._investor_phase(
            "premarket",
            "为每个有持仓、挂单或未结案预案的投资人调用 task，要求读取 overnight_brief 并复核 active_plans 与挂单。",
            children,
        )
        cancelled: list[str] = []
        if broker is not None:
            cancelled = self._apply_premarket_cancellations(broker)
        return {
            "as_of": self.as_of.isoformat(),
            "woken": [name for name, _ in exposed],
            "cancelled_orders": cancelled,
            "overnight_indices": len(brief.global_indices),
            "cls_news": len(brief.cls_news),
        }

    def _apply_premarket_cancellations(self, broker: PaperBroker) -> list[str]:
        """Host-side deterministic cancellation for premarket cancel audits or deferred/invalidated plans."""
        cancelled_ids: list[str] = []
        for bound in self.investors.values():
            working = [
                order
                for order in broker.store.orders(self.as_of, scope=bound.scope)
                if order.is_working
            ]
            if not working:
                continue
            working_by_action = {order.action_id: order for order in working}
            cancelled_actions: dict[str, str] = {}
            for audit in self.repository.actions(bound.scope, self.as_of):
                if (
                    audit.action.as_of == self.as_of
                    and audit.action.action == "cancel"
                    and audit.supersedes_action_id
                ):
                    cancelled_actions[audit.supersedes_action_id] = audit.action.reason

            deferred_or_invalidated_codes: dict[str, tuple[str, str]] = {}
            for event in self.repository.events(bound.scope, self.as_of):
                if event.kind == "plan_status" and event.business_date == self.as_of:
                    upd = PlanStatusUpdate.model_validate_json(event.body)
                    if upd.status in {"deferred", "invalidated"}:
                        deferred_or_invalidated_codes[event.ts_code] = (upd.status, upd.reason)

            for action_id, reason in cancelled_actions.items():
                order = working_by_action.get(action_id)
                if order is not None and order.order_id not in cancelled_ids:
                    broker.cancel_order(
                        order.order_id,
                        self.as_of,
                        scope=bound.scope,
                        reason=f"premarket cancel audit: {reason}",
                    )
                    cancelled_ids.append(order.order_id)

            for order in working:
                if order.order_id in cancelled_ids:
                    continue
                if order.action not in {"buy", "increase"}:
                    continue
                plan_flag = deferred_or_invalidated_codes.get(order.ts_code)
                if plan_flag is not None:
                    status, reason = plan_flag
                    broker.cancel_order(
                        order.order_id,
                        self.as_of,
                        scope=bound.scope,
                        reason=f"premarket plan {status}: {reason}",
                    )
                    cancelled_ids.append(order.order_id)
        return cancelled_ids

    def _reference_price_for(self, scope: InvestorScope, ts_code: str) -> Decimal | None:
        """Resolve a market-buy reference price from assigned evidence or host quotes."""
        assigned = self.assigned.get(scope, {}).get(ts_code)
        if assigned is not None:
            brief, _, _ = assigned
            for evidence in brief.db_evidence:
                if evidence.field == "close":
                    price = _positive_price(evidence.value)
                    if price is not None:
                        return price
        quote = getattr(self.data, "quote", None)
        if callable(quote):
            for evidence in quote(ts_code):
                if evidence.field == "close":
                    price = _positive_price(evidence.value)
                    if price is not None:
                        return price
        return None

    def submit_broker_orders(
        self,
        broker: PaperBroker,
        tif: TimeInForce,
        *,
        tacit_review_approval: bool = False,
    ):
        review_note = (
            f"tacit host approval on {self.as_of.isoformat()} "
            "(hard rules passed; soft rules subject to human objection)"
        )
        for bound in self.investors.values():
            submitted = {
                order.action_id for order in broker.store.orders(self.as_of, scope=bound.scope)
            }
            approved_audits = []
            latest_approved_by_code = {}
            for audit in self.repository.actions(bound.scope, self.as_of, current=True):
                intent = audit.action
                if intent.as_of != self.as_of or intent.action not in {
                    "buy",
                    "increase",
                    "reduce",
                    "exit",
                }:
                    continue
                approved = audit.check.status == "pass" or (
                    tacit_review_approval
                    and audit.check.status == "review_required"
                    and not any(rule.hard and rule.status != "pass" for rule in audit.check.results)
                )
                if not approved:
                    continue
                approved_audits.append(audit)
                latest_approved_by_code[intent.ts_code] = audit
            for audit in approved_audits:
                intent = audit.action
                if (
                    audit is not latest_approved_by_code[intent.ts_code]
                    or intent.action_id in submitted
                ):
                    continue
                reference_price = (
                    self._reference_price_for(bound.scope, intent.ts_code)
                    if intent.limit_price is None and intent.action in {"buy", "increase"}
                    else None
                )
                broker.submit_from_audit(
                    audit,
                    submitted_on=self.as_of,
                    tif=tif,
                    review_note=review_note if audit.check.status == "review_required" else None,
                    reference_price=reference_price,
                )

    def review(self) -> tuple[str, ...]:
        prepared = self.report(persist=True)
        pending_ids = {
            request.request_id
            for item in prepared.investors
            for request in item.requests
            if request.proposal is None
        }
        pending = {
            item.definition.investor
            for item in prepared.investors
            if any(request.proposal is None for request in item.requests)
        }
        if not pending:
            return ()
        children = [
            self.child(
                name,
                investor_tools(self.investors[name], None, None, review_only=True),
                f"业务日期 {self.as_of}。用 state 获取自身待答问题并用 respond_review 提交原因、优化候选和可重复验证计划。",
            )
            for name in sorted(pending)
        ]
        self.phase("review", "为每个可用子角色调用 task，要求回答自身待答追问。", children)
        if any(self.investors[name].state().pending_requests for name in pending):
            self.errors.append("review: pending requests remain unanswered")
        answered: list[str] = []
        for name in sorted(pending):
            for request in self.store.requests(self.investors[name].definition, self.as_of):
                if (
                    request.request_id in pending_ids
                    and request.proposal is not None
                    and request.proposal.submitted_on <= self.as_of
                ):
                    answered.append(request.request_id)
        return tuple(answered)

    def advance_probations(self):
        if self.evolution_store is None:
            return

        try:
            selected_scopes = {bound.scope for bound in self.investors.values()}
            trackable_probations = [
                probation
                for probation in self.evolution_store.list_probations(as_of=self.as_of)
                if probation.started_on < self.as_of
                and probation.scope in selected_scopes
                and self.evolution_store.latest_probation_status(
                    probation.probation_id, as_of=self.as_of
                )
                in {"observing", "flagged_degraded", "ready_for_decision"}
            ]
            if not trackable_probations:
                return

            evidence_by_scope = {
                scope: {
                    code: brief.db_evidence
                    for code, (brief, _hits, _package_id) in assignments.items()
                }
                for scope, assignments in self.assigned.items()
                if scope in selected_scopes
            }
            actions_by_scope = {
                bound.scope: self.repository.actions(bound.scope, self.as_of, current=True)
                for bound in self.investors.values()
            }
            nav_by_scope = {}
            for bound in self.investors.values():
                snapshots = self.store.snapshots(bound.definition, self.as_of)
                nav_by_scope[bound.scope] = snapshots[-1].unit_nav if snapshots else None

            with stock_cache.connect() as con:
                # Fail visibly into self.errors when the DuckDB calendar/price table is missing or malformed.
                con.execute(
                    "SELECT trade_date, ts_code, close_qfq FROM stock_stk_factor_pro LIMIT 1"
                ).fetchone()

                def price_lookup(ts_code: str, day: dt.date) -> float | None:
                    if day > self.as_of:
                        return None
                    row = con.execute(
                        "SELECT close_qfq FROM stock_stk_factor_pro "
                        "WHERE ts_code = ? AND trade_date = ? AND close_qfq IS NOT NULL LIMIT 1",
                        [ts_code, day],
                    ).fetchone()
                    return float(row[0]) if row else None

                ProbationTracker(self.evolution_store).advance_day(
                    self.as_of,
                    evidence_by_scope=evidence_by_scope,
                    actions_by_scope=actions_by_scope,
                    nav_by_scope=nav_by_scope,
                    price_lookup=price_lookup,
                    duckdb_con=con,
                    scopes=selected_scopes,
                    research_complete_by_scope=self.research_complete,
                )
        except (ValueError, RuntimeError, OSError, sqlite3.Error, DuckDBError) as exc:
            self.errors.append(f"probation: {type(exc).__name__}: {exc}")

    def evolve(self, request_ids: Sequence[str] = ()):
        if self.evolution_store is None:
            return

        selected_scopes = {bound.scope for bound in self.investors.values()}
        try:
            pending_ids = set(
                self.evolution_store.list_pending_work_request_ids(
                    as_of=self.as_of, scopes=selected_scopes
                )
            )
            pending_ids.update(request_ids)
            if not pending_ids:
                return
            requests = [
                request
                for bound in self.investors.values()
                for request in self.store.requests(bound.definition, self.as_of)
                if request.request_id in pending_ids
                and request.proposal is not None
                and request.proposal.submitted_on <= self.as_of
                and not self.evolution_store.list_advisories(
                    request_id=request.request_id, as_of=self.as_of
                )
            ]
        except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
            self.errors.append(f"evolve: {type(exc).__name__}: {exc}")
            return
        if not requests:
            return

        try:
            with stock_cache.connect() as con:
                for request in requests:
                    try:
                        scope = InvestorScope(
                            investor=request.investor,
                            account_id=request.account_id,
                            strategy_version=request.strategy_version,
                        )
                        role = self.roles[request.investor]
                        locked_split = self.evolution_store.get_locked_split(
                            request.request_id, as_of=self.as_of
                        )
                        if locked_split is not None:
                            split = EvolutionSplit.model_validate(locked_split)
                        else:
                            base_split = resolve_three_way_split(
                                con,
                                as_of=self.as_of,
                                window=request.window,
                            )
                            if base_split is None:
                                advisory = EvolutionAdvisory(
                                    advisory_id=evolution_id(
                                        "adv",
                                        {
                                            "request_id": request.request_id,
                                            "status": "insufficient_data",
                                            "created_on": self.as_of,
                                        },
                                    ),
                                    request_id=request.request_id,
                                    scope=scope,
                                    created_on=self.as_of,
                                    style_fit_note="因可用交易日不足，暂不能评估提案与投资风格的匹配度。",
                                    attempt_stats=AttemptStats(
                                        total_experiments=0, val_passed=0, holdout_passed=0
                                    ),
                                    recommended_action="defer",
                                    summary=(
                                        "insufficient_data: 可用交易日不足以建立非重叠的 "
                                        "Train / Val / Locked Holdout 样本。"
                                    ),
                                )
                                self.evolution_store.save_advisory(advisory)
                                self.evolution_store.save_work_event(
                                    request_id=request.request_id,
                                    scope=scope,
                                    event_date=self.as_of,
                                    status="completed",
                                    advisory_id=advisory.advisory_id,
                                )
                                continue

                            pool_codes = _pool_universe_for_window(
                                con,
                                role.pool,
                                base_split.all_dates,
                            )
                            split = (
                                base_split.model_copy(update={"universe": pool_codes})
                                if pool_codes
                                else base_split
                            )
                            self.evolution_store.save_work_event(
                                request_id=request.request_id,
                                scope=scope,
                                event_date=self.as_of,
                                status="split_locked",
                                split=split.model_dump(mode="json"),
                            )
                        session = EvolutionToolSession(
                            request=request,
                            as_of=self.as_of,
                            split=split,
                            evolution_store=self.evolution_store,
                            duckdb_con=con,
                            current_factors=role.factors,
                        )
                        researcher = self.child(
                            "factor_researcher",
                            evolution_tools(session),
                            f"复盘请求 {request.request_id} 的 Train / Val / Locked Holdout "
                            "切分已由宿主锁定。请按角色流程审阅提案，在受控预算内探索；"
                            "不可把 Holdout 信息用于迭代，也不可激活或修改活动策略。",
                        )
                        self.phase(
                            "evolve",
                            f"为已回答的复盘请求 {request.request_id} 调用因子研究员，"
                            "仅追加假设、实验和建议。",
                            [researcher],
                        )
                        advisories = self.evolution_store.list_advisories(
                            request_id=request.request_id, as_of=self.as_of
                        )
                        if advisories:
                            self.evolution_store.save_work_event(
                                request_id=request.request_id,
                                scope=scope,
                                event_date=self.as_of,
                                status="completed",
                                advisory_id=advisories[-1].advisory_id,
                            )
                        else:
                            self.errors.append(
                                f"evolve {request.request_id}: no terminal advisory recorded"
                            )
                    except (ValueError, RuntimeError, OSError, sqlite3.Error, DuckDBError) as exc:
                        self.errors.append(
                            f"evolve {request.request_id}: {type(exc).__name__}: {exc}"
                        )
        except (ValueError, RuntimeError, OSError, sqlite3.Error, DuckDBError) as exc:
            self.errors.append(f"evolve: {type(exc).__name__}: {exc}")


def run_harness(
    as_of: dt.date,
    *,
    investors: tuple[str, ...] = (),
    mode: Literal["daily", "review", "premarket"] = "daily",
    dry_run: bool = False,
    state_db: Path = DEFAULT_DB,
    model=None,
    research_data=None,
    temporary_replay: bool = False,
    clock=market_now,
    max_model_calls: int | None = None,
    top_n: int = 10,
    settle_paper: Callable[[PaperLedger, RouterReport], None] | None = None,
    broker_db: Path | None = None,
    market_bars: Mapping[str, MarketBar]
    | Callable[[dt.date, set[str]], Mapping[str, MarketBar]]
    | None = None,
    submit_broker_orders: bool = False,
    order_tif: TimeInForce = "gtc",
    tacit_review_approval: bool = False,
    expire_broker_orders: bool = False,
    overnight_brief: OvernightBrief | None = None,
    overnight_proxy: str | None = None,
    evolution_db: Path | None = None,
    parallel_investors: bool = True,
    max_workers: int = 3,
    delta_cache: bool = True,
):
    """Run the daily, premarket, or review workflow with opt-in broker matching and host order submission."""
    if (
        mode not in ("daily", "review", "premarket")
        or (max_model_calls is not None and max_model_calls < 1)
        or top_n < 1
        or not 1 <= max_workers <= 32
    ):
        raise ValueError("invalid harness mode, budget or pool limit")
    today = clock().date()
    if as_of > today or (as_of < today and not (dry_run or temporary_replay)):
        raise ValueError(
            "historical runs require dry-run or explicit temporary replay; future dates are unavailable"
        )
    if as_of < today:
        replay_time = dt.time(9, 0) if mode == "premarket" else dt.time(23, 59)
        clock = lambda: dt.datetime.combine(as_of, replay_time, tzinfo=ZoneInfo("Asia/Shanghai"))
    roles = load_roles()
    definitions = {
        name: role.definition() for name, role in roles.items() if role.kind == "investor"
    }
    selected = list(dict.fromkeys(investors)) if investors else list(definitions)
    if unknown := set(selected) - definitions.keys():
        raise ValueError(f"unknown investor: {', '.join(sorted(unknown))}")
    if max_model_calls is None:
        if mode == "daily":
            estimated_calls = 30 + 8 * top_n * len(selected)
        elif mode == "premarket":
            estimated_calls = 20 + 8 * len(selected)
        else:
            estimated_calls = 0
        max_model_calls = max(DEFAULT_MAX_MODEL_CALLS, estimated_calls)
    data = research_data if research_data is not None else ResearchData(as_of, top_n)
    if data.as_of != as_of:
        raise ValueError("research data date does not match harness date")
    broker_path = Path(broker_db) if broker_db is not None else None
    evolution_path = Path(evolution_db) if evolution_db is not None else None
    with (
        _workspace(
            Path(state_db),
            dry_run=dry_run,
            temporary_replay=temporary_replay,
            as_of=as_of,
        ) as store,
        _broker_workspace(broker_path, dry_run=dry_run) as broker_store,
        _evolution_workspace(
            evolution_path,
            dry_run=dry_run,
            temporary_replay=temporary_replay,
            as_of=as_of,
        ) as evolution_store,
    ):
        run = _Run(
            resolve_model(model),
            roles,
            [definitions[name] for name in selected],
            store,
            data,
            as_of,
            clock,
            max_model_calls,
            dry_run,
            broker_store=broker_store,
            evolution_store=evolution_store,
            parallel_investors=parallel_investors,
            max_workers=max_workers,
            delta_cache=delta_cache,
        )
        broker = PaperBroker(broker_store, PaperLedger(store)) if broker_store else None
        if mode == "premarket":
            run.premarket(
                broker=broker,
                overnight_brief=overnight_brief,
                overnight_proxy=overnight_proxy,
            )
            summary = run.phase(
                "summary",
                "读取 report_summary 并概括盘前隔夜复核、预案状态更新与挂单撤单情况。",
            )
            return run.report(persist=True).model_copy(
                update={"preview": dry_run, "router_summary": summary}
            )
        if mode == "daily":
            if broker is not None and market_bars is not None:
                symbols = {
                    order.ts_code for order in broker.store.orders(as_of) if order.is_working
                }
                bars = market_bars(as_of, symbols) if callable(market_bars) else market_bars
                broker.match_and_settle(as_of, bars, settle_to_ledger=True)
                if expire_broker_orders:
                    broker.expire_orders(as_of)
            run.daily()
            if broker is not None and submit_broker_orders:
                run.submit_broker_orders(
                    broker, order_tif, tacit_review_approval=tacit_review_approval
                )
            if settle_paper is not None:
                report = run.report()
                with store.transaction():
                    settle_paper(PaperLedger(store), report)
            run.advance_probations()
        answered_request_ids = run.review()
        run.evolve(answered_request_ids)
        summary = run.phase(
            "summary",
            "读取 report_summary 并概括已记录的判断、审计、净值和复盘状态。",
        )
        return run.report(persist=True).model_copy(
            update={"preview": dry_run, "router_summary": summary}
        )
