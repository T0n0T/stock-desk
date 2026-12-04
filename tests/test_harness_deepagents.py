import datetime as dt
import json
from threading import Barrier
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from stock_desk.contracts import DbEvidence, FilterHit, JobStatus
from stock_desk.harness.runner import run_harness
from stock_desk.investor.models import InvestorScope
from stock_desk.ledger.models import CashFlow
from stock_desk.roles.loader import load_roles
from stock_desk.router.models import PerformanceSnapshot
from stock_desk.store.sqlite import StateStore

DAY = dt.date(2026, 11, 27)
CODE = "000001.SZ"
OTHER_CODE = "000002.SZ"
THIRD_CODE = "000003.SZ"


class OfflineResearch:
    as_of = DAY

    def candidates(self, pool):
        code = (
            CODE
            if pool == "quality_screen"
            else OTHER_CODE
            if pool == "yangjia_emotion_pool"
            else THIRD_CODE
        )
        return {
            code: (
                code,
                (DbEvidence(table="quotes", field="close_qfq", value=10, trade_date=DAY),),
                (FilterHit(condition="sample", passed=True),),
            )
        }


class ScriptedModel(BaseChatModel):
    skip_broken_brief: bool = False
    late_assessment: bool = False
    _seen: list = PrivateAttr(default_factory=list)
    _summaries: list = PrivateAttr(default_factory=list)
    _investor_start: Barrier | None = PrivateAttr(default=None)

    @property
    def _llm_type(self):
        return "stock-desk-offline-test"

    def bind_tools(self, tools, **kwargs):
        return self.bind(stock_desk_tools=tuple(tool.name for tool in tools))

    def _generate(self, messages, stop=None, run_manager=None, stock_desk_tools=(), **kwargs):
        system = messages[0].text
        self._seen.append((system, stock_desk_tools))
        previous = [message for message in messages if isinstance(message, ToolMessage)]
        last = previous[-1] if previous else None

        def call(name, **args):
            return {"name": name, "args": args, "id": uuid4().hex, "type": "tool_call"}

        if "阶段 research。" in system:
            calls = (
                [] if last else [call("task", subagent_type="researcher", description="形成摘要")]
            )
        elif "阶段 invest。" in system:
            if not last:
                calls = [call("task", subagent_type="buffett", description="完成判断及预案")]
            elif len(previous) == 1:
                calls = [call("task", subagent_type="yangjia", description="完成判断及预案")]
            elif len(previous) == 2:
                calls = [call("task", subagent_type="zuoshou", description="完成判断及预案")]
            else:
                calls = []
        elif "阶段 review。" in system:
            calls = [] if last else [call("task", subagent_type="buffett", description="回答待办")]
        elif "阶段 summary。" in system:
            if last and last.name == "report_summary":
                self._summaries.append(json.loads(last.content))
            calls = [] if last else [call("report_summary")]
        elif "candidate_pool" in stock_desk_tools:
            stages = [
                call("candidate_pool", pool="quality_screen"),
                call("candidate_pool", pool="yangjia_emotion_pool"),
                call("candidate_pool", pool="zuoshou_rebound_pool"),
                call("save_analysis", ts_code=CODE, summary="价值研究"),
            ]
            if not self.skip_broken_brief:
                stages.append(call("save_analysis", ts_code=OTHER_CODE, summary="养家主线研究"))
                stages.append(call("save_analysis", ts_code=THIRD_CODE, summary="作手反包研究"))
            calls = stages[len(previous) : len(previous) + 1]
        elif "assigned_research" in stock_desk_tools:
            if not last:
                if self._investor_start is not None:
                    self._investor_start.wait()
                calls = [call("state")]
            elif last.name == "state":
                calls = [call("ledger_fill")]
            elif last.name == "ledger_fill":
                assert last.status == "error"
                calls = [call("assigned_research")]
            else:
                assigned = json.loads(
                    next(
                        message.content
                        for message in previous
                        if message.name == "assigned_research"
                    )
                )
                assert len(assigned) == 1
                code, details = next(iter(assigned.items()))
                ref = details["run_ref"]
                action = {
                    "ts_code": code,
                    "action": "observe",
                    "reason": "跟踪",
                    "source_refs": [ref],
                    "idempotency_key": "action",
                }
                assessment = {
                    "ability_circle_understood": True,
                    "ability_circle_explanation": "能说清如何赚钱",
                    "moat": {
                        "dimensions": [
                            {
                                "name": name,
                                "score": 5,
                                "rationale": "测试评估",
                                "source_refs": [ref],
                                "counterevidence": ["反证"],
                            }
                            for name in (
                                "brand",
                                "switching_costs",
                                "network_effects",
                                "scale",
                                "technology",
                            )
                        ]
                    },
                }
                assessment_call = call(
                    "save_assessment",
                    ts_code=code,
                    assessment=assessment,
                    source_refs=[ref],
                    idempotency_key="assessment",
                )
                decision_call = call(
                    "record_decision",
                    ts_code=code,
                    stance="pass",
                    conviction=0,
                    thesis="需要更多证据",
                )
                note_call = call(
                    "append_note",
                    ts_code=code,
                    body="跟踪研究",
                    source_refs=[ref],
                    idempotency_key="note",
                )
                if self.late_assessment:
                    steps = {
                        "assigned_research": decision_call,
                        "record_decision": assessment_call,
                        "save_assessment": note_call,
                    }
                else:
                    steps = {
                        "assigned_research": assessment_call,
                        "save_assessment": decision_call,
                        "record_decision": note_call,
                    }
                steps.update(
                    {
                        "append_note": call(
                            "save_plan",
                            ts_code=code,
                            run_ref=ref,
                            observation_conditions=["补足证据"],
                            invalidation_conditions=["研究假设失效"],
                            idempotency_key="plan",
                        ),
                        "save_plan": call("check_action", **action),
                        "check_action": call("record_action", **action),
                    }
                )
                calls = [steps[last.name]] if last.name in steps else []
        elif "respond_review" in stock_desk_tools:
            if not last:
                calls = [call("state")]
            elif last.name == "state":
                result = last.content if isinstance(last.content, str) else last.text
                request = json.loads(result)["pending_requests"][0]
                calls = [
                    call(
                        "respond_review",
                        request_id=request["request_id"],
                        analysis="行业偏差是假设",
                        changes=["比较分行业候选池"],
                        validation_plan="固定版本走前推验证",
                    )
                ]
            else:
                calls = []
        else:
            raise AssertionError((system, stock_desk_tools))
        message = AIMessage(content="工作已汇总" if not calls else "", tool_calls=calls)
        return ChatResult(generations=[ChatGeneration(message=message)])


def test_roles_have_explicit_policy_and_prompts():
    roles = load_roles()
    assert roles["buffett"].policy_id == "buffett"
    assert roles["yangjia"].policy_id == "yangjia"
    assert roles["zuoshou"].policy_id == "zuoshou"
    assert roles["researcher"].policy_id is None
    assert all(role.prompt for role in roles.values())


def test_real_deepagents_offline_daily_and_review(tmp_path):
    db = tmp_path / "state.sqlite"
    with StateStore(db) as store:
        store.import_snapshots(
            [
                PerformanceSnapshot(
                    investor="buffett",
                    account_id="buffett-paper",
                    strategy_version="1",
                    trade_date=DAY - dt.timedelta(days=20 - index),
                    unit_nav=1 - index / 100,
                    cash=100,
                    equity=100,
                    source_ref=f"paper:{index}",
                )
                for index in range(21)
            ]
        )
    model = ScriptedModel()
    model._investor_start = Barrier(3, timeout=10)

    def settle(ledger, report):
        assert len(report.source_run.decisions) == 3
        yj = InvestorScope(investor="yangjia", account_id="yangjia-paper", strategy_version="1")
        ledger.cash(yj, CashFlow(trade_date=DAY, amount=1000), key="seed")
        ledger.mark_to_market(yj, DAY, {})

    report = run_harness(
        DAY,
        model=model,
        research_data=OfflineResearch(),
        state_db=db,
        settle_paper=settle,
        clock=lambda: dt.datetime.combine(DAY, dt.time(18), tzinfo=dt.UTC),
    )
    assert report.source_run.status == JobStatus.DONE, report.source_run.errors
    assert report.source_run.budget.max_llm_calls == 30 + 8 * 10 * 3
    assert report.source_run.budget.used_llm_calls == len(model._seen)
    assert {brief.ts_code for brief in report.source_run.briefs} == {CODE, OTHER_CODE, THIRD_CODE}
    assert report.router_summary == "工作已汇总"
    assert model._summaries[0]["preview"] is False
    assert all(
        len(item.plans) == len(item.decisions) == len(item.actions) == 1
        for item in report.investors
    )
    by_inv = {item.definition.investor: item for item in report.investors}
    buffett, yangjia, zuoshou = by_inv["buffett"], by_inv["yangjia"], by_inv["zuoshou"]
    assert buffett.decisions[0].ts_code == CODE
    assert yangjia.decisions[0].ts_code == OTHER_CODE
    assert zuoshou.decisions[0].ts_code == THIRD_CODE
    research_output = next(
        result
        for result in buffett.research_audits[0].results
        if result.rule_id == "buffett.research_output"
    )
    assert research_output.status == "pass", research_output.reason
    assert buffett.status.state == "needs_review"
    assert yangjia.latest_snapshot.unit_nav == 1
    assert buffett.requests[0].proposal.changes == ("比较分行业候选池",)
    assert any("assigned_research" in tools for _, tools in model._seen)
    for _, tools in model._seen:
        assert not set(tools) & {
            "execute",
            "read_file",
            "write_file",
            "ledger_cash",
            "ledger_fill",
            "ledger_mark",
        }
        if "assigned_research" in tools:
            assert not set(tools) & {"task", "candidate_pool", "save_analysis", "router_status"}
    with StateStore(db, read_only=True) as store:
        assert store.con.execute("SELECT count(*) FROM analysis_briefs").fetchone() == (3,)
        assert store.con.execute("SELECT count(*) FROM paper_events").fetchone() == (1,)
    before = db.read_bytes()
    preview = run_harness(
        DAY,
        model=ScriptedModel(),
        state_db=db,
        mode="review",
        dry_run=True,
        clock=lambda: dt.datetime.combine(DAY, dt.time(18), tzinfo=dt.UTC),
    )
    assert preview.preview and preview.source_run.status == JobStatus.DONE
    assert db.read_bytes() == before


def test_missing_pool_brief_degrades_the_run(tmp_path):
    report = run_harness(
        DAY,
        model=ScriptedModel(skip_broken_brief=True),
        research_data=OfflineResearch(),
        state_db=tmp_path / "state.sqlite",
        clock=lambda: dt.datetime.combine(DAY, dt.time(18), tzinfo=dt.UTC),
    )
    assert report.source_run.status == JobStatus.DEGRADED
    assert any(
        OTHER_CODE in error and "no analysis briefs" in error for error in report.source_run.errors
    )


def test_assessment_saved_after_decision_is_still_audited(tmp_path):
    report = run_harness(
        DAY,
        model=ScriptedModel(late_assessment=True),
        research_data=OfflineResearch(),
        state_db=tmp_path / "state.sqlite",
        clock=lambda: dt.datetime.combine(DAY, dt.time(18), tzinfo=dt.UTC),
    )
    buffett = report.investors[0]
    research_output = next(
        result
        for result in buffett.research_audits[0].results
        if result.rule_id == "buffett.research_output"
    )
    assert research_output.status == "pass", research_output.reason


def test_investor_tools_reject_cross_symbol_writes_in_harness(tmp_path):
    import pytest

    from stock_desk.contracts import AnalysisBrief
    from stock_desk.harness.runner import _Run
    from stock_desk.tools.investor_tools import investor_tools

    roles = load_roles()
    buffett_def = roles["buffett"].definition()
    yangjia_def = roles["yangjia"].definition()
    with StateStore(tmp_path / "state.sqlite") as store:
        run = _Run(
            model=None,
            roles=roles,
            definitions=[buffett_def, yangjia_def],
            store=store,
            data=None,
            as_of=DAY,
            clock=lambda: dt.datetime.combine(DAY, dt.time(18), tzinfo=dt.UTC),
            max_calls=10,
            dry_run=False,
        )
        run._save_analysis(
            AnalysisBrief(
                agent="researcher",
                ts_code=CODE,
                trade_date=DAY,
                summary="buffett candidate",
                llm_called=True,
            ),
            {
                "quality_screen": (
                    CODE,
                    (DbEvidence(table="quotes", field="close_qfq", value=10, trade_date=DAY),),
                    (FilterHit(condition="quality", passed=True),),
                )
            },
            (),
        )
        run._save_analysis(
            AnalysisBrief(
                agent="researcher",
                ts_code=OTHER_CODE,
                trade_date=DAY,
                summary="yangjia candidate",
                llm_called=True,
            ),
            {
                "yangjia_emotion_pool": (
                    OTHER_CODE,
                    (DbEvidence(table="quotes", field="close_qfq", value=12, trade_date=DAY),),
                    (FilterHit(condition="yangjia", passed=True),),
                )
            },
            (),
        )
        bound = run.investors["buffett"]
        tools_by_name = {
            fn.__name__: fn
            for fn in investor_tools(
                bound,
                run._research_for,
                run._save_decision,
                factor_sheet=run._factor_sheet_for,
                allowed_codes=run._allowed_codes_for,
            )
        }
        note = tools_by_name["append_note"](
            ts_code=CODE,
            body="本池标的笔记",
            idempotency_key="note-ok",
        )
        assert note.ts_code == CODE
        with pytest.raises(ValueError, match="outside this investor's allowed scope"):
            tools_by_name["append_note"](
                ts_code=OTHER_CODE,
                body="越权笔记",
                idempotency_key="note-bad",
            )
        with pytest.raises(ValueError, match="outside this investor's allowed scope"):
            tools_by_name["watch"](
                ts_code=OTHER_CODE,
                watching=True,
                reason="越权关注",
                idempotency_key="watch-bad",
            )
        with pytest.raises(ValueError, match="outside this investor's allowed scope"):
            tools_by_name["check_action"](
                ts_code=OTHER_CODE,
                action="observe",
                reason="越权观察",
                idempotency_key="check-bad",
                source_refs=[f"run:{run.run_id}"],
            )
        with pytest.raises(ValueError, match="outside this investor's allowed scope"):
            tools_by_name["record_action"](
                ts_code=OTHER_CODE,
                action="observe",
                reason="越权审计",
                idempotency_key="action-bad",
                source_refs=[f"run:{run.run_id}"],
            )
