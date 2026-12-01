import datetime as dt

import pytest
from pydantic import ValidationError

from stock_desk.contracts import DbEvidence, Decision, JobKind, RunReport, Stance
from stock_desk.investor.models import (
    AccountContext,
    ActionIntent,
    EvidenceFact,
    InvestorScope,
    PolicyContext,
)
from stock_desk.policy.evidence import audit_decision, context_from_decision, context_from_run
from stock_desk.policy.rules import evaluate_action, get_policy

DAY = dt.date(2026, 11, 27)


def scope(investor="buffett", version="1"):
    return InvestorScope(
        investor=investor, account_id=f"{investor}-paper", strategy_version=version
    )


def fact(field, value, source="fixture", day=DAY, available_on=None):
    return EvidenceFact(
        field=field,
        value=value,
        source_ref=source,
        trade_date=day,
        available_on=available_on or day,
    )


def intent(kind="buy", investor="buffett", version="1"):
    return ActionIntent(
        action_id="a-1",
        scope=scope(investor, version),
        ts_code="600519.SH",
        as_of=DAY,
        action=kind,
        reason="固定测试理由",
        source_refs=("decision:1", "plan:1"),
    )


def context(*facts, investor="buffett", version="1", paused=False, has_position=False):
    return PolicyContext(
        scope=scope(investor, version),
        as_of=DAY,
        facts=tuple(facts),
        plan_observation=("观察承接",),
        plan_invalidation=("跌破失效",),
        account=AccountContext(
            paused=paused,
            position_known=True,
            has_position=has_position,
            cash_known=True,
            cash=100_000,
            source_refs=("account:1",),
            as_of=DAY,
        ),
    )


def buffett_context(**changes):
    values = {
        "ability_circle_understood": True,
        "ability_circle_explanation": "提价与渠道推动高端酒利润",
        "roe_5y": [
            {"year": y, "value": v} for y, v in zip(range(2021, 2026), [16, 17, 16, 18, 13])
        ],
        "operating_cash_flow": 20,
        "capital_expenditure": 10,
        "moat_dimensions": [
            {
                "name": name,
                "score": 6,
                "rationale": "客户数据支持",
                "source_refs": ["report:1"],
                "counterevidence": ["行业竞争加剧"],
            }
            for name in ("brand", "switching_costs", "network_effects", "scale", "technology")
        ],
        "net_margin": 20,
        "net_margin_period": "2025-12-31",
        "net_margin_basis": "net_profit/revenue",
        "debt_to_assets": 40,
        "pe_quantile_5y": 20,
        "current_pe": 20,
        "pe_history_years": 5,
        "pe_basis_consistent": True,
        "dividend_years": [2021, 2022, 2023, 2024, 2025],
        "dividends_implemented": True,
    }
    values.update(changes)
    return context(*(fact(k, v) for k, v in values.items()))


def yangjia_context(*, has_position=False, paused=False, **values):
    defaults = {
        "mkt_phase": "launch",
        "theme_is_mainline": True,
        "board_height": 3,
        "recent_lu_count": 2,
        "dist_ma5_pct": 0.01,
        "conviction": 50,
        "stance": "neutral",
    }
    defaults.update(values)
    return context(
        *(fact(k, v) for k, v in defaults.items()),
        investor="yangjia",
        has_position=has_position,
        paused=paused,
    )


def zuoshou_context(*, has_position=False, paused=False, **values):
    defaults = {
        "mkt_phase": "diffuse",
        "theme_is_mainline": True,
        "recent_lu_count": 2,
        "rebound_confirmed": True,
        "break_date": (DAY - dt.timedelta(days=2)).isoformat(),
        "break_open": 17.58,
        "close_qfq": 17.92,
        "dist_ma5_pct": 0.02,
        "conviction": 50,
        "stance": "neutral",
    }
    defaults.update(values)
    return context(
        *(fact(k, v) for k, v in defaults.items()),
        investor="zuoshou",
        has_position=has_position,
        paused=paused,
    )


def rule(check, rule_id):
    return next(r for r in check.results if r.rule_id == rule_id)


def evaluate(ctx, kind="buy", investor="buffett"):
    return evaluate_action(intent(kind, investor), ctx, get_policy(scope(investor)))


def test_action_check_is_deterministic_and_hash_changes_with_inputs():
    ctx = buffett_context()
    first = evaluate(ctx, "observe")
    assert first.status == "pass"
    assert first == evaluate(ctx, "observe")
    for changed in (
        intent("observe").model_copy(update={"reason": "其他理由"}),
        intent("observe").model_copy(update={"quantity": 1}),
        intent("buy"),
    ):
        assert evaluate_action(changed, ctx, get_policy(scope())).input_hash != first.input_hash
    changed_ctx = ctx.model_copy(update={"plan_observation": ("其他条件",)})
    assert evaluate(changed_ctx, "observe").input_hash != first.input_hash
    changed_ctx = ctx.model_copy(update={"facts": ctx.facts[:-1]})
    assert evaluate(changed_ctx, "observe").input_hash != first.input_hash
    changed_policy = get_policy(scope()).model_copy(update={"checker_revision": "different"})
    assert evaluate_action(intent("observe"), ctx, changed_policy).rules_hash != first.rules_hash
    assert evaluate_action(intent("observe"), ctx, changed_policy).input_hash != first.input_hash


def test_buffett_complete_inputs_require_qualitative_review():
    check = evaluate(buffett_context())
    assert check.status == "review_required"
    assert rule(check, "buffett.roe_5y").status == "pass"
    assert rule(check, "buffett.moat").status == "pass"
    assert rule(check, "buffett.qualitative_review").status == "unknown"


@pytest.mark.parametrize(
    "roe,expected",
    [
        ([16, 17, 16, 18, 13], "pass"),
        ([16, 17, 16, 15, 13], "fail"),
        ([16, 17, 16, 18, 12], "fail"),
        ([16, 17, 16, 18], "unknown"),
        ([16, 17, 16, 18, "bad"], "unknown"),
    ],
)
def test_buffett_roe_boundaries(roe, expected):
    values = [{"year": y, "value": v} for y, v in zip(range(2021, 2026), roe)]
    check = evaluate(buffett_context(roe_5y=values))
    assert rule(check, "buffett.roe_5y").status == expected


@pytest.mark.parametrize(
    "roe",
    [
        [16, 17, 16, 18, 13],
        [{"year": y, "value": 17} for y in [2020, 2022, 2023, 2024, 2025]],
        [{"year": y, "value": 17} for y in [2021, 2022, 2023, 2024, 2024]],
    ],
)
def test_roe_requires_actual_distinct_consecutive_years(roe):
    assert rule(evaluate(buffett_context(roe_5y=roe)), "buffett.roe_5y").status == "unknown"


@pytest.mark.parametrize(
    "capex,expected",
    [(None, "unknown"), ("", "unknown"), (True, "unknown"), (10, "pass"), (20, "fail")],
)
def test_fcf_recomputed_with_known_capex(capex, expected):
    check = evaluate(buffett_context(capital_expenditure=capex, fcf=999, fcf_capex_known=True))
    assert rule(check, "buffett.fcf_positive").status == expected


@pytest.mark.parametrize(
    "pe,quantile,years,expected",
    [
        (20, 49.99, 5, "pass"),
        (20, 50, 5, "fail"),
        (0, 10, 5, "unknown"),
        (-1, 10, 5, "unknown"),
        (20, 10, 4, "unknown"),
        (20, "", 5, "unknown"),
    ],
)
def test_pe_requires_positive_current_value_and_five_year_basis(pe, quantile, years, expected):
    check = evaluate(
        buffett_context(current_pe=pe, pe_quantile_5y=quantile, pe_history_years=years)
    )
    assert rule(check, "buffett.valuation_anchor").status == expected


def test_buffett_multi_valuation_anchors_and_financial_exemption():
    # 银行金融行业：豁免 FCF / 资产负债率，ROE 门槛调整为 >10%/最低>8%，破净+高股息通过估值锚
    bank_roe = [
        {"year": y, "value": v} for y, v in zip(range(2021, 2026), [11.2, 11.5, 10.8, 10.6, 9.8])
    ]
    bank_ctx = buffett_context(
        sector_archetype="financial",
        roe_5y=bank_roe,
        operating_cash_flow=None,
        capital_expenditure=None,
        debt_to_assets=92.0,
        pe_quantile_5y=88.0,
        pb=0.78,
        pb_quantile_5y=82.0,
        dv_ttm=4.2,
    )
    bank_check = evaluate(bank_ctx)
    assert rule(bank_check, "buffett.roe_5y").status == "pass"
    assert rule(bank_check, "buffett.fcf_positive").status == "pass"
    assert rule(bank_check, "buffett.debt_assets").status == "pass"
    assert rule(bank_check, "buffett.valuation_anchor").status == "pass"
    assert rule(bank_check, "buffett.score").status == "pass"

    # 强周期股：仅凭 PE 分位低但 PB 分位 >= 60% 触发周期顶部低 PE 陷阱防线
    cyc_ctx = buffett_context(
        sector_archetype="cyclical",
        pe_quantile_5y=15.0,
        pb=3.5,
        pb_quantile_5y=75.0,
        dv_ttm=2.0,
    )
    cyc_check = evaluate(cyc_ctx)
    assert rule(cyc_check, "buffett.valuation_anchor").status == "fail"

    # 水电/公用事业：PE <= 22 且股息率 >= 3.0% 通过估值锚
    util_ctx = buffett_context(
        sector_archetype="utility_dividend",
        current_pe=19.2,
        pe_quantile_5y=62.0,
        pb=3.2,
        pb_quantile_5y=70.0,
        dv_ttm=3.5,
    )
    util_check = evaluate(util_ctx)
    assert rule(util_check, "buffett.valuation_anchor").status == "pass"


@pytest.mark.parametrize(
    "years,expected",
    [
        ([2021, 2022, 2023, 2024, 2025], "pass"),
        ([2019, 2021, 2022, 2024, 2025], "fail"),
        ([2022, 2023, 2024, 2025], "fail"),
        (5, "unknown"),
    ],
)
def test_dividend_streak_uses_years_not_count(years, expected):
    assert (
        rule(evaluate(buffett_context(dividend_years=years)), "buffett.dividend_streak").status
        == expected
    )


def test_moat_requires_five_dimensions_and_original_evidence():
    ctx = buffett_context()
    dimensions = next(f.value for f in ctx.facts if f.field == "moat_dimensions")
    assert (
        rule(evaluate(buffett_context(moat_dimensions=dimensions[:-1])), "buffett.moat").status
        == "unknown"
    )
    bad = [dict(d) for d in dimensions]
    bad[0]["source_refs"] = []
    assert rule(evaluate(buffett_context(moat_dimensions=bad)), "buffett.moat").status == "unknown"
    assert (
        rule(evaluate(buffett_context(moat_dimensions=None, moat_score=40)), "buffett.moat").status
        == "unknown"
    )


def test_missing_critical_evidence_never_passes():
    check = evaluate(context(fact("ability_circle_understood", True)))
    assert check.status == "needs_evidence"
    assert rule(check, "buffett.fcf_positive").status == "unknown"


@pytest.mark.parametrize(
    "changes,rule_id",
    [
        ({"mkt_phase": "ebb"}, "yangjia.phase"),
        ({"theme_is_mainline": False, "board_height": 1}, "yangjia.mainline_or_leader"),
        ({"mkt_phase": "climax"}, "yangjia.climax_veto"),
    ],
)
def test_yangjia_hard_entry_gates_do_not_block_exit(changes, rule_id):
    assert rule(evaluate(yangjia_context(**changes), investor="yangjia"), rule_id).status == "fail"
    result = evaluate(yangjia_context(has_position=True, **changes), "exit", "yangjia")
    assert result.status != "blocked"
    assert rule_id in result.not_applicable


@pytest.mark.parametrize(
    "changes,rule_id",
    [
        ({"mkt_phase": "ebb"}, "zuoshou.phase"),
        ({"theme_is_mainline": False, "recent_lu_count": 1}, "zuoshou.popularity_or_mainline"),
        ({"rebound_confirmed": False}, "zuoshou.rebound_confirmed"),
    ],
)
def test_zuoshou_hard_entry_gates_do_not_block_exit(changes, rule_id):
    assert rule(evaluate(zuoshou_context(**changes), investor="zuoshou"), rule_id).status == "fail"
    result = evaluate(zuoshou_context(has_position=True, **changes), "exit", "zuoshou")
    assert result.status != "blocked"
    assert rule_id in result.not_applicable


def test_climax_increase_and_conviction_caps():
    check = evaluate(zuoshou_context(mkt_phase="climax", has_position=True), "increase", "zuoshou")
    assert check.status == "blocked"
    assert rule(check, "zuoshou.climax_increase").status == "fail"
    check = evaluate(yangjia_context(mkt_phase="climax", conviction=56), investor="yangjia")
    assert rule(check, "yangjia.conviction_cap").status == "fail"


@pytest.mark.parametrize(
    "distance,conviction,stance,expected",
    [
        (None, 51, "neutral", "fail"),
        (None, 50, "neutral", "pass"),
        (-0.11, 21, "bearish", "fail"),
        (-0.11, 20, "bearish", "pass"),
        (-0.05, 35, "bearish", "pass"),
        (-0.05, 36, "bearish", "fail"),
        (-0.05, 30, "bullish", "fail"),
    ],
)
def test_ma5_fraction_and_research_caps(distance, conviction, stance, expected):
    check = evaluate(
        yangjia_context(dist_ma5_pct=distance, conviction=conviction, stance=stance),
        investor="yangjia",
    )
    assert rule(check, "yangjia.conviction_cap").status == expected


def test_paused_position_scope_time_and_observe_boundaries():
    assert evaluate(context(paused=True)).status == "blocked"
    observed = evaluate(context(), "observe")
    assert observed.status == "pass"
    assert "buffett.roe_5y" in observed.not_applicable
    assert evaluate(context()).status == "needs_evidence"
    assert (
        evaluate(
            buffett_context().model_copy(
                update={
                    "account": AccountContext(
                        position_known=True, has_position=True, source_refs=("a",), as_of=DAY
                    )
                }
            )
        ).status
        == "blocked"
    )
    with pytest.raises(ValueError, match="scope|identity"):
        evaluate_action(intent(), context(investor="yangjia"), get_policy(scope()))
    future = fact("mkt_phase", "launch", available_on=DAY + dt.timedelta(days=1))
    check = evaluate(context(future), "observe")
    assert check.status == "blocked"


def test_unknown_policy_is_rejected():
    for investor, version in [("stock_select", "rules-1"), ("buffett", "2")]:
        with pytest.raises(ValueError, match="unknown strategy"):
            get_policy(scope(investor, version))


@pytest.mark.parametrize(
    "updates",
    [
        {"quantity": 0},
        {"quantity": float("inf")},
        {"limit_price": float("nan")},
        {"ts_code": "../../etc/passwd"},
        {"reason": "  "},
        {"verdict": "pass"},
    ],
)
def test_contracts_reject_invalid_or_model_provided_check_fields(updates):
    with pytest.raises(ValidationError):
        ActionIntent.model_validate({**intent().model_dump(), **updates})


def decision(*evidence, conviction=70):
    return Decision(
        agent="yangjia",
        ts_code="600519.SH",
        trade_date=DAY,
        stance=Stance.BULLISH,
        conviction=conviction,
        thesis="保持原研究判断",
        db_evidence=tuple(evidence),
        llm_called=False,
        degraded_reason="旧降级原因",
    )


def old_fact(field, value, day=DAY):
    return DbEvidence(table="fixture", field=field, value=value, trade_date=day)


def test_legacy_adapter_retains_dates_hashes_and_strict_decoding():
    original = decision(
        old_fact("theme_is_mainline", "False"),
        old_fact("dist_ma5_pct", "-0.11"),
        old_fact("rebound_confirmed", "not false"),
    )
    ctx = context_from_decision(original, scope("yangjia"))
    values = {f.field: f for f in ctx.facts}
    assert values["theme_is_mainline"].value is False
    assert values["dist_ma5_pct"].value == -0.11
    assert values["rebound_confirmed"].value is None
    assert values["dist_ma5_pct"].trade_date == DAY
    assert values["dist_ma5_pct"].source_hash
    assert values["dist_ma5_pct"].available_on == DAY
    assert all(f.field not in {"roe_5y", "moat_dimensions"} for f in ctx.facts)
    assert original.conviction == 70


def test_adapter_audit_flags_worker_inconsistency_without_mutating_decision():
    original = decision(old_fact("mkt_phase", "climax"), old_fact("dist_ma5_pct", -0.11))
    before = original.model_dump_json()
    check = audit_decision(original, scope("yangjia"))
    assert rule(check, "yangjia.conviction_cap").status == "fail"
    assert original.model_dump_json() == before
    report = RunReport(
        run_id="run-1",
        trade_date=DAY,
        kind=JobKind.DAILY_SIGNAL,
        started_at="2026-11-27T12:00:00+08:00",
        decisions=(original,),
    )
    assert context_from_run(report, scope("yangjia"), "600519.SH").facts


def test_adapter_does_not_promote_legacy_summary_flags_into_raw_facts():
    original = decision(
        old_fact("fund_roe_5y_pass", "true"),
        old_fact("fund_dividend_years", 5),
        old_fact("fund_fcf_yi", 100),
    )
    ctx = context_from_decision(original, scope("yangjia"))
    assert not {"roe_5y", "dividend_years", "capital_expenditure"}.intersection(
        f.field for f in ctx.facts
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"investor": "../buffett"},
        {"account_id": "../paper"},
        {"strategy_version": " "},
    ],
)
def test_scope_identifiers_are_validated(changes):
    with pytest.raises(ValidationError):
        InvestorScope.model_validate({**scope().model_dump(), **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"paused": "false"},
        {"cash": float("inf")},
        {"cash": True},
        {"has_position": "false"},
    ],
)
def test_account_state_is_strict_and_finite(changes):
    with pytest.raises(ValidationError):
        AccountContext.model_validate({**context().account.model_dump(), **changes})


def test_evidence_is_deeply_frozen_and_rejects_nonfinite_nested_values():
    evidence = fact("raw", [{"year": 2025, "value": 16}])
    with pytest.raises(TypeError):
        evidence.value[0]["value"] = 17
    with pytest.raises(ValidationError):
        fact("raw", [{"year": 2025, "value": float("nan")}])


def test_duplicate_or_conflicting_data_and_assessments_are_rejected():
    with pytest.raises(ValidationError):
        context(fact("mkt_phase", "ebb"), fact("mkt_phase", "launch"))
    with pytest.raises(ValidationError):
        PolicyContext(
            scope=scope(),
            as_of=DAY,
            facts=(fact("moat_dimensions", []),),
            assessments=(fact("moat_dimensions", []),),
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("mkt_phase", []),
        ("theme_is_mainline", "false"),
        ("board_height", "high"),
        ("conviction", True),
        ("dist_ma5_pct", ""),
    ],
)
def test_invalid_raw_yangjia_values_are_unknown_without_throwing(field, value):
    check = evaluate(yangjia_context(**{field: value}), investor="yangjia")
    assert check.status in {"needs_evidence", "review_required"}


def test_optional_buffett_failures_contribute_to_score_without_becoming_hard_gates():
    check = evaluate(buffett_context(dividend_years=[2022, 2023, 2024, 2025]))
    assert check.status == "review_required"
    assert rule(check, "buffett.dividend_streak").status == "fail"
    assert rule(check, "buffett.dividend_streak").hard is False
    assert rule(check, "buffett.score").status == "pass"
    check = evaluate(buffett_context(net_margin=10, debt_to_assets=60, dividend_years=[]))
    assert rule(check, "buffett.score").status == "fail"
    assert check.status == "blocked"


def test_unknown_sources_and_stale_phase_do_not_pass_entry_checks():
    ctx = yangjia_context(mkt_phase="launch")
    ctx = ctx.model_copy(
        update={
            "facts": tuple(
                f.model_copy(update={"available_on": None}) if f.field == "mkt_phase" else f
                for f in ctx.facts
            )
        }
    )
    check = evaluate(ctx, investor="yangjia")
    assert check.status == "needs_evidence"
    assert rule(check, "yangjia.phase").status == "unknown"
    ctx = yangjia_context()
    ctx = ctx.model_copy(
        update={
            "facts": tuple(
                f.model_copy(update={"trade_date": DAY - dt.timedelta(days=1)})
                if f.field == "mkt_phase"
                else f
                for f in ctx.facts
            )
        }
    )
    assert rule(evaluate(ctx, investor="yangjia"), "yangjia.phase").status == "unknown"


def test_research_audit_does_not_treat_bearish_view_as_entry_violation():
    original = decision(
        old_fact("mkt_phase", "ebb"), old_fact("dist_ma5_pct", 0.01), conviction=30
    ).model_copy(update={"stance": Stance.BEARISH})
    result = audit_decision(original, scope("yangjia"))
    assert result.status != "blocked"
    assert rule(result, "yangjia.research_output").status == "pass"


def test_run_adapter_preserves_later_source_availability_in_historical_audit():
    original = decision(old_fact("dist_ma5_pct", 0.01), conviction=30)
    report = RunReport(
        run_id="late-run",
        trade_date=DAY,
        kind=JobKind.DAILY_SIGNAL,
        started_at="2026-11-29T01:00:00+00:00",
        decisions=(original,),
    )
    ctx = context_from_run(report, scope("yangjia"), "600519.SH")
    assert all(f.available_on == dt.date(2026, 11, 29) for f in ctx.facts)


def test_typed_source_records_support_annual_values_and_moat_assessments():
    from stock_desk.investor.models import MoatAssessment, MoatDimension, YearValue

    years = [YearValue(year=year, value=17, available_on=DAY) for year in range(2021, 2026)]
    assert rule(evaluate(buffett_context(roe_5y=years)), "buffett.roe_5y").status == "pass"
    assessment = MoatAssessment(
        dimensions=tuple(
            MoatDimension(
                name=name,
                score=6,
                rationale="材料支持",
                source_refs=("report:1",),
                counterevidence=("竞争风险",),
            )
            for name in ("brand", "switching_costs", "network_effects", "scale", "technology")
        )
    )
    assert (
        rule(evaluate(buffett_context(moat_dimensions=assessment)), "buffett.moat").status == "pass"
    )


@pytest.mark.parametrize("malformed", [{}, [], ["bullish"], {"stance": "bullish"}])
def test_malformed_stance_and_moat_dimension_names_are_unknown(malformed):
    check = evaluate(yangjia_context(stance=malformed), investor="yangjia")
    assert rule(check, "yangjia.conviction_cap").status == "unknown"
    from stock_desk.policy.rules import evaluate_research

    audit = evaluate_research(
        intent("observe", "yangjia"),
        yangjia_context(stance=malformed),
        get_policy(scope("yangjia")),
    )
    assert audit.status != "pass"
    ctx = buffett_context()
    dimensions = [dict(d) for d in next(f.value for f in ctx.facts if f.field == "moat_dimensions")]
    dimensions[0]["name"] = malformed
    assert (
        rule(evaluate(buffett_context(moat_dimensions=dimensions)), "buffett.moat").status
        == "unknown"
    )


@pytest.mark.parametrize("field,huge", [("current_pe", 10**400), ("conviction", 10**400)])
def test_unrepresentable_numeric_evidence_is_unknown(field, huge):
    if field == "current_pe":
        check = evaluate(buffett_context(current_pe=huge))
        assert rule(check, "buffett.valuation_anchor").status == "unknown"
    else:
        check = evaluate(yangjia_context(conviction=huge), investor="yangjia")
        assert rule(check, "yangjia.conviction_cap").status == "unknown"


@pytest.mark.parametrize(
    "stance,conviction",
    [("invalid", 30), ("neutral", 999), ("neutral", -1), ("neutral", 30.5), ({}, 30)],
)
def test_buffett_research_audit_validates_raw_output_even_with_complete_financials(
    stance, conviction
):
    from stock_desk.policy.rules import evaluate_research

    check = evaluate_research(
        intent("observe"),
        buffett_context(stance=stance, conviction=conviction),
        get_policy(scope()),
    )
    assert check.status != "pass"
    assert rule(check, "buffett.research_output").status != "pass"


@pytest.mark.parametrize(
    "ability,stance,conviction,expected",
    [
        (False, "bullish", 70, "fail"),
        (False, "neutral", 30, "fail"),
        (False, "bearish", 55, "fail"),
        (False, "pass", 0, "pass"),
        (None, "neutral", 30, "unknown"),
    ],
)
def test_buffett_research_audit_enforces_ability_circle(ability, stance, conviction, expected):
    from stock_desk.policy.rules import evaluate_research

    check = evaluate_research(
        intent("observe"),
        buffett_context(ability_circle_understood=ability, stance=stance, conviction=conviction),
        get_policy(scope()),
    )
    assert rule(check, "buffett.research_output").status == expected


@pytest.mark.parametrize(
    "started,finished",
    [
        ("2026-11-29T01:00:00+00:00", "2026-11-27T01:00:00+00:00"),
        ("invalid", "2026-11-27T01:00:00+00:00"),
        ("2026-11-27T01:00:00", "2026-11-27T01:00:00+00:00"),
    ],
)
def test_run_adapter_rejects_inconsistent_or_unusable_source_chronology(started, finished):
    original = decision(old_fact("dist_ma5_pct", 0.01), conviction=30)
    report = RunReport(
        run_id="bad-time",
        trade_date=DAY,
        kind=JobKind.DAILY_SIGNAL,
        started_at=started,
        finished_at=finished,
        decisions=(original,),
    )
    with pytest.raises(ValueError, match="availability|chronology|timestamp"):
        context_from_run(report, scope("yangjia"), "600519.SH")


@pytest.mark.parametrize(
    "field",
    ["rule_id", "action_id", "strategy_version", "checker_revision", "input_hash", "rules_hash"],
)
def test_policy_output_identifiers_reject_path_like_values(field):
    from stock_desk.investor.models import ActionCheck, RuleResult

    if field == "rule_id":
        with pytest.raises(ValidationError):
            RuleResult(rule_id="../rules", status="pass", reason="ok")
        return
    values = {
        "action_id": "a-1",
        "strategy_version": "1",
        "checker_revision": "checker-1",
        "input_hash": "abc",
        "rules_hash": "def",
        "checked_at": DAY,
        "status": "pass",
    }
    values[field] = "../forged"
    with pytest.raises(ValidationError):
        ActionCheck(**values)


def test_annual_roe_and_dividend_years_must_be_completed_before_as_of_year():
    rows = [{"year": year, "value": 17, "available_on": DAY} for year in range(2022, 2027)]
    check = evaluate(buffett_context(roe_5y=rows, dividend_years=list(range(2022, 2027))))
    assert rule(check, "buffett.roe_5y").status == "unknown"
    assert rule(check, "buffett.dividend_streak").status == "unknown"


def test_annual_roe_row_availability_must_follow_its_completed_calendar_year():
    rows = [
        {"year": year, "value": 17, "available_on": dt.date(year, 6, 30)}
        for year in range(2021, 2026)
    ]
    check = evaluate(buffett_context(roe_5y=rows))
    assert rule(check, "buffett.roe_5y").status == "unknown"


def test_action_without_source_refs_cannot_pass_common_sources():
    action = intent("observe").model_copy(update={"source_refs": ()})
    ctx = context(fact("mkt_phase", "launch"))
    check = evaluate_action(action, ctx, get_policy(scope()))
    sources = next(result for result in check.results if result.rule_id == "common.sources")

    assert sources.status == "unknown"
    assert check.status == "needs_evidence"
    assert "不代表满足入场策略门槛" in sources.reason
