---
name: investor-tools
description: Use when an investor maintains its own research history, watchlist, hypotheses or conditional plans, checks a proposed action against its strategy, records an action audit, or answers its own performance review.
---

# Investor Tools

Use the host-bound `InvestorTools` for the assigned investor, account and strategy version. The host chooses the binding and imports dated source evidence. Load the matching persona's SOUL/SKILL for investment reasoning; the checker supplies executable discipline.

1. Read `state()` and `history(ts_code)` before proposing an action. Report missing holdings, cash or NAV as unknown. Use `assigned_research()` for the current brief and source references.
2. Maintain notes, watch events and thesis reviews with source references. Save ability-circle and moat judgments with `save_assessment()`; they remain qualitative assessments. Financial facts come from host evidence packages.
3. Save a same-date conditional plan using a visible run/decision reference, observation conditions and invalidation conditions. Keep returned event IDs for later references.
4. Propose an explicit action and run `check_action()` with current source and plan references. Inspect applicable rules, reasons and evidence. An observe check applies only to observe. An old result is stale after any action, evidence, date, account or rule change.
5. Supply missing evidence through the host, revise your own plan/judgments, or revise the action and check again. `blocked` and `needs_evidence` are unresolved; `review_required` identifies qualitative or text conditions still requiring judgment. `pass` covers only the listed checks.
6. Record the intended action with `record_action()`. The service recomputes the check and saves its exact input; blocked attempts can be recorded for review. Use the same idempotency key only for the same request. Revise/withdraw through a new record referencing the previous action.
7. Answer a pending request from `state()` with `respond_review()`: explain causes, propose changes and give a validation plan. An answer records a candidate; activation requires a separately versioned strategy change.

These tools record research and intent, without producing fills or account equity. They grant access to the bound namespace through a Python capability interface; arbitrary shell/database access is a separate host capability. Inside `run-harness`, Deep Agents exposes the bound tools per stage; outside the harness, the host invokes the Python interface or CLI directly.

Read the [tool guide](../../docs/05-投资人工具与策略自查.md) for CLI usage, source imports, archived inputs, historical previews and verdict semantics. For exact interfaces, read [InvestorTools](../../src/qr/tools/investor_tools.py) and the [strategy checker](../../src/qr/policy/rules.py).
