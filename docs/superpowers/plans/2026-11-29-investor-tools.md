# Investor Tools and Strategy Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Give investors scoped history/state tools and deterministic, versioned strategy checks with append-only action audit and router feedback.

**Architecture:** Keep old research decisions unchanged. Introduce an independent investor domain, pure policy evaluators, a SQLite repository and scope-bound tools; adapt CLI/router to these interfaces. Evidence and results are computed by trusted host code, while qualitative assessments remain identified as judgments.

**Tech Stack:** Python 3.13, Pydantic 2, SQLite, pytest, Ruff. No new runtime dependencies.

**Workspace:** `/home/pi/.config/superpowers/worktrees/stock-desk/investor-tools`, branch `feat/investor-tools`. Reuse the existing ignored `.venv` through a symlink. All tests must run in this workspace, with temporary state stores and no real default account writes.

**Approved spec:** `docs/superpowers/specs/2026-11-29-investor-tools-design.md`.

## Task 1: Pure contracts, evidence and strategy checkers

**Files:** Create `src/stock_desk/investor/__init__.py`, `models.py`, `policy.py`, `evidence.py`; create `tests/test_investor_policy.py`.

- [x] Write deterministic behavioral tests before implementation. Use public Pydantic models and pure functions, with parameterized boundaries for Buffett and weak-to-strong. Include a minimal scope/action, a trusted evidence context, and assert blocked vs unknown vs pass; never mock a policy result.
- [x] Run `.venv/bin/python -m pytest tests/test_investor_policy.py -q` and confirm missing functionality fails before implementing.
- [x] Implement strict frozen models: identity, append event, hypothesis update, action, evidence context, rule result and action check. Stock/id formats, positive quantities, finite values and valid dates are contract constraints. Unknown versions and unknown investors fail explicitly.
- [x] Implement pure `evaluate_action` with stable rule IDs and rule manifest hash; include identity, action, as-of, facts with availability, plan and account context in canonical input hash. Model-provided checks cannot be input.
- [x] Implement Buffett seven-rule score and hard key-data requirements, qualitative evidence completeness and review_required. Use five consecutive years, four >15%, min >12%; do not count missing FCF capex as zero or nonconsecutive dividend years as continuous.
- [x] Implement weak-to-strong environment/mainline/timeline/MA5/cap checks; T0/T1/T2 are adjacent trading sessions, not calendar days. Entry restrictions do not block risk reduction. Observe results cannot authorize buy. Paused investors cannot increase risk.
- [x] Implement host-side evidence adapters for old RunReport/Decision; retain source hashes, strict boolean/numeric decoding and original evidence dates. Unprovable raw facts remain unknown. Separate investor assessments from data evidence. Include a decision audit that flags existing worker/SKILL inconsistencies without mutating old output.
- [x] Run the new test file, relevant existing contract/persona tests and Ruff on these files; inspect results and fix failures. Commit only owned files.

Illustrative public behavior to preserve (test fixtures construct the actual domain objects):

```python
first = evaluate_action(intent, context, policy)
second = evaluate_action(intent, context, policy)
assert first.input_hash == second.input_hash
assert first.results == second.results
assert evaluate_action(changed_intent, context, policy).input_hash != first.input_hash
assert any(r.status == "unknown" for r in missing_evidence_check.results)
```

Reviewer checkpoint: spec compliance first, then quality. Resolve all important findings before Task 2.

## Task 2: Append-only storage and scope-bound tools

**Files:** Create `src/stock_desk/investor/schema.py`, `store.py`, `tools.py`; modify `src/stock_desk/router/state.py`; create `tests/test_investor_tools.py`.

- [x] Write failing tests using a real temporary SQLite v1 database: upgrade preserves snapshots/requests, read-only v1 does not upgrade, missing read-only store creates no file. Cover investor/account/version isolation, visibility date, idempotent same-value writes and conflict rollback.
- [x] Write failing tool tests for notes, watch events and derived watch state, hypothesis changes, conditional plans, own review answer and action audits. Cross-scope references, future events and backdated investor writes must fail.
- [x] Run `.venv/bin/python -m pytest tests/test_investor_tools.py -q` and observe missing behavior.
- [x] Add transactional v1→v2 schema extension with immutable evidence packages and append event/action tables. Table changes and metadata version change commit together; readers accept legacy v1 without mutation. Use StateStore transaction conventions and no raw SQL access in investor-facing tools.
- [x] Add repository methods for append/query, service-assigned IDs and recorded_at, stable idempotency keys and same-scope supersession. Preserve historical rows and query by business/available date. A superseded record remains visible before its replacement is available.
- [x] Implement `InvestorTools` bound to host definition and as_of. Reads include actual imported NAV/status/requests and unknown position/cash details when unavailable. Inputs never select another identity or alter configuration/active strategy/NAV.
- [x] `check_action` resolves only trusted source records and returns policy output. `record_action` recomputes and appends its own result, including rejected attempts; it accepts no agent verdict/hash. Validate revision/cancel ownership and all referenced source identities.
- [x] Keep legacy JSONL read-only for the new flow. Project original judgments without undated outcome/lesson into historical prompts; new reflections are append-only available-date events. Replay writes use a temporary store, with no real-history backdating.
- [x] All write APIs support preview without mutating a store; previews use read-only stores when invoked by CLI. Recheck current scope/state under the write transaction before persistence.
- [x] Run new storage/tool tests plus `tests/test_router.py`; Ruff; commit owned files.

Expected invariants:

```python
assert tools.history() == tools.history()
assert tools.state().latest_snapshot is None  # no invented NAV
assert store.history(scope, yesterday) == before_replacement
assert record.check == evaluate_action(record.intent, resolved_context, policy)
```

Reviewer checkpoint: spec compliance, then quality. Use adversarial cases for future availability, conflicting references and forged action results.

## Task 3: Worker, router and command integration

**Files:** Modify `src/stock_desk/agents/base.py`, `buffett.py`, `weak_to_strong.py`, `src/stock_desk/router/models.py`, `summary.py`, `display.py`, `commands.py`, `daily.py`, `src/stock_desk/cli.py` as needed; create `src/stock_desk/investor/commands.py`; create `tests/test_investor_integration.py` and extend `tests/test_router.py`.

- [x] Write failing end-to-end tests: note→watch→plan→check→record→router JSON/Markdown, own low-return review answer, legacy report parsing and CLI write dry-runs. Use temporary paths and no network/LLM.
- [x] Reproduce the integration regressions before the follow-up fix. The successful-LLM preview created a cache file and a missing preview store ran CREATE statements.
- [x] Add optional host-bound tools to InvestorWorker, with scoped state/history prompt context. New tool flow uses safe legacy memory projection. No-tools judge callers retain existing behavior and old Decision schema; daily injects per-worker tools only after validating definitions.
- [x] Add v2 RouterReport and explicit v1 reader/adapter. Display original decisions plus scoped action audit, applicable rules, violations/unknowns and hypothesis changes; show missing integration honestly. Do not silently relabel old report versions.
- [x] Daily/offline report code reads and audits available domain records; all new writes respect --dry-run. Legacy state v1 read-only previews show absent activity without creating tables.
- [x] Register state/history/note/watch/thesis/plan/check/action-record CLI commands. Host chooses definition/account/version; role toolkit remains identity bound. JSON output is one JSON document; all write commands offer --dry-run and useful input errors. Evidence files are host imports, not investor-provided facts.
- [x] Verify original Decision and LLM/degraded evidence survive reports unchanged. Probe action blocked in ebb, future note exclusion and missing NAV→insufficient_data.
- [x] Run new integration tests, CLI help, relevant existing router/persona tests and Ruff; commit.

Reviewer checkpoint: inspect entire data path and backward compatibility, then quality. Confirm interfaces really call the checker and real storage rather than returning test fixtures.

## Task 4: Agent instructions, docs and final verification

**Files:** Create `skills/investor-tools/SKILL.md`, `docs/05-投资人工具与策略自查.md`; update `README.md`, `docs/README.md`, `docs/01-现状.md`, `docs/02-路线图.md`, `docs/03-目标形态.md`, `docs/04-router与投资人状态.md`, `skills/investor-router/SKILL.md`, persona SKILL docs and this plan.

- [x] Document actual commands using CLI --help and a temporary-store smoke run. Explain scope binding, rule verdicts, qualitative review, missing holdings/NAV, hash changes, record revisions and historical availability.
- [x] Add an investor skill: read own state/history; maintain hypotheses; prepare conditions; propose action; run checker; supply evidence or revise; record result; answer own review. Link code entry points and keep capability limits explicit.
- [x] Fix Buffett SKILL ROE table to match existing four-of-five code, distinguishing document revision from strategy version. Add checker/tool pointers to both personas without changing current decision scores.
- [x] Run full `.venv/bin/python -m pytest tests/ -q`, changed-file Ruff check/format, CLI help and temporary-store JSON/Markdown smoke. Existing lint baseline may be reported, but introduce no new lint faults.
- [x] Review Task 3 in a separate session against the approved spec and AGENTS. Regression checks cover cache creation, SQLite DDL, single-document JSON, unchanged research provenance, legacy reports and host-only imports.
- [x] Update implementation status and verified counts in docs/plan, commit, and report concrete behavior and limits. Keep full ledger/backtest alignment explicitly pending.

## Completion tracking

- [x] Task 1 contracts and pure policy, reviewed (afc5152; spec and quality; 111 relevant tests).
- [x] Task 2 scoped persistence/tools, reviewed (7de3522; spec and quality; 156 relevant tests).
- [x] Task 3 CLI/worker/router integration, reviewed.
- [x] Task 4 instructions/docs/final checks, reviewed.

### Verification results

- Full suite: 255 passed in both the feature worktree and the integration checkout, with 3 existing `akquant` Pandas deprecation warnings in each run. The initial worktree run had 243 passes and 12 Tushare skips. Starting pytest with the main checkout's environment made the existing credential available in the worktree too. The announcement-date regression uses a fixed provider response containing both available and future reports.
- Ruff check and format check passed for all 24 Python files changed since `a1e0149`.
- Temporary-store CLI smoke checked help, state, host run import, note, watch, plan, check, action preview and record, and router-report JSON/Markdown previews. A buy in ebb returned `blocked`, with the same check saved in the audit. Preview left the state file byte-for-byte unchanged and created no report output. Default account file fingerprints were unchanged.
- Live judgment persistence runs once in the daily host after the worker returns its Decision. An append failure is reported as a run error and cannot replace the successful LLM judgment with a fallback.
- The simulation ledger and matching, P0 backtest gates, P1/P2/P3 and strict-rules execution remain future work.
