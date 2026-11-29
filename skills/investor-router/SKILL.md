---
name: investor-router
description: Use when preparing daily research plans, consolidating investor judgments, reviewing strategy or paper-account performance, or routing a low-return review to its matching investor.
---

# Investor Router

Use the top-level router to assemble one date-bounded view for each independent investor. Keep market facts, model claims, strategy opinions, paper-account returns, backtests, and proposals distinct.

## Daily report

1. Run `PYTHONPATH=src .venv/bin/python -m qr.cli run-harness --date YYYY-MM-DD` to delegate research and decisions for the selected roles. Use `--dry-run` to run in a temporary state copy.
2. Use `router-report --run <run.json>` when the current `RunReport` already exists. Pass `--investors-file` to load a dated definition for offline aggregation.
3. Review the Markdown or JSON. Keep each investor section when candidate or NAV samples are absent.
4. Label a missing or stale NAV window `insufficient_data`; never substitute decision hit-rate or individual stock return for account NAV.
5. Present a conditional plan when the investor supplies observation and invalidation conditions. Apply the [investor-tools skill](../investor-tools/SKILL.md) when routing a plan, intent, strategy check or audit to its investor. Keep all records in the bound account and strategy version.

## Strategy review

When status is `needs_review`, keep the generated question attached to its investor, strategy version, account, evidence window, and source run. From the repository root, run `PYTHONPATH=src .venv/bin/python -m qr.cli review-prompt <request-id>` with the same `--state-db` used for the report.

Run `run-harness --mode review --date YYYY-MM-DD` to delegate each pending request to its bound investor role. For manual handoff, use the role package at `src/qr/roles/<investor>/` and the policy registered for the request's strategy version. Include the question, source run, and cited NAV window. Report pending requests and missing evidence.

When the host exposes bound tools, have the investor respond through `InvestorTools.respond_review()` or `investor-answer`. For the host import workflow, save an actual investor response as a JSON `OptimizationProposal` and record it with `PYTHONPATH=src .venv/bin/python -m qr.cli review-answer <file> --state-db <db>`. Use the real request identity and answer date; then regenerate the report to show the response.

A proposal is a candidate for human review. Preserve the existing strict rules while the proposal is evaluated. Any accepted strategy change must be versioned and independently tested; the router never edits a worker's strategy on the investor's behalf. Existing open requests are reused rather than repeated.

## Evidence and presentation

- Show account return only from same-account, same-strategy-version paper NAV snapshots, with the latest snapshot exactly on the report date. Backtest snapshots stay separate, including profitable backtests when paper NAV is missing.
- Preserve database citations, `kb_claims`, LLM/degradation markers, and run errors in the report.
- A return threshold triggers a review conversation; it does not establish statistical failure or authorize a strategy change.
- Do not convert a report into an order, position size, or trade execution instruction.

Input examples and state semantics: [router guide](../../docs/04-router与投资人状态.md).
