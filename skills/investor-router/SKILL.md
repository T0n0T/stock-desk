---
name: investor-router
description: Use when preparing daily research plans, consolidating investor judgments, reviewing strategy or paper-account performance, or routing a low-return review to its matching investor.
---

# Investor Router

Use the top-level router to assemble one date-bounded view for each independent investor. Keep market facts, model claims, strategy opinions, paper-account returns, backtests, and proposals distinct.

## Daily report

1. Read the matching `data/runs/<date>_<run-id>.json` and build a `RunReport`.
2. Run `PYTHONPATH=src .venv/bin/python -m qr.cli router-report --run <run.json>` to combine it with paper NAV, investor definitions, and optional conditional plans.
   Use `--dry-run` for read-only historical replay; use `--investors-file` for that date's account, mode, and strategy-version definitions. Old runs do not identify their own strategy version.
   Live `daily` configurations must match every registered worker's identity, mode, and strategy version; account and review policy remain configurable.
3. Review the generated Markdown or JSON. RouterReport v2 adds scoped watchlists, conditions, thesis changes and rule results. Keep each investor section even when candidates or account samples are absent. Read older reports with `qr.router.models.parse_router_report()`.
4. Label a missing or stale NAV window `insufficient_data`; never substitute decision hit-rate or individual stock return for account NAV.
5. Present a conditional plan when the investor supplies observation and invalidation conditions. Apply the [investor-tools skill](../investor-tools/SKILL.md) when routing a plan, intent, strategy check or audit to its investor. Keep all records in the bound account and strategy version.

## Strategy review

When status is `needs_review`, keep the generated question attached to its investor, strategy version, account, evidence window, and source run. From the repository root, run `PYTHONPATH=src .venv/bin/python -m qr.cli review-prompt <request-id>` with the same `--state-db` used for the report.

Resolve the request's mode using the matching date's investor configuration. For persona investors, load `src/qr/agents/personas/<investor>/{SOUL,SKILL}.md`; for strict rules, supply the exact versioned rules. Pass the question, original run, and cited NAV sources to that investor. If its worker or evidence is unavailable, report the pending request and missing input rather than inventing a response. The CLI exports a prompt; it does not automatically invoke a worker or an LLM.

When the host exposes bound tools, have the investor respond through `InvestorTools.respond_review()` or `investor-answer`. For the host import workflow, save an actual investor response as a JSON `OptimizationProposal` and record it with `PYTHONPATH=src .venv/bin/python -m qr.cli review-answer <file> --state-db <db>`. Use the real request identity and answer date; then regenerate the report to show the response.

A proposal is a candidate for human review. Preserve the existing strict rules while the proposal is evaluated. Any accepted strategy change must be versioned and independently tested; the router never edits a worker's strategy on the investor's behalf. Existing open requests are reused rather than repeated.

## Evidence and presentation

- Show account return only from same-account, same-strategy-version paper NAV snapshots, with the latest snapshot exactly on the report date. Backtest snapshots stay separate, including profitable backtests when paper NAV is missing.
- Preserve database citations, `kb_claims`, LLM/degradation markers, and run errors in the report.
- A return threshold triggers a review conversation; it does not establish statistical failure or authorize a strategy change.
- Do not convert a report into an order, position size, or trade execution instruction.

Input examples and state semantics: [router guide](../../docs/04-router与投资人状态.md).
