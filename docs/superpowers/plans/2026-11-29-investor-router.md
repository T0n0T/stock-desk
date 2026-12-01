# Investor Router Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task in this session. Steps use checkbox syntax for tracking.

**Goal:** 汇总现有投研产物，定义投资人状态并持久化低收益优化追问。

**Architecture:** Pydantic 领域模型与确定性状态评估独立于网络。SQLite 保存净值和追问事件；router 合并旧 RunReport，展示 skill 消费同一 RouterReport。

**Tech Stack:** Python 3.13、Pydantic 2、标准库 sqlite3、pytest。

## 文件职责

| 文件 | 职责 |
|---|---|
| `src/stock_desk/router/models.py` | 投资人、预案、收益快照、状态、追问、提案与汇总契约 |
| `src/stock_desk/router/state.py` | SQLite 事务、快照幂等、按日期查询、请求与回答 |
| `src/stock_desk/router/health.py` | 无 IO 的窗口评估 |
| `src/stock_desk/router/summary.py` | 运行结果汇总、追问生成与状态落盘 |
| `src/stock_desk/router/display.py` | DisplaySkill 抽象、Markdown/JSON 实现 |
| `src/stock_desk/router/commands.py` | 离线 CLI 适配与文件校验 |
| `src/stock_desk/cli.py` | 注册 router-report、performance-import、review-prompt、review-answer |
| `src/stock_desk/agents/base.py` | 投资人策略版本与模式声明 |
| `skills/investor-router/SKILL.md` | 顶层 agent 调用和展示流程 |
| `tests/test_router.py` | 领域与仓储、汇总、CLI 回归 |
| `docs/04-router与投资人状态.md` | 运行方法、输入格式、边界 |

## Task 1: 领域与持久化

- [x] 写失败测试，验证非法/未知版本、非有限数、冲突导入、来源隔离和历史请求。
- [x] 运行 `.venv/bin/python -m pytest tests/test_router.py -q`，确认缺失模型或仓储导致失败。
- [x] 实现上述契约和 SQLite 事务。快照唯一键为投资人/账户/版本/来源/日期，回答只允许匹配请求。
- [x] 同一命令通过后提交。

核心调用约定：

```python
with StateStore(db_path) as store:
    store.import_snapshots(snapshots)
    rows = store.snapshots(definition, as_of)
    reviews = store.requests(definition, as_of)
```

## Task 2: 状态与汇总

- [x] 写失败测试覆盖 21 个快照、20 间隔、同版本模拟盘、陈旧和缺失快照、零净值起点、暂停。
- [x] 写失败测试覆盖未回答去重、回答后冷却、历史不读取未来回答、跨投资人/版本预案拒绝、预览无写入。
- [x] 实现 `evaluate_health(definition, snapshots, as_of)` 与 `build_report(run, definitions, store, plans=(), persist=True)`。
- [x] 运行 `.venv/bin/python -m pytest tests/test_router.py -q`。

验收断言：

```python
assert report.investors[0].status.state == "needs_review"
assert first_request.request_id == repeated_request.request_id
assert past_request.proposal is None
```

## Task 3: 展示与 CLI

- [x] 写失败测试：旧 RunReport 离线汇总，两位投资人即使无候选仍显示；证据、知识与降级原因保留。
- [x] 实现 Markdown/JSON DisplaySkill、离线 report/import/prompt/answer CLI。默认 daily 同时产出 router 汇总，dry-run 不写状态。
- [x] 运行 `.venv/bin/python -m pytest tests/test_router.py tests/test_contracts.py tests/test_personas.py -q`。
- [x] 用已有 `data/runs/2026-11-27_daily-3c9e4e89075e.json` 生成真实汇总产物并审阅。

## Task 4: skill、文档与最终验证

- [x] 编写仓库内 skill，说明由顶层 agent 将优化问题交给对应投资人；回复保存为提案，规则修改单独验证。
- [x] 补齐 JSON 输入示例和操作方法；在 docs 入口标明新的优先级和旧 P0 缺口。
- [x] 执行新测试、现有离线核心测试、ruff 与全量测试；记录外部服务测试失败或跳过情况。
- [x] 审阅最终 diff，确认无旧 RunReport schema 或投资判断规则变更；提交并报告产物与局限。

## Validation record

- `.venv/bin/python -m pytest tests/ -q`: **129 passed**, 3 existing `Pandas4Warning` warnings from `akquant`.
- Ruff check and format check pass for `src/stock_desk/router/{models,state,health,summary,display,commands}.py`, `src/stock_desk/cli.py`, `src/stock_desk/agents/base.py`, and `tests/test_router.py`. Existing `daily.py` and strategy workers retain 11 pre-existing lint findings (broad exception handling, unused import, string concatenation, and integer cast) and legacy formatting; these files are not reformatted in full.
- `git diff --check` is clean. `skills/investor-router` passes the skill validator.
- All four JSON examples in the router guide validate against their domain models. The existing 2026-11-27 run produces `data/reports/2026-11-27_62d6f0240849.{json,md}`; both investors correctly report missing paper NAV, with no fabricated returns or review requests.
- Read-only review found and verified fixes for ambiguous request IDs, daily JSON output, preview memory writes, and live worker version/mode labeling. Final focused configuration checks: 6 passed.
