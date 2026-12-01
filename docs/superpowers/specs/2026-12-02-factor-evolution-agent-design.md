# 半监督因子进化 Agent 与前瞻考察期设计

- **日期**：2026-12-02
- **状态**：待审阅（Spec Review）
- **关联文档**：`docs/01-现状.md`、`docs/02-路线图.md`、`docs/04-router与投资人状态.md`、`docs/05-投资人工具与策略自查.md`

---

## 1. 目标与范围

当前 `stock-desk` 已具备确定性的因子库（`src/stock_desk/factors/`，含种子因子、13 个候选技术因子与受控 `ExpressionFactor`）和离线前推评估引擎（`src/stock_desk/evolution/`），但“复盘提案 → 构造因子假设 → 离线评估 → 解读与跟踪 → 人工拍板”仍依赖人工手动执行 CLI。

本设计引入声明式角色 **`factor_researcher`** 与确定性前瞻考察服务 **`ProbationTracker`**，在不引入任何内置定时调度器、不修改 `router_state.sqlite3`（schema v4）与 `broker_state.sqlite3` 的前提下，将复盘后的因子调优升级为**事件驱动的半监督闭环**：

1. **提案驱动触发**：仅在 `run-harness`（`--mode daily` 或 `--mode review`）的 `review` 阶段产生新 `OptimizationProposal` 后自动触发，无新提案时零开销跳过。
2. **有界迭代与锁定终审**：宿主确定性切分 `Train / Val / Locked Holdout` 三段窗口并锁定该投资人所属候选池；`factor_researcher` 在硬预算内多轮探索并由宿主单次运行 Locked Holdout 终审。
3. **零 LLM 成本的前瞻考察期（Probation）**：通过 Holdout 的候选自动进入考察期，后续每日 `daily` 结束后由宿主确定性记录前瞻因子表现与动作反事实对照。
4. **统一汇报与人工治理**：全程由 Router 在每日报告中分档汇报进度与对比结果，同时向对应投资人注入只读参考摘要；最终是否替换策略并升级版本，始终由人工通过 `stock-desk evolution decide` 决定（保护如 `buffett` 等低频价值策略不被短期风格逆风误伤）。

### 非目标（明确排除）

- 不引入守护进程或定时任务调度。
- 不允许任何 Agent 自动将因子从 `candidate` 升级为 `active`，或修改 `policy/rules.py` 与投资人 `manifest.yaml`。
- 不为考察期创建并行影子模拟盘账户，不向 `broker_state.sqlite3` 或 `router_state.sqlite3` 写入影子委托或影子净值。

---

## 2. 整体架构、角色边界与状态机

### 2.1 新增声明式角色：`factor_researcher`

在 `src/stock_desk/roles/factor_researcher/` 下新增 `manifest.yaml`、`SOUL.md`、`SKILL.md`，通过 `src/stock_desk/roles/loader.py` 加载并受 `src/stock_desk/harness/factory.py` 工具白名单强制拦截：

- **只读输入**：读取 `router_state.sqlite3` 中对应 `request_id` 的 `OptimizationRequest` / `OptimizationProposal`、对应投资人的 `InvestorScope` 与现行绑定因子、触发复盘的 `PerformanceWindow`，以及 `evolution_state.sqlite3` 中同身份的历史实验记录。
- **受控写入**：仅允许通过封装工具向追加式 `evolution_state.sqlite3` 写入假设、探索/终审实验与解释建议。
- **硬禁止项**：禁止写入 `router_state.sqlite3` 或 `broker_state.sqlite3`；禁止修改全局 `DEFAULT_REGISTRY`；禁止自行选择评估日期区间或股票池；禁止输出 `approve` 审批动作。

### 2.2 端到端状态机

```text
[review 产生新 OptimizationProposal]
        │
        ▼  (同一轮 run-harness 内事件触发，无新提案则跳过)
[evolve: factor_researcher 探索]
  ├─ 宿主锁定 Train / Val / Locked Holdout 与所属候选池
  ├─ 最多 3 轮迭代、累计最多 6 次 Train/Val 探索实验
  ├─ 无可行候选 ──► EvolutionAdvisory(recommended_action="reject") ──► Router 汇报
  └─ 提交终审   ──► 宿主单次运行 Locked Holdout
                       ├─ fail / insufficient_data ──► 落库并由 Router 汇报
                       └─ pass ──► 自动创建 ProbationRecord(status="observing")
                                          │
                                          ▼  (后续每日 daily 结束后由宿主确定性推进)
                               [probation: 逐日反事实观察]
                                 ├─ 进行中 ──► observing（Router 紧凑报进度）
                                 ├─ 显著劣化 ──► flagged_degraded（Router 提前预警）
                                 └─ 满考察日 ──► ready_for_decision（Router 展开完整对比）
                                          │
                                          ▼  (人工执行 stock-desk evolution decide)
                               [closed: approve(+新策略版本) / reject / defer]
```

---

## 3. 核心数据模型与 `evolution_state.sqlite3` 扩展

所有新增数据均遵循项目既有的**不可变 Pydantic 模型（`EvolutionModel`）+ 追加式 SQLite 存储 + `as_of` 时点过滤**规范，全部落入独立的 `evolution_state.sqlite3`。

### 3.1 现有模型向后兼容扩展（`src/stock_desk/evolution/models.py`）

保留 `EvolutionHypothesis`、`EvolutionExperiment`、`ApprovalDecision` 原有字段与校验逻辑，仅向 `EvolutionExperiment` 追加带默认值的可选字段：

- `stage: Literal["explore", "holdout"] = "holdout"`：区分迭代探索期的 Val 实验与最终锁定的 Holdout 终审实验（已有历史记录默认视为 `holdout`）。
- `iteration: int = 1`：所属探索轮次（1..3）。
- `parent_experiment_id: str | None = None`：迭代改进的父实验 ID，形成可追溯血缘链。
- `expression_specs: tuple[ExpressionFactorDraft, ...] = ()`：记录受控 `ExpressionFactor` 的完整构造参数，保证离线与考察期均可确定性重建。

其中新增辅助契约 `ExpressionFactorDraft(EvolutionModel)`：

- `factor_id: Text`
- `factor_version: Text = "1"`
- `expression: Text`（通过现有 `ExpressionFactor` AST/列名/正窗口白名单校验）
- `financial_hypothesis: Text`（不少于 4 字符）
- `role: Literal["hard_gate", "weighted_score", "context_filter", "reference"] = "context_filter"`

### 3.2 新增领域契约（`src/stock_desk/evolution/models.py`）

1. **`FactorExplanation(EvolutionModel)`**
   - `factor_id: Text`、`factor_version: Text`
   - `economic_rationale: Text`：金融逻辑与直觉解释
   - `suitable_regime: Text`：适用市场环境
   - `invalidation_conditions: tuple[Text, ...]`：失效或证伪条件（至少 1 条）

2. **`AttemptStats(EvolutionModel)`**
   - `total_experiments: int`（>= 0）
   - `val_passed: int`（>= 0）
   - `holdout_passed: int`（>= 0）

3. **`EvolutionAdvisory(EvolutionModel)`**（因子解释与投资人评估建议）
   - `advisory_id: Text`、`request_id: Text`、`hypothesis_id: Text | None = None`、`experiment_id: Text | None = None`
   - `scope: InvestorScope`、`created_on: dt.date`
   - `factor_explanations: tuple[FactorExplanation, ...] = ()`
   - `style_fit_note: Text`：结合投资人风格的适配与逆风风险提示
   - `attempt_stats: AttemptStats`：显式暴露多重检验命中率
   - `recommended_action: Literal["observe", "reject", "defer"]`（绝不提供 `approve`）
   - `summary: Text`

4. **`ProbationRecord(EvolutionModel)`**（不可变考察期建单记录）
   - `probation_id: Text`、`experiment_id: Text`、`hypothesis_id: Text`、`advisory_id: Text`、`request_id: Text`
   - `scope: InvestorScope`、`started_on: dt.date`
   - `target_trading_days: int`（按风格默认：`buffett` = 20，`yangjia` = 10，`zuoshou` = 10；未登记角色默认 10，支持配置覆盖）

5. **`ProbationStatusEvent(EvolutionModel)`**（追加式考察状态变迁）
   - `event_id: Text`、`probation_id: Text`、`event_date: dt.date`
   - `status: Literal["observing", "flagged_degraded", "ready_for_decision", "closed"]`
   - `reason: Text`、`decision_id: Text | None = None`（仅 `closed` 时可关联 `ApprovalDecision.decision_id`）

6. **`CounterfactualDiff(EvolutionModel)`** 与 **`ProbationObservation(EvolutionModel)`**（逐日前瞻观察）
   - `CounterfactualDiff`：`ts_code: Text`、`baseline_action: Text`、`candidate_effect: Literal["would_block", "would_highlight", "rank_shift", "aligned"]`、`factor_values: dict[str, float | None]`、`reason: Text`、`horizon_days: int = 5`、`settled_on: dt.date | None = None`、`realized_return_delta: float | None = None`
   - `ProbationObservation`：`observation_id: Text`、`probation_id: Text`、`trade_date: dt.date`、`evaluated_codes: tuple[Text, ...]`、`counterfactual_diffs: tuple[CounterfactualDiff, ...] = ()`、`baseline_nav: float | None = None`、`settled_return_delta: float | None = None`、`degradation_flag: bool = False`、`notes: tuple[Text, ...] = ()`
   - 同一 `(probation_id, trade_date)` 幂等唯一；延迟收益差通过独立的追加式结算表 `evolution_probation_settlements` 记录，并在查询时严格按 `settled_on <= as_of` 投影，不覆写原观察记录，也不泄露未来价格。

### 3.3 `evolution_state.sqlite3` 存储表扩展（`src/stock_desk/evolution/store.py`）

在现有 3 张表（`evolution_hypotheses`、`evolution_experiments`、`evolution_approvals`）基础上，新增 5 张追加式表：

| 表名 | 主键 / 唯一约束 | 关键索引与用途 |
|---|---|---|
| `evolution_advisories` | `advisory_id` | 按 `request_id`、`investor`、`created_on <= as_of` 查询 |
| `evolution_probations` | `probation_id`（`UNIQUE(experiment_id)`） | 绑定通过 Holdout 的终审实验与目标考察天数 |
| `evolution_probation_observations` | `observation_id`（`UNIQUE(probation_id, trade_date)`） | 逐日前瞻信号与动作反事实对照（严格追加式不可变） |
| `evolution_probation_events` | `event_id` | 追加式状态流，按 `event_date <= as_of` 投影当前状态 |
| `evolution_probation_settlements` | `(probation_id, source_trade_date, ts_code, horizon_days)` | 追加式延迟收益差结算，回放时仅读取 `settled_on <= as_of` |

---

## 4. Harness 阶段流转、`factor_researcher` 工具面与逐日推进

### 4.1 Harness 集成（`src/stock_desk/harness/runner.py`）

- `run_harness` 新增可选参数 `evolution_db: Path | None = None`（未传时跳过所有进化与考察逻辑，现有行为零变化）。
- 参照 `_broker_workspace` 增加 `_evolution_workspace(path: Path | None, *, dry_run: bool)`：`--dry-run` 时在临时目录拷贝并操作副本，绝不污染正式 `evolution_state.sqlite3`。
- 执行顺序：
  - **`--mode daily`**：`broker.match_and_settle` → `run.daily()` → `submit_broker_orders` → `settle_paper` → **`run.advance_probations()`**（确定性，零 LLM 成本）→ `run.review()` → **`run.evolve()`**（仅当存在新提案时触发）→ `summary`。
  - **`--mode review`**：`run.review()` → **`run.evolve()`** → `summary`。
  - **`--mode premarket`**：不执行 `probation` 与 `evolve`。
- 故障隔离：`advance_probations()` 或 `evolve()` 捕获预期数据/模型/存储异常后记入 `self.errors` 并降级为 `JobStatus.DEGRADED`，不阻断主报告落盘。

### 4.2 宿主确定性三段切分与 Universe 锁定

唤醒 `factor_researcher` 前，宿主基于 `PerformanceWindow` 与 DuckDB `stock_stk_factor_pro` 交易日历（严格 `trade_date <= as_of`）确定性计算三段非重叠日期窗口：

1. **Locked Holdout**：紧邻 `as_of` 的最近 `H = max(window.intervals, 10)` 个交易日，迭代期间对 Agent 完全隐藏。
2. **Validation（Val）**：紧接 Holdout 之前的 20 个交易日，用于多轮调优反馈。
3. **Train**：紧接 Val 之前的 60 个交易日，用于样本内一致性检验。

**Universe 锁定**：固定取该投资人所属候选池（`quality_screen` / `yangjia_emotion_pool` / `zuoshou_rebound_pool`）在 `[train_start, holdout_end]` 窗口内出现的标的并集（回退到 DuckDB 可用标的受 `max_universe` 上限约束）。若有效交易日不足以形成三段非重叠切分，宿主直接落库 `insufficient_data` 摘要并跳过唤醒 Agent。

### 4.3 `factor_researcher` 受控工具面（`src/stock_desk/tools/evolution_tools.py`）

工具实例绑定到单一 `(request_id, InvestorScope)` 与宿主锁定的切分上下文，共 5 个工具：

1. `review_context() -> dict`（只读）：返回 `OptimizationRequest`、`OptimizationProposal`、投资人现行绑定因子、净值窗口、Train/Val 日期范围（不含 Holdout 明细）与同身份历史实验摘要。
2. `list_available_factors() -> dict`（只读）：返回注册表内置种子因子、13 个候选技术因子（含类别与状态），以及 `ExpressionFactor` 允许的列名和函数白名单。
3. `run_explore_experiment(kind, summary, rationale, candidate_factors, expressions, parent_experiment_id) -> dict`：
   - 强制校验预算：单条 `request_id` 最多 **3 轮迭代**、累计最多 **6 次探索实验**，超限抛出受控错误。
   - 克隆 `DEFAULT_REGISTRY` 注册临时受控 `ExpressionFactor`（强制金融假设说明，`status="candidate"`），绝不污染全局注册表。
   - 仅运行 **Train / Val** 评估，将 `stage="explore"` 实验追加落库，返回 Val IC、ICIR、覆盖率与逐项门禁结果。
4. `submit_for_holdout(experiment_id, factor_explanations, style_fit_note, recommended_action) -> dict`：
   - 单条 `request_id` 仅允许成功调用一次；宿主从已落库的探索实验重建因子，在 **Locked Holdout** 上运行唯一一次终审并落库 `stage="holdout"`。
   - 自动汇总该 `request_id` 的 `AttemptStats` 写入 `EvolutionAdvisory`。
   - 当 Holdout `verdict == "pass"` 时，宿主自动创建 `ProbationRecord` 并追加初始 `observing` 状态事件。
5. `record_no_viable_candidate(summary, style_fit_note, factor_explanations) -> dict`：
   - 当多轮探索均未通过 Val 时调用，落库 `EvolutionAdvisory(recommended_action="reject")` 并如实记录尝试总数与通过数。

### 4.4 逐日反事实推进（`src/stock_desk/evolution/probation.py`）

`ProbationTracker` 在每次 `daily` 结束后对所有当前状态为 `observing` 或 `flagged_degraded` 的考察单执行确定性推进：

1. **当日信号重算**：在克隆注册表重建考察单绑定的因子或 `ExpressionFactor`，仅使用 `trade_date <= as_of` 的证据与行情，对原投资人当日 `assigned_research` 标的逐一计算因子值。
2. **动作反事实对照**：
   - `hard_gate` / `context_filter` 因子：对照原投资人当日通过自查的 `buy` / `increase` 动作，若候选因子触发拦截记为 `would_block`；若原投资人未买入但候选因子给出强信号，记为 `would_highlight`。
   - `weighted_score` / `reference` 因子：记录候选排序与原决策的 `rank_shift` 或 `aligned`。
3. **延迟收益回填（防未来函数）**：当日只记录信号与差异；当后续真实交易日达到历史差异的 `T+5`（或 `horizon_days`）结算日时，用真实收盘价计算反事实收益差写入 `evolution_probation_settlements`（例如被 `would_block` 拦截的买入在 T+5 实际下跌 4.2%，对应 `realized_return_delta = +0.042`）。
4. **状态推进与预警**：
   - 已累计观察交易日数达到 `target_trading_days` 时，追加 `ProbationStatusEvent(status="ready_for_decision")`。
   - 已结算差异满 3 个交易日且累计反事实收益差 <= `-0.02` 时，追加 `ProbationStatusEvent(status="flagged_degraded")` 供 Router 提前预警。

---

## 5. Router 汇报、投资人只读参考与 CLI 衔接

### 5.1 Router 汇报结构（`router/models.py`、`tools/router_tools.py`、`router/display.py`）

- 在 `RouterReport` 新增可选字段 `evolution_summary: EvolutionReportSummary | None = None`（未挂载 `evolution_db` 时为 `None`），向后兼容现有 JSON 序列化与测试。
- `compact_report()` 新增 `evolution` 紧凑块，包含：
  - `recent_advisories`：本次/近期 `EvolutionAdvisory` 摘要（`request_id`、`investor`、`attempt_stats`、因子金融解释、Holdout 指标、`recommended_action`）。
  - `probations`：按状态分档：
    - `observing`：紧凑进度行（已完成 `X / N` 交易日、累计 `would_block` / `would_highlight` 次数、已结算累计收益差）。
    - `ready_for_decision` / `flagged_degraded`：完整对比块（原方案同期模拟盘净值变化、候选方案逐日反事实明细、风格适配提示如 `buffett` 短期逆风背景、以及待执行的 `stock-desk evolution decide <experiment_id> --action approve|reject|defer ...` 命令提示）。
- `router/display.py` 在生成的 Markdown 报告中新增「因子进化与考察期进展」章节（无记录时省略），与 JSON 保持同源。

### 5.2 投资人只读参考（`src/stock_desk/tools/investor_tools.py`）

- `InvestorTools` 新增可选参数 `evolution_store: EvolutionStore | None = None`。
- `ToolState` 新增只读字段 `evolution_advisories: tuple[dict, ...] = ()`，仅投影同 `InvestorScope`、已通过 Holdout 且状态为 `observing` / `ready_for_decision` 的最近 3 条摘要（严格 `created_on <= as_of`）。
- 硬边界：候选因子绝不进入 `factor_sheet`，不参与 `check_action` 策略规则重算，投资人工具白名单无任何 `evolution` 写入接口。

### 5.3 CLI 衔接（`src/stock_desk/cli.py`、`src/stock_desk/evolution/commands.py`）

- `stock-desk run-harness`：新增可选参数 `--evolution-db <path>`。
- `stock-desk evolution list`：在树状输出中追加尝试统计（`attempts=val/total`）与考察期状态（`observing X/N`、`flagged_degraded`、`ready_for_decision`、`closed`）。
- `stock-desk evolution decide`：记录 `ApprovalDecision` 时，若该 `experiment_id` 存在活跃考察单，宿主自动在同一事务内追加 `ProbationStatusEvent(status="closed", decision_id=...)` 收口；`approve` 仍强制要求显式递增 `--new-strategy-version`。

---

## 6. 测试与验证计划

所有测试均使用临时 SQLite 与临时 DuckDB，禁止修改默认 `data/router_state.sqlite3` 与 `data/evolution_state.sqlite3`：

1. **契约与追加式存储测试**（`tests/test_evolution_agent_models.py`）：
   - 校验 `EvolutionAdvisory`、`ProbationRecord`、`ProbationObservation`、`ProbationStatusEvent` 不可变与字段约束（拒绝 `approve` 作为 `recommended_action`）。
   - 校验 `(probation_id, trade_date)` 幂等性、`as_of` 时点过滤及结算记录不泄露未来日期。
2. **三段切分、预算与防泄漏测试**（`tests/test_evolution_tools.py`）：
   - 校验宿主确定性 `Train / Val / Locked Holdout` 非重叠切分与 universe 锁定。
   - 校验 3 轮迭代 / 6 次探索硬上限、克隆注册表隔离、Holdout 仅允许单次终审，以及预算耗尽走 `record_no_viable_candidate`。
3. **逐日反事实考察测试**（`tests/test_probation_tracker.py`）：
   - 校验当日因子重算、`would_block` / `would_highlight` 生成、T+5 延迟收益差回填（防未来函数）、满考察日自动转 `ready_for_decision`、持续劣化触发 `flagged_degraded`，以及 `evolution decide` 自动追加 `closed`。
4. **Harness 端到端与权限隔离测试**（`tests/test_harness_evolution.py`，注入 mock 模型）：
   - `review` 无新提案时零开销跳过 `evolve`；有新提案时自动触发 `factor_researcher` 并创建考察单。
   - `factor_researcher` 白名单拦截越权工具调用。
   - `--dry-run` 仅操作临时副本，不修改正式 `evolution_db`。
   - 投资人 `state()` 仅可见同身份只读摘要，不影响 `factor_sheet` 与 `check_action`。
   - Router `compact_report()` 与 JSON/Markdown 报告按 `observing` 与 `ready_for_decision` 正确分档输出。
5. **全量回归与代码检查**：
   - `.venv/bin/python -m pytest tests/ -q`
   - `.venv/bin/ruff check src tests`
   - `.venv/bin/ruff format --check src tests`
