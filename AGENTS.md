# stock-desk

## 项目方向与阅读入口

目标是多策略投资人的每日预案、操作记录、独立模拟账户和按需回测闭环。
顶层 Router 汇总并向用户报告。研究员提供证据，投资人形成判断、管理自身研究记录并回应复盘。Deep Agents 通过 `src/stock_desk/harness/` 编排声明式角色，确定性规则、存储和模拟盘账本独立运行。

- 修改功能前先读 `docs/01-现状.md` 和 `docs/02-路线图.md`，区分已实现与规划。
- 修改角色、权限、执行或账户边界时读 `docs/03-目标形态.md` 和 `GLOSSARY.md`。
- 修改汇总、净值状态或低收益追问时读 `docs/04-router与投资人状态.md`。
- 修改投资人工具或策略自查时读 `docs/05-投资人工具与策略自查.md`（历史设计背景在 `docs/superpowers/specs/`）。
- 修改模拟盘订单、撮合、出入金、成交或收盘估值时读 `docs/06-模拟盘账本与闭环.md`。
- 修改投资人或研究员时读 `src/stock_desk/roles/<role>/manifest.yaml`、`SOUL.md`、`SKILL.md` 与适用的 `src/stock_desk/policy/` 规则。参考仓库仅作设计资料。

<!-- codebase-memory-mcp:start -->
For structural codebase exploration, use the installed `codebase-memory` skill.
<!-- codebase-memory-mcp:end -->

## 代码结构地图

- `src/stock_desk/contracts.py`：核心基础契约（`DbEvidence` / `KbClaim` / `FilterHit` / `AnalysisBrief` / `Decision` / `RunReport`）。
- `src/stock_desk/roles/`：纯声明式角色包（`router/`、`researcher/`、`buffett/`、`yangjia/`、`zuoshou/` 的 `manifest.yaml` + `SOUL.md` + `SKILL.md`）与 `loader.py`。
- `src/stock_desk/tools/`：按角色物理隔离的工具面（`research_tools.py`、`investor_tools.py`、`investor_commands.py`、`router_tools.py`）。
- `src/stock_desk/harness/`：Deep Agents 编排层（`model.py` 模型解析、`factory.py` 角色装配与白名单校验、`runner.py` 阶段推进）。
- `src/stock_desk/research/`：确定性行情、候选池、情绪周期、题材主线、财报、舆情与宏观数据。
- `src/stock_desk/factors/`：面向对象因子库（`FactorSpec` / `Factor` / `FactorObservation` / `FactorRegistry` / `FactorEvaluator`、`builtin` 种子因子、以及 `AkQuantFactorAdapter` 对接 `akquant` 回测与投资人 `FactorCitation` 宿主校验）。
- `src/stock_desk/evolution/`：反思后策略/因子进化层（`EvolutionHypothesis` / `EvolutionExperiment` / `EvolutionGate` / `ApprovalDecision`、`EvolutionStore` 独立追加式存储与 `EvolutionService` 离线前推评估和独立审阅治理）。
- `src/stock_desk/policy/`：按 `policy_id` 与策略版本注册的确定性策略规则（`rules.py`）和证据适配（`evidence.py`）。
- `src/stock_desk/investor/models.py`：投资人作用域、研究事件、预案、动作意图与审计契约。
- `src/stock_desk/store/`：单版本 SQLite schema（v4）、追加式事件/证据存储与时点查询（`schema.py`、`sqlite.py`、`repository.py`）。
- `src/stock_desk/ledger/`：宿主模拟盘账本（出入金、模拟成交、T+1/资金/持仓校验、收盘盯市估值）。
- `src/stock_desk/broker/` 提供宿主模拟盘委托、现金及股份预留、限价撮合和交割回执，使用独立追加式 SQLite 存储。
- `src/stock_desk/router/`：收益健康评估、低收益追问、汇总与 DisplaySkill（`models.py`、`health.py`、`summary.py`、`display.py`、`commands.py`）。
- `src/stock_desk/backtest/engine.py`：按需回测预留的 `akquant` 薄封装。
- `src/stock_desk/cli.py` 提供统一 CLI 入口（`run-harness`、`router-report`、`factors`、`evolution`、`investor-*`、`ledger`、`broker`、`performance-import`、`review-*`）。
- `skills/`：面向宿主 agent 的操作技能说明（`investor-router/SKILL.md`、`investor-tools/SKILL.md`、`stock-desk-ops/SKILL.md`）。

## 必须保持的领域边界

- 研究判断、条件预案、动作意图、实际成交和净值分别建模。`bullish` 不能直接生成买入；条件预案必须包含观察条件与失效条件。
- 身份使用投资人、账户、策略版本；模拟盘与回测分开。策略规则变动显式升级版本，历史记录保留原版本；人格文档修订号不等于策略版本。
- 数据事实 `DbEvidence`、模型经验 `KbClaim`、筛选结果 `FilterHit` 分开。证据缺失保留未知；LLM 未调用或失败保留降级原因。
- 历史回放只读取当时已可用的信息，包含财报公布时间、复盘回答和记忆的可用时间。事后复盘以新增记录表达，保留原判断。
- 收益状态只使用同身份的模拟盘单位净值，缺样本明确显示不足。旧回测缺策略闸门，不能证明现行投资人策略的绩效。
- 优化提案只记录；激活新策略版本与修改规则由独立审阅流程决定。
- 代码实现优先对象设计，拒绝每次新功能增加游离代码。

## 角色工具面

新增工具必须满足以下约束。角色工具白名单与执行拦截均在 Harness 中生效。

- 给投资人注入绑定其身份的工具接口，读取自身历史、当前状态和待办，追加预案、研究笔记、动作审计与复盘；共享行情和研究证据只读。
- 投资人权限止于自己的命名空间。跨投资人写入、覆写历史、修改活动策略或直接填写账户净值不属于投资人工具权限；现金、持仓和净值由账本服务计算。
- 投资人用规范化脚本检查动作与策略的一致性。检查输入须包含结构化动作、证据和适用策略版本；输出须含稳定规则编号、通过/违反/未知、原因和证据引用。
- 自查由代码重算，并绑定原始输入与规则版本；模型自称“符合策略”不能代替检查。人格投资人保留有证据的定性判断，严格规则投资人逐条执行；两者均遵守策略硬约束。
- 投资人可以修订自己的动作、补充证据并重新检查；每次检查和修订保留来源链。缺证据不能伪装成检查通过。

## 验证与交付

在仓库根目录使用 `.venv/bin/python -m pytest tests/ -q`；CLI 使用 `PYTHONPATH=src .venv/bin/python -m stock_desk.cli`。
修改的 Python 文件运行 `.venv/bin/ruff check src tests` 与 `.venv/bin/ruff format --check src tests`。
账户、权限、时间边界和策略规则的变更应有确定性测试；样本使用临时数据库，默认 `data/router_state.sqlite3` 保持不被测试修改。
交付时同步文档的实现状态、验证结果和仍未接入的边界。
Harness 冒烟使用注入模型或明确配置的模型，指定临时 `--state-db`。SQLite 使用当前单版本 schema（v4），测试禁止修改默认数据库。
