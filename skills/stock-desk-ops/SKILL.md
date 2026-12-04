---
name: stock-desk-ops
description: Use when running multi-day historical backfills or replays, handling review_required trade audit checkpoints, or presenting tacit-approval orders and post-market reports to the operator.
---

# Stock-Desk 运维回放与人工复核流程

面向宿主运维代理的操作规程，覆盖跨交易日历史回放、盘前/盘后闭环执行、`review_required` 人工复核断点与向用户汇报的固定格式。

## 核心原则

- **严格按交易日顺序推进**：必须从本地 DuckDB（`stock_stk_factor_pro`）提取真实交易日历逐日推进，禁止跳日或并行写同一状态库。
- **时点隔离与备份**：多日连续写入前先备份目标 SQLite（`router_state.sqlite3`、`broker_state.sqlite3`、`evolution_state.sqlite3`）；历史日期写入需显式传 `--temporary-replay`（或使用独立临时库测试）。
- **默许提交 + 人工异议闸门**：硬规则全部通过但软规则（如自由文本观察/失效条件）为 `unknown` 的 `review_required` 交易审计，可通过 `--tacit-review-approval` 自动提交委托（附带默许复核留痕）；多日回放时配合 `--pause-on-review-required`，一旦当日产生 `review_required` 交易审计立即暂停（退出码 `2`）并向用户汇报，等待确认或异议后再继续下一交易日。

## 单日与多日回放标准闭环

每个交易日 $T$ 按以下四步执行：

1. **生成当日不复权行情文件（供撮合 T-1 挂单）**：从 `stock-cache.duckdb` 的 `stock_stk_factor_pro` 导出当日存在有效 `working` 挂单标的的不复权 `open`、`high`、`low`、`close`、`volume`（以及可用的涨跌停字段）为 JSON。
2. **盘前复核（`--mode premarket`，有未结案预案、持仓或挂单时执行）**：
   ```bash
   PYTHONPATH=src .venv/bin/python -m stock_desk.cli run-harness \
     --date <T> --mode premarket \
     --state-db <state.sqlite3> --broker-db <broker.sqlite3> --temporary-replay
   ```
   投资人结合隔夜外盘与财联社电报复核昨日预案；若将预案标为 `deferred` / `invalidated` 或提交 `cancel` 审计，宿主自动撤销对应未成交买单。
3. **盘后投研、撮合与委托提交（`--mode daily`）**：
   ```bash
   PYTHONPATH=src .venv/bin/python -m stock_desk.cli run-harness \
     --date <T> --mode daily \
     --state-db <state.sqlite3> --broker-db <broker.sqlite3> --evolution-db <evolution.sqlite3> \
     --market-bars-file <bars_T.json> \
     --submit-broker-orders --tacit-review-approval --pause-on-review-required \
     --temporary-replay
   ```
   - 若未指定 `limit_price`（市价开盘单），买单按板块涨停幅（主板 10%、创业/科创 20%、北交所 30%）预留现金上限，并于下一交易日开盘价 `open` 撮合（一字涨跌停或停牌不成交）。
   - 若退出码为 `2`，表示当日触发了 `review_required` 交易审计，**立即停止后续交易日循环**并按下方格式向用户汇报。
4. **收盘盯市估值（`ledger mark-to-market`）**：对每一位启用投资人执行当日收盘估值（使用当日不复权 `close`），更新 `paper` 单位净值快照后再进入 $T+1$。

## `review_required` 断点处置（退出码 2）

暂停后向用户清晰展示待复核交易并等待指令，用户有三种处置路径：

- **默许/确认继续**：用户无异议或确认执行，直接从下一交易日 $T+1$ 继续推进（挂单将在 $T+1$ 开盘/盘中按行情撮合）。
- **否决/撤单**：用户反对某笔 `review_required` 委托，使用宿主命令撤销挂单并释放预留资金/股份：
  ```bash
  PYTHONPATH=src .venv/bin/python -m stock_desk.cli broker cancel \
    --investor <investor> --date <T> --order-id <order_id> \
    --broker-db <broker.sqlite3> --state-db <state.sqlite3> --reason "人工复核否决"
  ```
- **修订参数**：用户要求调整数量或限价，由对应投资人提交引用原 `action_id` 的新动作审计后重新提交委托。

## 向用户汇报 `review_required` 的固定格式

触发断点或每日汇报存在待复核交易时，按以下结构向用户展示，确保用户可在一条回复内完成判断：

1. **待复核交易清单（按投资人分组）**：
   - 投资人 / 账户 / 策略版本、标的代码与名称、动作方向（`buy` / `increase` / `reduce` / `exit`）、数量、价格条件（限价金额或「次日开盘价执行」）、预留资金/股份及委托单号 `order_id`。
   - **硬规则结论**（全部通过）与 **待人工核实的软规则项**（如 `common.plan_conditions` 观察/失效条件原文、`buffett.qualitative_review` 护城河与能力圈依据）。
   - **核心数据证据摘要**（直接列出驱动本次动作的关键指标数值与来源，不混入模型常识）。
2. **账户与持仓影响**：当前可用现金、预留后剩余现金、现有持仓与单位净值快照。
3. **操作提示**：明确告知「如无异议将按默许规则在下一交易日按条件撮合；如需否决或修改请直接回复对应标的/单号」。

## 常见错误与红线

- **禁止跳过收盘估值**：未执行 `ledger mark-to-market` 直接跑下一日，会导致单位净值窗口缺失或收益状态失真。
- **禁止在测试或临时演练中指向默认库**：临时验证一律使用 `/tmp/opencode/` 下的临时 SQLite，保持 `data/router_state.sqlite3`、`data/broker_state.sqlite3` 与 `data/evolution_state.sqlite3` 仅记录正式运维运行结果。
- **关联技能**：需要生成每日聚合视图或发起低收益追问时使用 `investor-router`；需要代理投资人操作研究记录、预案状态或动作自查时使用 `investor-tools`。
