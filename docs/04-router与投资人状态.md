# 顶层 router 与投资人状态

设计背景见 [已批准设计](superpowers/specs/2026-11-29-investor-router-design.md)。
顶层汇总通过 `stock_desk.cli run-harness` 随日运行生成，也可用当前 `RunReport` 离线汇总。Deep Agents 编排角色，Python/Pydantic 与 SQLite 管理结构化状态。

## 命令

在仓库根目录运行：

```bash
PYTHONPATH=src .venv/bin/python -m stock_desk.cli run-harness --date 2026-11-27 --state-db /tmp/stock-desk-preview.sqlite3 --dry-run
PYTHONPATH=src .venv/bin/python -m stock_desk.cli router-report --run run.json --state-db /tmp/stock-desk-preview.sqlite3 --dry-run
PYTHONPATH=src .venv/bin/python -m stock_desk.cli performance-import data/nav.json
PYTHONPATH=src .venv/bin/python -m stock_desk.cli review-prompt review-ID
PYTHONPATH=src .venv/bin/python -m stock_desk.cli review-answer proposal.json
```

`router-report` 与 `run-harness` 均支持 `--format json`、`--state-db`、`--output-dir` 和 `--dry-run`。`router-report` 还接受 `--investors-file` 和 `--plans-file`。默认 Markdown，落盘同时包含 JSON 和 Markdown。
`--format json` 的标准输出为单个 JSON 文档。状态库默认 `data/router_state.sqlite3`，产物在
`data/reports/<日期>_<run_id摘要>.{json,md}`，汇总内嵌 `source_run`。已有旧状态库需通过 `--state-db` 切换到新库。

`router-report --dry-run` 只读状态库、不创建状态库或产物；可能显示尚未落盘的预览追问。
`run-harness --dry-run` 在一次性 SQLite 副本中执行并调用模型，源库和报告目录保持原样。
离线只读回放使用 `router-report --dry-run`。同一运行重新汇总会覆盖其汇总文件，原始运行不变。

## 收益快照

`performance-import` 接收 JSON 数组，例如 `data/nav.json`：

```json
[
  {
    "investor": "buffett",
    "strategy_version": "1",
    "account_id": "buffett-paper",
    "trade_date": "2026-11-27",
    "unit_nav": 0.98,
    "cash": 50000,
    "equity": 98000,
    "source": "paper",
    "source_ref": "paper-ledger:2026-11-27"
  }
]
```

这里使用示例数据。宿主可通过 [模拟盘账本](06-模拟盘账本与闭环.md) 生成出入金调整后的 `unit_nav`。
导入已有快照时，由其数据来源计算 `unit_nav`。
收益为窗口终点单位净值 / 起点单位净值 - 1。现金与总权益仅展示，当前命令不推算成交或账户资金。
同一投资人/账户/版本/来源/日期重复导入同值为幂等，冲突会拒绝整个导入批次。
回测记录可标记 `source: backtest`，只归档，不参与模拟盘状态。

## 投资人配置

内置定义使用注册投资人、`strategy_version = "1"`、`mode = "persona"`，账户为
`buffett-paper`、`yangjia-paper` 和 `zuoshou-paper`。策略规则修改后应显式升级版本，收益从新版本重新积累。
旧 RunReport 没有策略版本元数据；离线汇总使用传入定义的版本，无法从历史 JSON 自动推断版本。
重放旧版本时必须提供当时的投资人定义，不能把当前定义当成历史版本证明。

`run-harness` 从 `roles/` 清单加载策略版本及模式，默认覆盖所有投资人。通过 `--investor` 选择单个或多个角色。
历史 `router-report` 可显式传入当时的定义，包括尚未注册的严格规则投资人；该命令只做汇总。

`--investors-file investors.json` **替代**内置列表，需覆盖原运行中的每位投资人，例如：

```json
[
  {
    "investor": "buffett",
    "display_name": "巴菲特",
    "mode": "persona",
    "strategy_version": "1",
    "account_id": "buffett-paper",
    "review_policy": {
      "window_size": 10,
      "max_window_days": 30,
      "return_threshold": 0,
      "cooldown_days": 14
    },
    "paused": false
  },
  {
    "investor": "yangjia",
    "display_name": "炒股养家",
    "mode": "persona",
    "strategy_version": "1",
    "account_id": "yangjia-paper"
  },
  {
    "investor": "zuoshou",
    "display_name": "作手新一",
    "mode": "persona",
    "strategy_version": "1",
    "account_id": "zuoshou-paper"
  }
]
```

未来量化投资人可增加 `investor: stock_select`、`mode: strict_rules`、独立账户和规则版本。
此处定义其状态/汇总边界，不会自动安装或执行 stock-select。更长观察窗口需要相应增大 `max_window_days`。

## 状态与追问

默认要求 11 个快照、10 个估值间隔，窗口跨度不超过 30 个自然日，**最新快照必须等于报告日期**。按每日收盘估值理解，10 个间隔约为两周交易日。当前按已记录的快照计数，尚未使用交易日历校验每个交易日都有快照，因此缺少交易日快照时，实际覆盖的交易日数可能超过 10 个。
仅使用同投资人/账户/版本的模拟盘快照，忽略未来日期及回测来源。

| 状态 | 含义 |
|---|---|
| `insufficient_data` | 样本不足、窗口过长、缺报告日净值或起点净值为零 |
| `healthy` | 窗口收益达到配置的复盘阈值，不表示策略已被统计验证 |
| `needs_review` | 窗口收益严格低于阈值，向对应投资人发起优化追问 |
| `paused` | 来自投资人配置的显式暂停，不因亏损自动停用 |

未回答请求持续复用；回答后默认冷却 14 个自然日，到期且仍低收益才创建新请求，持续低收益时约每两周复盘一次。
即使冷却期为 0，同一身份同一业务日也最多产生一条。历史查询隐藏未来请求与未来回答。
已有较晚日期请求时，不允许补写更早的新请求，避免出现重复待办；这种回放使用 `--dry-run`。

`run-harness` 自动将同身份待答问题交给投资人。`--mode review` 专门处理追问与汇总，`review-prompt` 和 `review-answer` 提供手动工作流。

回复 `proposal.json` 示例（用真实请求替换 `request_id`、身份和日期）：

```json
{
  "request_id": "review-ID",
  "investor": "buffett",
  "strategy_version": "1",
  "account_id": "buffett-paper",
  "submitted_on": "2026-11-29",
  "analysis": "先核对净值来源，再区分持有期波动与策略假设偏差。",
  "changes": ["把持有期调整作为待验证候选"],
  "validation_plan": "使用该版本当时可用数据进行滚动与留出验证，比较回撤和收益分布。"
}
```

同一回答重复导入为幂等，冲突回答拒绝；回答业务日期不得早于请求日期。
提案只记录原因、候选和验证方案，关闭追问；不自动修改投资人策略、人格文件或版本。

## 每日条件预案

`--plans-file plans.json` 接收数组，示例：

```json
[
  {
    "investor": "buffett",
    "strategy_version": "1",
    "trade_date": "2026-11-27",
    "run_id": "daily-3c9e4e89075e",
    "ts_code": "600519.SH",
    "observation_conditions": ["核对报告日可用财报是否满足既定门槛"],
    "invalidation_conditions": ["关键财务证据缺失或不满足既定门槛"]
  }
]
```

示例仅说明输入格式；实际条件由投资人明确提供。预案的投资人、版本、日期和 run_id 必须匹配汇总输入。
没有预案时展示“尚未提供条件预案”，`bullish` 不会自动转换为交易动作。
Markdown 与 JSON 消费同一个 `RouterReport` v2，保留原 `RunReport` v1 及数据引用、模型知识、LLM/降级标记与错误。
报告包含关注、假设变更、动作审计和规则明细，使用 `RouterReport.model_validate_json()` 解析当前结构。维护预案、记录动作和回答复盘见 [投资人工具与策略自查](05-投资人工具与策略自查.md)。

## 当前边界与验证

宿主可记录出入金和当日估值，也可调用 `PaperBroker` 撮合模拟订单并记账。定时估值、严格规则执行器、外部推送和按策略版本回测见路线图。

运行测试：`.venv/bin/python -m pytest tests/ -q`。新增用例使用临时 SQLite 和人工样本验证行为；
人工样本不会导入默认账户库。真实历史运行的汇总保留样本不足，不编造投资人收益。

最新全量测试、Ruff 与 CLI 冒烟结果见 [实施计划](superpowers/plans/2026-11-29-investor-tools.md#completion-tracking)。
