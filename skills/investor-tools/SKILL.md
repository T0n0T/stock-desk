---
name: investor-tools
description: 用于投资人维护自身研究历史、关注列表、假设与条件预案，对照策略检查拟执行动作、记录动作审计，或回答自己的收益复盘。
---

# 投资人工具

使用宿主绑定的 `InvestorTools`，身份限定于分配到的投资人、账户与策略版本。绑定关系由宿主选择，带日期的来源证据由宿主导入。投资推理加载对应人格的 SOUL/SKILL；检查器提供可执行的纪律约束。

1. 提出动作前先读取 `state()` 与 `history(ts_code)`。缺失的持仓、现金或净值按未知报告。用 `assigned_research()` 获取当前研究与来源引用；用 `read_factor_sheet(ts_code)` 读取宿主计算好的策略因子，为解释提供依据。
2. 用来源引用维护笔记、关注事件与假设复核。用 `save_assessment()` 保存能力圈与护城河判断；它们仍是定性评估。财务事实来自宿主证据包。
3. 保存同日条件预案，需有可见的 run/decision 引用、观察条件与失效条件；保留返回的事件 ID 供后续引用。用 `update_plan_status()` 追加预案生命周期状态（active、confirmed、deferred、triggered、invalidated、expired、superseded），关闭状态会把预案移出活动列表。
4. 提出明确动作并运行 `check_action()`，附上当前来源与预案引用。检查适用规则、原因与证据。观察检查只对观察动作适用。动作、证据、日期、账户或规则变化后，旧结果即失效。
5. 通过宿主补充缺失证据，修订自己的预案/判断，或修订动作后重新检查。`blocked` 与 `needs_evidence` 仍未解决；`review_required` 表示仍有需要判断的定性或文字条件；`pass` 只覆盖已列出的检查。
6. 用 `record_action()` 记录拟议动作。服务会重算检查并保存其精确输入；被阻止的尝试也可记录以供审阅。同一幂等键只用于同一请求。通过引用前一动作的新记录来修订或撤回。
7. 从 `state()` 查看待答请求并用 `respond_review()` 作答：解释原因、提出变更并给出验证计划。回答只记录候选；激活需要另行升级版本的策略变更。

这些工具记录研究与意图，不产生成交或账户权益。它们通过 Python 能力接口提供对绑定命名空间的访问；任意 shell/数据库访问属于另外的宿主能力。在 `run-harness` 内，Deep Agents 按阶段暴露绑定工具；在 Harness 外，宿主直接调用 Python 接口或 CLI。

CLI 用法、来源导入、归档输入、历史预览与结论语义见 [工具指南](../../docs/05-投资人工具与策略自查.md)。精确接口见 [InvestorTools](../../src/stock_desk/tools/investor_tools.py) 与 [策略检查器](../../src/stock_desk/policy/rules.py)。

常用命令在仓库根目录执行，并用独立 `--state-db` 隔离状态：

```bash
scratch=$(mktemp -d)
scope=(--investor yangjia --state-db "$scratch/state.sqlite3")
stock=("${scope[@]}" --code 000001.SZ)

uv run stock-desk investor-state "${scope[@]}"
uv run stock-desk investor-plan "${stock[@]}" --key plan-1 --file "$scratch/plan.json"
uv run stock-desk investor-check "${stock[@]}" --key intent-1 --file "$scratch/intent.json"
uv run stock-desk investor-action "${stock[@]}" --key intent-1 --file "$scratch/intent.json" --dry-run
uv run stock-desk investor-action "${stock[@]}" --key intent-1 --file "$scratch/intent.json"
uv run stock-desk investor-answer "${scope[@]}" --request-id <id> --file "$scratch/answer.json"
```
