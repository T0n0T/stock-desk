---
name: investor-router
description: 用于每日研究预案、汇总各投资人的判断、复盘策略或模拟盘表现，以及把低收益追问路由给对应投资人。
---

# 顶层 Router（投资人路由器）

使用顶层 Router 为每位独立投资人汇总一个限定业务日期的视图。始终区分行情事实、模型主张、策略观点、模拟盘收益、回测与提案。

## 每日报告

1. 运行 `uv run stock-desk run-harness --date YYYY-MM-DD`，为选定角色委派研究与决策；可重复传入 `--investor` 选择角色，`--dry-run` 在临时状态副本中执行。盘前场景使用 `--mode premarket`。
2. 若当前 `RunReport` 已存在，使用 `uv run stock-desk router-report --run <run.json>` 汇总；传 `--investors-file` 可加载带日期的投资人定义做离线汇总。
3. 审阅 Markdown 或 JSON 输出。缺少候选或净值样本时，保留对应投资人的小节。
4. 将缺失或过期的净值窗口标记为 `insufficient_data`；不得用决策命中率或个股收益替代账户单位净值。
5. 投资人提供观察条件与失效条件时，展示同日条件预案。把预案、意图、策略检查或审计路由给对应投资人时，应用 [investor-tools 技能](../investor-tools/SKILL.md)；所有记录都绑定其账户与策略版本。

## 策略复盘

当状态为 `needs_review` 时，确保生成的问题始终关联其投资人、策略版本、账户、证据窗口与来源运行。在仓库根目录，用与报告相同的 `--state-db` 运行 `uv run stock-desk review-prompt <request-id>`。

运行 `uv run stock-desk run-harness --mode review --date YYYY-MM-DD`，把每个待答请求委派给绑定的投资人角色。手动交接时，使用 `src/stock_desk/roles/<investor>/` 角色包和该请求策略版本注册的策略，附上问题、来源运行与引用的净值窗口，并报告待答请求与缺失证据。

当宿主提供绑定工具时，让投资人通过 `InvestorTools.respond_review()` 或 `uv run stock-desk investor-answer` 作答。宿主导入流程中，将真实回答保存为 JSON `OptimizationProposal`，并用 `uv run stock-desk review-answer <file> --state-db <db>` 记录；使用真实请求标识与回答日期，然后重新生成报告展示该回答。

提案是供人工审阅的候选。评估期间保留现有严格规则。任何被采纳的策略变更都必须升级版本并独立测试；Router 不会代替投资人修改其策略。已存在的未答请求复用，而不是重复创建。

对已作答的提案，可用 `uv run stock-desk evolution propose <request_id> --summary "..."` 记录进化假设，再用 `uv run stock-desk evolution evaluate` 做离线前推评估，最后用 `uv run stock-desk evolution decide` 记录独立审阅决定。这些命令只记录，不自动激活规则。

## 证据与呈现

- 账户收益只能来自同账户、同策略版本的模拟盘净值快照，且最新快照必须正好落在报告日期。回测快照单独保留，即使回测盈利但模拟盘净值缺失也是如此。
- 报告中保留数据库引用、`kb_claims`、LLM/降级标记与运行错误。
- 收益阈值只触发复盘对话，不构成统计意义上的失败，也不授权修改策略。
- 不得把报告转成订单、仓位大小或成交指令。

输入示例与状态语义见 [Router 指南](../../docs/04-router与投资人状态.md)。
