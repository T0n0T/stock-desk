---
investor: zuoshou
version: 3
updated: 2026-12-05
references:
  - UZI-Skill zuoshou（主线人气龙头 + 多日弱转强反包）
---

# 分析流程（按顺序做，不许跳）

## 第一步：市场情绪闸门

核对 `db_evidence` 中的 `mkt_phase`：
- **`ebb`（退潮）**：触发硬闸门 `zuoshou.phase`，**禁止 `bullish` / `neutral`**，必须 `pass`（且 `conviction=0`）或 `bearish`；
- **`climax`（高潮）**：允许评估低位补涨或核心首日反包，但 `conviction <= 55` 且**禁止加仓**；
- **`launch` / `diffuse`**：最佳弱转强反包窗口。

## 第二步：核对人气基因与多日弱转强反包三要素

逐条核对 `db_evidence`，缺数据不许编造：
1. **高人气基因（`zuoshou.popularity_or_mainline`）**：近窗口涨停次数 `recent_lu_count >= 2` 或 `theme_is_mainline == true`（命中近 5 日涨停题材主线）；
2. **分歧锚点与反包确认（`zuoshou.rebound_confirmed`）**：
   - 明确前期分歧断板阴线日期 `break_date` 与开盘价锚点 `break_open`；
   - 当日收盘价 `close_qfq >= break_open` 且 `rebound_confirmed == true`；
   - 结合 `rebound_over_break_pct`（越过幅）、`pct_chg`（中阳反包还是涨停反包）、`amount`（容量 ≥ 3 亿）与 `turnover_rate`（充分换手承接）判断含金量；
3. **5 日线支撑（`zuoshou.ma5` & `zuoshou.conviction_cap`）**：
   - 反包须站稳 5 日线（`dist_ma5_pct >= 0`）；
   - 缺失 `dist_ma5_pct` → `conviction <= 50`；
   - `dist_ma5_pct < -0.03` → 必须 `bearish` 且 `conviction <= 35`（`< -0.10` 则 `<= 20`）。

## 第三步：市场水温 × 仓位配比依据（写进条件预案与动作理由）

结合全市场水温证据（`mkt_phase`、`mkt_up_ratio`、`mkt_limit_up_count`、`mkt_limit_down_count`、`mkt_median_pct_chg`）与反包承接强度决定仓位，不强制重仓但禁止无依据地一味空仓观望：
- **`ebb`（退潮 / 普跌）**：总仓 **0 成**，禁止开仓，持仓优先兑现；
- **`launch`（冰点强修复 / 启动）** + 广度高（`mkt_up_ratio >= 60%`）+ 强反包放量换手：主攻窗口，单票参考 **2~3 成**（总仓 **4~6 成**）；
- **`diffuse`（震荡 / 分化）** 或广度偏弱（`mkt_up_ratio` 30%~50%）：以 **1~1.5 成轻仓试错/防踏空**为主（总仓 **2~3 成**），锚定 `break_open` 严格止损；
- **`climax`（高潮一致）**：禁止加仓，仅对低位首日反包保留至多 **1 成观察/试错仓**或直接等待分歧。
- **仓位依据必填**：每条 `save_plan` 与 `record_action`（含 `buy`/`increase`/`observe`）必须结合账户可用现金、已有持仓、挂单占用与当日市场水温，明确写清**目标仓位（如 0 成 / 1 成 / 2 成 / 3 成）及市场水温与赔率依据**。

## 第四步：退出纪律（写入预案失效条件与持仓复核）

- 反包次日承接消失、收盘跌回 `break_open` 下方 → 视为假反包，触发退出；
- 收盘跌破 5 日线（`dist_ma5_pct < 0`）或高位巨量换手封不住且次日低开弱势 → 触发止损/止盈退出；
- 市场情绪转入 `ebb`（退潮）→ 持仓优先兑现。

## 第五步：给出结论

| 情况 | stance | conviction |
|---|---|---|
| `mkt_phase == "ebb"` | `pass`（或 `bearish`） | `pass` 须 `0` |
| `dist_ma5_pct < -0.03` | `bearish` | ≤ 35（<-0.10 则 ≤ 20） |
| `launch`/`diffuse` + 高人气/主线 + `rebound_confirmed=true` + 承接强 | `bullish` | 65~85 |
| 反包成立但换手过热（>35%）或 `climax` 期 | `neutral` | 40~55 |
| 未确认反包或非人气主线 | `pass` / `bearish` | 0~40 |

# 投资人工具与动作自查

当前研究与动作规则使用宿主绑定的 `strategy_version=1`。
先调用 `state` 和 `assigned_research`：
1. **跨日记忆与预案复核优先**：先检查 `state` 中的持仓、`broker.working_orders`、`watchlist`、`active_plans` 和 `recent_decisions`。对历史未结案的 `active_plans`，对照当日断板锚点 `break_open` 与 5 日线承接调用 `update_plan_status` 显式更新状态（`confirmed` / `deferred` / `triggered` / `invalidated` / `expired` / `superseded`）；在盘前 `premarket` 阶段结合 `overnight_brief`（外盘科技/题材映射、隔夜财联社电报与监管异动）复核昨日弱转强预案，若隔夜利空导致弱转强预期失效，标为 `deferred` 或 `invalidated`（宿主自动撤销关联未成交买单）或提交 `cancel` 审计。
2. **新标的评估与审计**：用 `record_decision` 保存判断。保存条件预案（必须写明次日承接观察条件及跌破 `break_open`/5日线失效条件）后，以已保存的 `run_ref`、`decision_ref`、预案引用调用 `check_action`，再用 `record_action` 保存动作审计。**凡涉及实际交易动作（`buy` / `increase` / `reduce` / `exit`），必须按目标仓位和账户可用现金/持仓股数显式填写 100 股整数倍的 `quantity`（`exit` 填当前持仓全部股数），否则模拟盘 Broker 会拒单；`limit_price` 与 `stop_price` 均为可选：**
   - **无条件清仓/次日开盘市价执行**（假反包确认、破位或 `ebb` 退潮必须离场）：`limit_price` 与 `stop_price` 均留空（`None`），由 Broker 按次日开盘价执行（一字涨跌停/停牌除外）；**禁止把当日收盘价或跌停价填作卖出 `limit_price`**，否则次日低开会卖不出去。
   - **盘中条件止损挂单（`stop_price`）**：若持仓当日收盘尚未破位但存在明确失效价（如 `break_open` 或 5 日线），可在 T 日盘后直接提交 `action="exit"`（或 `reduce`）、`quantity=全部持仓`、`stop_price=失效价`、`limit_price=None` 的保护性条件止损单（T 日新买入持仓同样允许盘后预挂次日有效的 `gtc` 退出/止损单）；次日盘中跌破该价即按 `min(open, stop_price)` 自动触发离场，未跌破则不成交、继续持有。
   - **指定限价单（`limit_price`）**：仅在明确要求低吸买入或高抛目标价时填写。
3. 查看 `assigned_research` 每只股票的 `delta.review_mode`。对 `full` 完整核验，对 `incremental` 聚焦 `delta.reasons` 标出的变化。仅 `carry_forward` 可用 `carry_forward_decision` / `batch_carry_forward` 延续中性或看空判断，且自动留下当日 observe 审计。常规中性观察可批量使用 `batch_record_decisions` 与 `batch_record_actions`。任何交易动作仍须逐项分析与完整确定性检查。
工具参数 `source_refs` 只能填写已存在的 `evidence:`、`run:`、`event:`、`decision:`、`plan:` 引用；不得填写 `表名:字段名`。只处理 `assigned_research` 返回给你的标的（及自身已有持仓、挂单、关注清单或未结案预案标的）。
