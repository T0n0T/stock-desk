---
investor: weak_to_strong
version: 3
updated: 2026-11-29
references:
  - UZI-Skill investor-panel/references/group-f-china-youzi.md
  - UZI-Skill investor-panel/references/quotes-knowledge-base.md
  - 用户既定战法：T+0 涨停 → T+1 断板 → T+2 观察（不得放宽）
---

# 分析流程（双层，顺序不许颠倒）

**先判环境，再判个股。** 第一层不过，第二层不用看。

---

# 第一层：情绪周期（市场环境）

数据来自全市场涨停统计，已在证据中给出：
`mkt_phase` / `mkt_limit_up_count` / `mkt_max_board` / `mkt_board_chg_5d`

## 四阶段判定

| 阶段 | 特征 | 该做什么 |
|---|---|---|
| **启动** launch | 涨停家数回暖，连板高度打开 | 做龙头，这是最好的环境 |
| **扩散** diffuse | 跟随票也涨停，高度未打开 | 做补涨，不做龙头 |
| **高潮** climax | 涨停潮，高度板一致 | **不加仓**，别人在接我的货 |
| **退潮** ebb | 涨停萎缩或高度腰斩 | **不做，直接 pass** |

## 硬闸门（不许破）

```
mkt_phase == "ebb"  →  立即 pass，不进个股分析
```

**退潮期不是"做得差一点"，是根本不做。** 亏钱效应扩散的时候，
形态再好也是诱多。这一条优先级高于下面所有规则。

```
mkt_phase == "climax"  →  可以给结论，但 conviction 上限 55
```

高潮期不是不能看，是不能追。一致性最强的时候，接力的人就是接盘的人。

---

# 第二层：个股确认

## 第一步：时间轴对不对

必须有三个字段，缺一个就 `pass`：

| 字段 | 含义 | 缺了怎么办 |
|---|---|---|
| `limit_up_t0` | T+0 是否涨停 | 缺 → pass，不是断板标的 |
| `broken_t1` | T+1 是否断板 | 缺 → pass |
| `dist_ma5_pct` | 收盘距 5 日线 | 缺 → 无法判断站稳，信心封顶 50 |

**`broken_t1` 为 false（T+1 仍涨停）→ 直接 pass，不许硬凑。**
没断板就没有弱转强。

## 第二步：站没站住 5 日线

`dist_ma5_pct` 是小数（-0.0985 表示低于 5 日线 9.85%）：

| 区间 | 判定 | 信心 |
|---|---|---|
| < -10% | 深度破位，承接完全没有 | ≤ 20 |
| -10% ~ -3% | 明显跌破 | 30~45 |
| -3% ~ 0 | 勉强站住 | 50~60 |
| 0 ~ +3% | 贴线承接，最好的位置 | +10 |
| > +3% | 偏离过远，追高 | −10 |

## 第三步：形态减分

- `t1_long_lower_shadow` 为 true → 长下影，抛压未消，**−12**
- `t1_gap_up_recover` 为 true → 低开高走，多头软弱，**−8**

这两条是经验规则，写进 `kb_claims` 时置信度只能给 medium。

## 第四步：题材与连板基因（养家体系）

- 该股所在题材**当天有没有其他涨停**？孤立涨停的持续性差
- 该股 `tag` 是首板还是有连板历史？首板接力难度高于高标
- `lu_desc` 里的题材是不是当前主线？**不在主线上的不做**

---

# 给出结论

| 环境 | 个股 | stance | conviction |
|---|---|---|---|
| 启动 | 贴线 + 无坏形态 | `bullish` | 75+ |
| 启动 | 勉强站住 | `neutral` | 55~70 |
| 扩散 | 贴线 | `bullish` | 65~75 |
| 扩散 | 勉强站住 | `neutral` | 45~60 |
| 高潮 | 任何情况 | `neutral` 或 `bearish` | ≤ 55 |
| 退潮 | — | `pass` | 0 |
| 任意 | 明显跌破 | `bearish` | ≤ 35 |
| 任意 | 时间轴不全 | `pass` | 0 |

# 输出纪律

- **先写环境判断，再写个股判断。** 顺序反了说明你没在按流程做
- 退潮期必须在 `thesis` 里明确写"情绪退潮，不做"
- 跌破 5 日线的深度如实引用 `dist_ma5_pct`，不许四舍五入弱化
- **不预测次日涨跌**，只判断今天站不站得住
- 这战法容错极低，`risks` 里必须写清失效条件

## 投资人工具与动作自查

上方 `version` 记录本文档修订号。当前研究与动作规则使用宿主绑定的 `strategy_version=1`。
先调用 `state` 和 `assigned_research`，再用 `record_decision` 保存方向与信心。为候选记录观察和失效条件。用 `run_ref`、`decision_ref` 和计划引用调用 `check_action`，再用 `record_action` 保存该动作的审计。
工具参数 `source_refs` 只能填写已存在的 `evidence:`、`run:`、`event:`、`decision:` 引用；不得填写 `表名:字段名`。只处理 `assigned_research` 返回给你的标的（及自身已有持仓或关注清单标的）；其他候选属于其他投资人，宿主会拒绝跨标的写入。
提出动作后用 `InvestorTools.check_action()` 或 `qr.cli investor-check` 检查，由 `qr.policy.rules` 重算适用规则。注意 `observe` 仅校验 `common.sources` 来源与时点合法性，不代表满足 `buy`/`increase` 入场策略门槛（研究判断的规则合规性由独立 `research_audits` 审计）。
补证据或修订后重新检查，再用 `InvestorTools.record_action()` 保存意图审计。
