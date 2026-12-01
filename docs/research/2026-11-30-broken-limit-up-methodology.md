# 断板反包方法论归档（T+0 涨停 → T+1 断板 → T+2 观察）

> 状态：**仅保留方法论文档，代码实现已移除**（2026-11-30）。
> 现行 `weak_to_strong`（炒股养家）候选池已切换至 `UZI-Skill` 的 `daily_screen + yangjia` 筛选法（`yangjia_daily_screen`，策略版本 `2`）。本文件留存原“断板反包”战法的完整筛选与研判口径，供后续策略演化或新角色开发时参考。

## 1. 严格时间轴定义

设观察日为 `day`（即 `T+2`），基于交易日历严格回溯两个连续交易日：

| 交易日 | 定义 | 要求 |
|---|---|---|
| **T+0** | `prev_trade_date(day, 2)` | 当日进入涨停池（`stock_limit_list_ths.limit_type = '涨停池'`），记 `limit_up_t0 = true` |
| **T+1** | `prev_trade_date(day, 1)` | 当日未进入涨停池（断板），记 `broken_t1 = true` |
| **T+2** | `day`（观察日） | 当日可交易（`vol > 0`）、排除北交所（`ts_code NOT LIKE '%.BJ'`）、计算 5 日均线偏离 |

纪律约束：**绝不在 T+1 断板日选股**；若 `T+1` 仍涨停（`broken_t1 = false`），直接排除。

## 2. 候选池初筛与排序口径

1. **前置集合**：`lu0`（T+0 涨停集合）排除 `lu1`（T+1 涨停集合），并关联 `T+0`、`T+1`、`T+2` 前复权行情及截止 `T+2` 的 5 日均价 `ma5`。
2. **衍生形态信号**：
   - `dist_ma5_pct = close_qfq(T+2) / ma5(T+2) - 1`（小数形式，如 `-0.0985` 表示低于 5 日线 9.85%）。
   - `t1_long_lower_shadow`：T+1 长下影线标志，`low_qfq < close_qfq` 且 `(close_qfq - low_qfq) > 2 * abs(close_qfq - open_qfq)`。
   - `t1_gap_up_recover`：T+1 低开高走标志，`open_qfq(T+1) < close_qfq(T+0)` 且 `close_qfq(T+1) > open_qfq(T+1)`。
3. **排序方式**：按 `close_qfq(T+2) / ma5(T+2)` 升序取前 `top_n`（原设计优先观察贴近或回踩 5 日线的断板标的）。
4. **题材主线关联**：以 `T+0` 涨停日标签（`stock_limit_list_ths.lu_desc`）与 `T+2` 当日涨停主线排行比对，判定 `theme_is_mainline`。

## 3. 研判规则与经验扣分（原 `strategy_version = 1`）

1. **情绪周期硬闸门**：
   - 退潮期（`mkt_phase == "ebb"`）：禁止开仓，直接 `pass / conviction=0`。
   - 高潮期（`mkt_phase == "climax"`）：禁止加仓，研究信心封顶 `55`。
2. **主线与时间轴硬闸门**：
   - `theme_is_mainline == true`。
   - `limit_up_t0 == true`、`broken_t1 == true`，且 `t0_date / t1_date / t2_date` 为连续已知交易日、`t2_date == as_of`。
3. **5 日线位置与信心上限**：
   - `dist_ma5_pct` 缺失 → 信心封顶 `50`。
   - `dist_ma5_pct < -0.10` → 深度破位，信心 `<= 20` 且方向须为 `bearish`。
   - `-0.10 <= dist_ma5_pct < -0.03` → 明显跌破，信心 `<= 35` 且方向须为 `bearish`。
   - `0 <= dist_ma5_pct <= +0.03` → 贴线承接（最佳区间）。
4. **形态经验减分（待核实项）**：
   - `t1_long_lower_shadow == true`：承接提前消耗 / 抛压未消，经验减 `12` 分。
   - `t1_gap_up_recover == true`：反包动能提前释放，经验减 `8` 分。

## 4. 移除原因与后续演进方向

- 实盘/样本验证中发现该单一形态口径过滤过窄且依赖纯涨停断板时间轴，与炒股养家“情绪周期 + 热门主线 + 板块宽度 + 强势承接”的核心选股框架存在偏差。
- 代码中的 `broken_limit_up_pool` 已移除；历史上 `strategy_version = "1"` 的确定性策略校验规则仍保留在 `src/stock_desk/policy/rules.py` 以兼容历史回放与既有审计记录，新运行默认使用 `strategy_version = "2"` 与 `yangjia_daily_screen` 候选池。
