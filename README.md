# quant-research

A股量化投研系统。router 编排 + 分析/决策/回测三层 worker，数据源为本地 stock-cache DuckDB（只读）。

## 快速开始

```bash
cd /home/pi/Documents/agents/quant-research
uv sync

# 列出投资人插槽
PYTHONPATH=src .venv/bin/python -m qr.cli investors

# 生成每日信号（落盘到 data/runs/）
PYTHONPATH=src .venv/bin/python -m qr.cli daily --top-n 6

# 对筛选结果做等权买入持有回测
PYTHONPATH=src .venv/bin/python -m qr.cli backtest --top 10 --days 365

# 测试
PYTHONPATH=src .venv/bin/python -m pytest tests/ -q
```

## 架构

```
Router (qr.router.daily)
  读交易日 → 查数据 → 按投资人取各自池子 → 派发 → 校验 → 落盘
      │
      ├── 分析层 (待建)   研报 / 舆情，强模型
      ├── 决策层 (已建)   巴菲特 / 弱转强，规则层已通，LLM 待接
      └── 回测层 (已建)   akquant 撮合内核，双层架构
              │
              └── 因子/池子层 (qr.factors.pools)
                      │
                      └── stock-cache.duckdb (只读)
```

## 核心设计（每条都有实测依据）

### 1. 回测必须双层，不能让 akquant 扫全市场

实测 akquant 逐 bar 回调 `on_bar`：

| 标的数 | bar 行数 | 耗时 |
|---|---|---|
| 10 | 7,024 | 0.3 s |
| 50 | 35,140 | 1.7 s |
| 200 | 140,370 | 14.4 s |
| 5,885 | 2,560,181 | **> 15 分钟，跑不完** |

**结论**：SQL 做全市场粗算（5 年 1.4 秒），akquant 只做小池精算。
`qr.backtest.engine.MAX_SYMBOLS = 300` 是硬上限，超了直接报错。

### 2. 每个投资人用自己的池子

第一版把所有投资人套在同一个动量池上，结果弱转强对每只票都返回
"缺少断板证据"——**因为动量池里根本没有断板标的**。
投资人选股逻辑不同，池子必须不同，否则插槽形同虚设。

### 3. 三种信息边界显式建模

`qr.contracts` 把信息分成三类，agent 必须分开填：

- `DbEvidence` — 数据库查出的可验证事实（带表名、字段、交易日、口径）
- `KbClaim` — 模型知识，必须标置信度和依据
- `FilterHit` — 筛选条件命中

**不允许混在一起。宁可不写，也不写没有数据来源的观点。**

### 4. 交易日必须取"有行情"的，不能信日历

`cache_trade_calendar` 排到 2027-01-07（含未来），直接查日历会拿到
空日期。`latest_trade_date` 一律以 `stock_stk_factor_pro` 实际有数据为准。

### 5. LLM 预算闸门

`Budget` 超限时必须降级并标 `llm_called=False` + `degraded_reason`，
**不得静默假装分析过**。

## 加一个新投资人

```python
# src/qr/agents/my_investor.py
from qr.agents.base import InvestorWorker, register
from qr.contracts import Candidate, Decision, Stance

@register
class MyInvestor(InvestorWorker):
    name = "my_investor"
    display_name = "我的策略"
    focus = "关注什么"
    pool = "momentum"          # 或 broken_limit_up

    def judge(self, candidate: Candidate) -> Decision:
        ...

# src/qr/agents/base.py 的 _load_builtin() 加一行 import
```

## 未完成 / 已知限制

- **LLM 层未接**：目前全部走规则兜底（报告里标"规则兜底，未调用 LLM"）
- **`strategies_by_slot` 多策略并行未打通**：akquant 源码有该能力，但参数组合方式未找到（报 `Strategy must be provided`）。当前用"每个投资人独立回测 + 横向对比"替代
- **分析层（研报/舆情）未建**
- **北交所已排除**：`%.BJ` 过滤，因该市场行情接口不稳

## 数据口径

- 价格一律用 `_qfq`（前复权）
- 涨停明细表 `stock_limit_list_ths` 的 `limit_type` 固定为 `'涨停池'`（无跌停池）
- 弱转强时间轴：T+0 涨停 → T+1 断板 → **T+2 才是观察日**，绝不在 T+1 选股
