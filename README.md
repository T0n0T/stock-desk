# quant-research

A股量化投研系统。router 编排 + 分析/决策/回测三层，数据源分层接入，投资人 = 人格 + 战法 + 记忆。

> **详细文档在 [`docs/`](docs/README.md)：现状 / 路线图 / 目标形态 / router 操作。**
> 本文只保留快速上手与核心设计，细节以 docs 为准。

## 快速开始

```bash
cd /home/pi/Documents/agents/quant-research
uv sync
export no_proxy='*'                      # 本机 TSP 与 opencode 直连必须绕代理

PYTHONPATH=src .venv/bin/python -m qr.cli investors        # 列出投资人插槽
PYTHONPATH=src .venv/bin/python -m qr.cli daily --top-n 3  # 生成每日信号
PYTHONPATH=src .venv/bin/python -m qr.cli reflect          # 复盘历史判断
PYTHONPATH=src .venv/bin/python -m qr.cli sentiment 600519.SH --days 30
PYTHONPATH=src .venv/bin/python -m qr.cli router-report --run data/runs/2026-11-27_daily-3c9e4e89075e.json

PYTHONPATH=src .venv/bin/python -m pytest tests/ -q
```

顶层汇总包含两位投资人的条件预案、独立账户快照、收益状态、优化追问和动作审计。
使用 `investor-state` 查看自身状态，`investor-check` 重算策略自查，`investor-action` 记录动作审计。操作见 [投资人工具使用说明](docs/05-投资人工具与策略自查.md)。
宿主使用 `ledger` 记录成交、出入金和收盘估值。见 [模拟盘账本与闭环](docs/06-模拟盘账本与闭环.md)。长周期策略回测按需延后，见 [路线图](docs/02-路线图.md)。
默认最近 20 个估值间隔收益为负时追问对应投资人；没有报告日模拟盘净值则显示样本不足。
净值导入、投资人配置和提案回填见 [router 使用说明](docs/04-router与投资人状态.md)，
agent 工作流见 [investor-router skill](skills/investor-router/SKILL.md)。

## 整体结构

```
qr/
├── contracts.py            三边界契约 + Decision/Budget（唯一真相源）
│
├── data/                   ── 数据层：每个源的边界写死在这里
│   ├── stock_cache.py      stock-cache.duckdb 只读（行情/涨停/因子）
│   ├── fundamentals.py     tushare 财务（巴菲特七条门槛的数据源）
│   ├── macro.py            宏观环境（政策/新闻联播/宏观新闻 + M1/M2/LPR）
│   └── sentiment.py        tushare 公告/研报/互动易（一手二手分层）
│
├── factors/                ── 因子层
│   ├── pools.py            筛选池：动量池 / 断板池（T+0→T+1→T+2）
│   ├── sentiment_cycle.py  情绪周期四阶段（启动/扩散/高潮/退潮）
│   └── themes.py           题材主线（同义词归并 + 相对阈值）
│
├── agents/                 ── 决策层
│   ├── base.py             InvestorWorker ABC + 插槽注册
│   ├── buffett.py          价值派（七条门槛 + 财务 + 舆情 + 记忆）
│   ├── weak_to_strong.py   断板弱转强（四层闸门 + 5日线纪律）
│   ├── memory.py           JSONL 记忆，recall(before=) 防未来函数
│   ├── reflect.py          反思：区分"判断错"与"运气差"
│   └── personas/*.md       soul（我是谁）+ skill（怎么做）
│
├── investor/               身份绑定工具、确定性策略检查与追加审计
├── llm/                    薄客户端（~200行）+ 内容寻址缓存
├── router/
│   ├── daily.py            编排：取池→装配证据→派发→校验→落盘
│   ├── models.py           投资人/预案/账户/状态/追问/汇总契约
│   ├── state.py            SQLite 净值、状态与追问/提案
│   ├── health.py           同账户同版本模拟盘收益评估
│   ├── summary.py          顶层汇总与定向复盘
│   ├── display.py          DisplaySkill 抽象 + Markdown/JSON
│   └── commands.py         report/import/prompt/answer CLI
└── backtest/
    ├── engine.py           akquant 精算（≤300 只硬上限）
    └── portfolio.py        组合回测（统一起始资金、逐日推进、T+1开盘成交）
```

## 数据源与边界

| 数据 | 来源 | 关键约束 |
|---|---|---|
| 行情/涨停/因子 | stock-cache DuckDB（只读） | 最新交易日取 `vol>0`，不信日历 |
| 财报 | TSP `:3018` API | 只取 `announce_date <= as_of` |
| 舆情 | tushare | 日期必须 `YYYYMMDD`，一手>二手 |

**不直接读其他项目的磁盘文件。** TSP 是独立项目，走它对外承诺的 API，
不走它的 parquet 布局——它改目录这边就崩，且无感知。

## 核心设计（每条都有实测依据）

### 1. 回测分两层，不让 akquant 扫全市场

实测 akquant 逐 bar 回调：

| 标的数 | bar 行数 | 耗时 |
|---|---|---|
| 50 | 35,140 | 1.7 s |
| 200 | 140,370 | 14.4 s |
| 5,885 | 2,560,181 | **>15 分钟跑不完** |

SQL 做全市场粗算（5 年 1.4 秒），akquant 只做小池精算（`MAX_SYMBOLS=300`）。
短周期策略另走 `portfolio.py` 逐日推进，比 bar 回调快两个数量级。

### 2. 每个投资人用自己的池子

第一版共用动量池，弱转强对每只票都返回"缺少断板证据"——
动量池里根本没有断板标的。**池子不分开，插槽就是摆设。**

### 3. 三种信息边界显式建模

- `DbEvidence` — 数据库可验证事实（带表名/字段/交易日/口径）
- `KbClaim` — 模型知识，必须标置信度和依据
- `FilterHit` — 筛选条件命中

**不允许混在一起。宁可不写，也不写没有数据来源的观点。**

### 4. 未来函数的三道防线

1. 信号日 T 收盘算信号，**T+1 开盘成交**
2. 财报/舆情一律 `<= as_of`
3. 记忆 `recall(before=)` 不读未来

### 5. 反思层：分开"判断错"和"运气差"

| verdict | 含义 |
|---|---|
| `correct` | 方向对且幅度超 3% |
| `wrong` | 信心 ≥50 且方向错 |
| `unlucky` | 方向对但幅度小；**或信心 <50 时判错** |
| `insufficient` | 未来数据不足，不回填 |

低信心判断错不算失误，否则会把随机性当能力问题。
命中率只统计 `correct/wrong`。

### 6. LLM 预算闸门

`Budget` 超限必须降级并标 `llm_called=False` + `degraded_reason`，
**不得静默假装分析过**。

## 已完成的验证

> ⚠ **下面的结论已失效，待重跑。**
>
> 它评价的是「只有时间轴 + 5 日线」的旧策略。
> 当前策略新增两道硬闸门（退潮期不做、不在主线不做），
> 且 `backtest/portfolio.py` 里**还没有这些闸门**。
> 用失效结论做决策比没有结论更危险，详见 [docs/02-路线图.md](docs/02-路线图.md) P0。

**旧验证（无闸门）：断板弱转强短周期无统计优势**（2024-11~2026-11，504 交易日，12,268 信号）

| 检验 | 结果 |
|---|---|
| 20 组参数网格 | 仅 1 组为正，邻域全负 |
| 分年 | 2025 赚 29 万，2026 亏 25.7 万 |
| 剔除最赚 5 笔 | +15.6% → **-27.5%** |
| 单笔中位数 | -0.38% |

**当时判定：赚的是运气不是概率。** 详见 `scripts/short_cycle_*.py`。

## 加一个新投资人

```python
# src/qr/agents/my_investor.py
from qr.agents.base import InvestorWorker, register
from qr.contracts import Candidate, Decision

@register
class MyInvestor(InvestorWorker):
    name = "my_investor"
    display_name = "我的策略"
    focus = "关注什么"
    strategy_version = "1"   # 规则变化后显式升级
    strategy_mode = "persona"  # 严格遵循规则时使用 strict_rules
    pool = "momentum"          # 或 broken_limit_up

    def judge(self, candidate: Candidate) -> Decision:
        ...

# src/qr/agents/base.py 的 _load_builtin() 加一行 import
```

## 未完成 / 已知限制

> 完整的现状盘点与路线图见 [`docs/01-现状.md`](docs/01-现状.md) 与
> [`docs/02-路线图.md`](docs/02-路线图.md)。这里只列最要紧的几条。

**关键缺口（影响结论可信度）**

- **回测与判断脱节**：`qr.cli backtest` 回测的是 20 日涨幅动量池，与两位投资人无关；
  `portfolio.py` 的断板回测不含情绪周期/题材主线闸门。现行策略的长周期回测按需推进。
- **无批量历史入口**：只能一天一天跑 `daily`，无法重放区间
- **无可执行信号落盘**：`data/runs/` 存的是判断，不是 `{代码,动作,价格,止损}`
- **无自动调度**：`src/qr/jobs/__init__.py` 是 0 行空文件
- **自动撮合待接入**。模拟盘成交及估值由宿主显式调用，账本净值已用于收益状态与复盘
- **研究 worker 待独立编排**：汇总支持 `RunReport.briefs`，日运行尚未生产独立研究摘要

**数据层**

- 宏观政策库（`npr`）是部委公文库，不是产业政策库：近 30 天仅 41 条，
  「算力/人工智能/芯片」**0 条**。题材催化看**新闻联播**更有效
- 央行货币政策报告无接口，只有 `cn_m`（M0/M1/M2）与 `shibor_lpr` 数值代理
- TSP 的 `balance_sheet`/`cash_flow` 未实现（返回 SPA HTML），
  财务已改走 tushare，`financials.py` 保留作交叉校验
- 北交所已排除（`%.BJ` 过滤），该市场行情接口不稳

## 数据口径

- 价格一律 `_qfq`（前复权）
- `stock_limit_list_ths.limit_type` 固定 `'涨停池'`（**无跌停池**）
- 弱转强时间轴：T+0 涨停 → T+1 断板 → **T+2 才是观察日**
- 财报 `metrics` 表只有单期快照，回测不可用，指标一律从三张表自算或取 API
