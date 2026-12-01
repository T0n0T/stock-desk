# stock-desk

用 Deep Agents 组织 A 股多策略投研。研究员保存时点证据，投资人维护独立研究历史、条件预案与策略自查，宿主维护模拟盘账本，Router 汇总判断、审计、模拟盘净值与低收益复盘。

## 目录结构

```text
stock-desk/
├── AGENTS.md              # 代理协作规则、领域边界与代码结构地图
├── GLOSSARY.md            # 核心领域术语表
├── docs/                  # 现状、路线图、目标形态与分模块使用文档（01–06）
├── skills/                # 面向宿主 agent 的 Router / InvestorTools 操作技能
├── src/stock_desk/
│   ├── cli.py             # 统一 CLI 入口
│   ├── contracts.py       # 基础证据、判断与运行契约
│   ├── roles/             # 声明式角色包（router/researcher/buffett/weak_to_strong）
│   ├── tools/             # 角色隔离工具面（research / investor / router）
│   ├── harness/           # Deep Agents 模型解析、角色装配与运行编排
│   ├── research/          # 行情、候选池、情绪周期、题材、基本面、舆情、宏观
│   ├── policy/            # 确定性策略规则引擎与证据适配
│   ├── investor/          # 投资人领域契约模型
│   ├── store/             # 单版本 SQLite（v4）追加式存储与时点查询
│   ├── ledger/            # 宿主模拟盘账本、T+1 校验与盯市估值
│   ├── router/            # 收益状态评估、低收益追问、汇总与 DisplaySkill
│   └── backtest/          # 按需回测预留的 akquant 封装
└── tests/                 # 离线确定性测试套件
```

## 快速开始

```bash
uv sync
export STOCK_DESK_MODEL=<openai-compatible-model>
scratch=$(mktemp -d)
uv run stock-desk investors
uv run stock-desk run-harness --date 2026-11-27 --investor buffett --state-db "$scratch/state.sqlite3" --dry-run
```

模型使用 `OPENAI_API_KEY` 和可选的 `OPENAI_BASE_URL`，也支持 `~/.hermes/config.yaml` 中的 OpenAI-compatible `opencode-console` 配置。未显式设置 `STOCK_DESK_MODEL`/`OPENAI_MODEL` 时优先采用 Hermes 默认模型与凭据；其他工具导出的 `OPENAI_*` 变量不会与 Hermes 模型混用。行情使用 stock-cache，基本面、舆情和宏观新闻使用 `TUSHARE_TOKEN`。`--dry-run` 在临时副本上运行，仍会调用所配置的数据接口与模型。

运行支持 `--mode daily|premarket|review`、可重复的 `--investor`、`--format json` 和 `--max-model-calls`。未指定时，daily 运行按 `max(200, 30 + 8 × top_n × 投资人数)` 自动设置模型调用上限，review 运行最低为 200 次；`--max-model-calls` 可显式覆盖。模拟盘出入金、成交及估值通过宿主 `stock-desk ledger` 命令记录。现有旧版本 SQLite 文件原样保留，新版本请指向新的 `--state-db` 路径。

## 文档导航

- [文档索引](docs/README.md) · [项目现状](docs/01-现状.md) · [路线图](docs/02-路线图.md) · [目标形态](docs/03-目标形态.md)
- [Router 与投资人状态](docs/04-router与投资人状态.md) · [投资人工具与策略自查](docs/05-投资人工具与策略自查.md) · [模拟盘账本与闭环](docs/06-模拟盘账本与闭环.md)
- [领域术语表](GLOSSARY.md)

## 验证

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
```
