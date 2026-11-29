# quant-research

用 Deep Agents 组织 A 股多策略投研。研究员保存时点证据，投资人维护独立研究历史和条件预案，Router 汇总策略自查、模拟盘净值与低收益复盘。

## 快速开始

```bash
uv sync
export QR_MODEL=<openai-compatible-model>
scratch=$(mktemp -d)
qr() { PYTHONPATH=src .venv/bin/python -m qr.cli "$@"; }
qr investors
qr run-harness --date 2026-11-27 --investor buffett --state-db "$scratch/state.sqlite3" --dry-run
```

模型使用 `OPENAI_API_KEY` 和可选的 `OPENAI_BASE_URL`，也支持 `~/.hermes/config.yaml` 中的 OpenAI-compatible `opencode-console` 配置。未显式设置 `QR_MODEL`/`OPENAI_MODEL` 时优先采用 Hermes 默认模型与凭据；其他工具导出的 `OPENAI_*` 变量不会与 Hermes 模型混用。行情使用 stock-cache，基本面、舆情和宏观新闻使用 `TUSHARE_TOKEN`。`--dry-run` 在临时副本上运行，仍会调用所配置的数据接口与模型。

运行支持 `--mode daily|review`、可重复的 `--investor`、`--format json` 和 `--max-model-calls`。模拟盘出入金、成交及估值通过宿主 `qr ledger` 命令记录。现有旧版本 SQLite 文件原样保留，新版本请指向新的 `--state-db` 路径。

模块地图和当前能力见 [项目现状](docs/01-现状.md)。成交、T+1 和估值命令见 [模拟盘账本](docs/06-模拟盘账本与闭环.md)。

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
```
