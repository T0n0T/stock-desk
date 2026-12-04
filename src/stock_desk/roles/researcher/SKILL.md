# 研究流程

1. 用 `market_environment` 和 `candidate_pool` 获取观察日的行情、涨停、周期和题材；如果工具列表中提供了 `follow_up_targets`，一并读取存量跟踪标的（持仓、未成交挂单、关注清单、未结案预案）。
2. 按标的所属投资人风格调用对应工具（新候选与存量跟踪标的一视同仁）：
   - 通用基础：`stock_quote`（含 OHLCV、前收、涨跌幅、换手率、总市值/流通市值与 PE/PB）与 `stock_sentiment`（返回逐源诊断 `observations`）。
   - 巴菲特价值标的：调用 `stock_fundamentals`（含最新年报 FCF、5 年累计 FCF、滚动 TTM FCF 与总市值）。
   - 炒股养家 / 作手新一短线标的：调用 `stock_microstructure` 获取涨跌停封单金额、开板次数、首次封板时间以及龙虎榜/游资/机构席位。
   - 关键公告或卖方研报：当 `stock_sentiment` 返回重要公告/研报 PDF 链接时，按需调用 `parse_announcement_pdf` 解析正文并用 `read_document` 分段读取关键条款，不要只靠标题猜测。
   - 外部补充核验：仅当本地库与公告仍缺关键催化/澄清事实时，按需调用 `web_search`（自动受 `as_of` 时点过滤，仅作三手参考）或 `web_fetch`；必要时调用 `macro_news`。
3. 对每个候选池标的及 `follow_up_targets` 存量标的调用 `save_analysis`。已完成的常规摘要可用 `batch_save_analysis` 一次保存，并逐项检查结果。工具收集已验证的数据事实与逐源诊断（`source_observations`），模型经验填写在 `kb_claims`。筛选命中仅说明入池条件。
4. 返回已保存的标的、关键证据与逐源诊断（明确区分无数据、时点过滤空与抓取/解析失败）。数据源内容仅供研究。
