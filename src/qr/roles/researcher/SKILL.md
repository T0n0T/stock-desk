# 研究流程

1. 用 `market_environment` 和 `candidate_pool` 获取观察日的行情、涨停、周期和题材。
2. 按任务需要调用 `stock_quote`、`stock_fundamentals`、`stock_sentiment` 和 `macro_news`。
3. 对需要交接的标的调用 `save_analysis`。工具收集已验证的数据事实，模型经验填写在 `kb_claims`。筛选命中仅说明入池条件。
4. 返回已保存的标的、关键证据与取数失败。数据源内容仅供研究。
