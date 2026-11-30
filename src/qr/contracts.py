"""核心数据契约：router → worker → 结果 三层之间唯一的通信格式。

设计原则
--------
1. 所有跨层传递必须经过这里的 Pydantic 模型，禁止裸 dict。
2. 每个模型都带 ``schema_version``，改结构必须升版本，老结果不能静默读错。
3. 三种信息边界显式建模（用户硬要求）：
   - ``db_evidence``   数据库查出的可验证数据
   - ``kb_claim``      AI 自身知识/常识（如"龙头"标签）
   - ``screened``      是否经过筛选条件过滤
   Agent 输出必须把这三类分开填，不允许混在一起。
"""

from __future__ import annotations

from datetime import date as Date
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION = 1


class Frozen(BaseModel):
    """所有契约模型的基类：禁止未声明字段，改结构必须显式改模型。"""

    model_config = ConfigDict(extra="forbid", frozen=True)


# ─────────────────────────── 枚举 ───────────────────────────


class Stance(str, Enum):
    """投资人的倾向。注意：这是研究结论，不是交易指令。"""

    BULLISH = "bullish"
    NEUTRAL = "neutral"
    BEARISH = "bearish"
    PASS = "pass"  # 明确表示"本轮不参与"


class EvidenceKind(str, Enum):
    """信息来源种类，用于强制区分可验证数据与模型知识。"""

    DB = "db"  # 数据库查出来的
    KB = "kb"  # 模型自身知识
    FILTER = "filter"  # 筛选条件命中


class EvidenceTier(str, Enum):
    """信息可信度层级：一手 > 二手 > 三手。"""

    PRIMARY = "primary"  # 公司公告 / 互动易 / 交易所 / 财报 / 行情微观结构
    SECONDARY = "secondary"  # 卖方研报 / 机构分析
    TERTIARY = "tertiary"  # 媒体新闻 / 网络搜索


SourceStatus = Literal[
    "success_nonempty",
    "success_empty",
    "date_filtered_empty",
    "not_requested",
    "permission_denied",
    "network_failed",
    "parse_failed",
    "timeout",
    "unavailable",
]


class SourceObservation(Frozen):
    """逐数据源的可观测诊断记录，区分“无数据”“时点过滤空”“失败/超时/无权限”。"""

    source: str = Field(
        min_length=1, description="数据源标识，如 tushare.anns_d / pdf_parser / deepseek_search"
    )
    status: SourceStatus = Field(description="抓取/解析状态")
    item_count: int = Field(default=0, ge=0, description="通过时点过滤的有效条数")
    raw_count: int = Field(default=0, ge=0, description="过滤前原始返回条数")
    as_of: Date | None = Field(default=None, description="业务截止日期")
    detail: str | None = Field(default=None, description="补充说明或错误摘要")


class EvidenceSource(Frozen):
    """外部/文档证据的溯源元信息。"""

    source_id: str = Field(min_length=1, description="来源唯一标识，如 url 哈希或文档 ID")
    url: str | None = Field(default=None, description="原始链接")
    title: str | None = Field(default=None, description="文档/网页标题")
    published_at: Date | None = Field(default=None, description="核验后的发布日期")
    tier: EvidenceTier = Field(default=EvidenceTier.TERTIARY, description="可信度层级")
    content_hash: str | None = Field(default=None, description="内容摘要哈希")


# ─────────────────────────── 信息边界 ───────────────────────────


class DbEvidence(Frozen):
    """一条来自数据库或宿主已校验数据源的可验证事实。必须带表名与查询口径。"""

    table: str = Field(description="来源表，如 stock_stk_factor_pro")
    field: str = Field(description="字段名，如 close_qfq")
    value: float | str | None = Field(description="取到的值")
    trade_date: Date = Field(description="数据所属交易日")
    note: str | None = Field(default=None, description="口径说明，如复权方式")
    source_refs: tuple[str, ...] = Field(default=(), description="关联外部/文档来源引用")
    published_at: Date | None = Field(default=None, description="外部证据核验发布日期")
    source_tier: EvidenceTier | None = Field(default=None, description="可信度层级")


class KbClaim(Frozen):
    """一条模型知识断言。**不是数据**，必须标注为知识。"""

    claim: str = Field(description="断言内容，如'该股为行业龙头'")
    confidence: Literal["high", "medium", "low"] = Field(description="模型自评置信度")
    basis: str = Field(description="判断依据，如'公开财报规模与市占率常识'")


class FilterHit(Frozen):
    """一条筛选条件命中记录，说明该标的为什么进入候选池。"""

    condition: str = Field(description="条件表达式，如 'close_qfq/ma20 > 1.15'")
    passed: bool = Field(description="是否通过")
    observed: float | None = Field(default=None, description="实际观测值")


# ─────────────────────────── 标的与上下文 ───────────────────────────


class Security(Frozen):
    ts_code: str = Field(description="Tushare 代码，如 600519.SH")
    name: str = Field(description="股票简称")
    industry: str | None = Field(default=None, description="所属行业（来自 stock_basic）")


class MarketContext(Frozen):
    """喂给决策层的最小上下文。数据已由数据层取好，agent 不得自己查库。"""

    schema_version: int = SCHEMA_VERSION
    trade_date: Date = Field(description="决策基准日")
    universe_size: int = Field(description="当日可交易股票数")
    db_evidence: tuple[DbEvidence, ...] = Field(default=(), description="数据库事实")
    filter_hits: tuple[FilterHit, ...] = Field(default=(), description="筛选命中")
    kb_claims: tuple[KbClaim, ...] = Field(default=(), description="模型知识断言")


class Candidate(Frozen):
    """候选标的：一个标的 + 它的证据包。"""

    security: Security
    score: float = Field(description="筛选层给出的原始分数（非最终决策）")
    context: MarketContext


# ─────────────────────────── Worker 输出 ───────────────────────────


class Decision(Frozen):
    """决策层单个投资人对单个标的的结论。"""

    schema_version: int = SCHEMA_VERSION
    agent: str = Field(description="投资人标识，如 buffett / yangjia / zuoshou")
    ts_code: str
    trade_date: Date
    stance: Stance
    conviction: int = Field(ge=0, le=100, description="信心分 0-100，非仓位建议")
    thesis: str = Field(description="核心逻辑，须引用 db_evidence 或标为 kb_claim")
    risks: tuple[str, ...] = Field(default=(), description="反面风险")
    db_evidence: tuple[DbEvidence, ...] = Field(default=(), description="引用的数据事实")
    kb_claims: tuple[KbClaim, ...] = Field(default=(), description="引用的知识断言")
    factor_citations: tuple[dict[str, Any], ...] = Field(
        default=(), description="经宿主校验的策略因子解释条目"
    )
    llm_called: bool = Field(description="是否真正调用了 LLM；False 表示规则兜底")
    degraded_reason: str | None = Field(default=None, description="未调用 LLM 的原因")

    @field_validator("thesis")
    @classmethod
    def _thesis_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("thesis 不能为空；无观点请用 stance=pass")
        return v


class AnalysisBrief(Frozen):
    """分析层对单个标的的产出（研报 / 舆情）。"""

    schema_version: int = SCHEMA_VERSION
    agent: str = Field(description="analyst 标识，如 report / sentiment")
    ts_code: str
    trade_date: Date
    summary: str
    key_points: tuple[str, ...] = Field(default=())
    db_evidence: tuple[DbEvidence, ...] = Field(default=())
    kb_claims: tuple[KbClaim, ...] = Field(default=())
    source_observations: tuple[SourceObservation, ...] = Field(
        default=(), description="逐数据源抓取与解析诊断"
    )
    evidence_sources: tuple[EvidenceSource, ...] = Field(
        default=(), description="本次研究引用的文档/搜索来源元数据"
    )
    llm_called: bool
    degraded_reason: str | None = None


# ─────────────────────────── 任务与结果信封 ───────────────────────────


class JobKind(str, Enum):
    DAILY_SIGNAL = "daily_signal"
    BACKTEST = "backtest"
    FACTOR_RESEARCH = "factor_research"


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    DEGRADED = "degraded"  # 完成但降级（如 LLM 未调用）


DEFAULT_MAX_MODEL_CALLS = 200


class Budget(Frozen):
    """LLM 成本闸门。超限必须降级并标记，不得静默假装分析过。"""

    max_llm_calls: int = Field(default=DEFAULT_MAX_MODEL_CALLS, ge=0)
    max_cost_usd: float = Field(default=2.0, ge=0)
    used_llm_calls: int = Field(default=0, ge=0)
    used_cost_usd: float = Field(default=0.0, ge=0)

    @property
    def exhausted(self) -> bool:
        return self.used_llm_calls >= self.max_llm_calls or self.used_cost_usd >= self.max_cost_usd


class Job(Frozen):
    """队列里的一条任务。可序列化落盘，支持断点续跑。"""

    schema_version: int = SCHEMA_VERSION
    job_id: str = Field(description="幂等键：kind:date:agent，重复入队应被去重")
    kind: JobKind
    trade_date: Date
    payload: dict[str, Any] = Field(default_factory=dict)
    attempts: int = Field(default=0, ge=0)
    status: JobStatus = JobStatus.PENDING
    error: str | None = None


class RunReport(Frozen):
    """一次完整运行的结果信封，落盘为 JSON。"""

    schema_version: int = SCHEMA_VERSION
    run_id: str
    trade_date: Date
    kind: JobKind
    started_at: str = Field(description="ISO8601")
    finished_at: str | None = None
    status: JobStatus = JobStatus.PENDING
    decisions: tuple[Decision, ...] = Field(default=())
    briefs: tuple[AnalysisBrief, ...] = Field(default=())
    budget: Budget = Field(default_factory=Budget)
    errors: tuple[str, ...] = Field(default=())
