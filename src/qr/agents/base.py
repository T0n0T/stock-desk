"""Worker 基类与插槽注册。

为什么 worker 是独立实现而不是 skill
------------------------------------
1. 回测要跑上千次调用（5 年 × 多投资人），不能每次靠读 prompt 现想。
2. 输出必须可校验（Pydantic），否则无法横向比较哪个投资人更强。
3. 换模型/换 prompt 不得改代码结构。

加一个新投资人只需要两步（见 tests/test_agents.py 的示例）：
    @register
    class MyInvestor(InvestorWorker): ...
"""

from __future__ import annotations

import abc
import warnings
from pathlib import Path
from typing import ClassVar

from qr.contracts import Budget, Candidate, Decision

PERSONA_DIR = Path(__file__).parent / "personas"


class WorkerError(RuntimeError):
    pass


class BudgetExhausted(WorkerError):
    """LLM 预算耗尽。必须降级并显式标记，不得静默假装分析过。"""


class InvestorWorker(abc.ABC):
    """决策层投资人的统一接口。子类只需实现 ``judge``。

    约定
    ----
    * ``judge`` 必须返回 Decision，且把 db_evidence / kb_claims 分开填。
    * 不允许在 worker 内直接查数据库——上下文由 router 备好传进来。
    * 不允许编造数据：拿不到证据就给低 conviction 或 stance=pass。

    三层人格
    --------
    * ``soul``   — 我是谁、怎么想问题、怎么说（personas/<name>/SOUL.md）
    * ``skill``  — 分析流程与纪律（personas/<name>/SKILL.md）
    * ``memory`` — 我在这只票上的历史判断（qr.agents.memory）

    三者拼成 system prompt。**soul 和 skill 是文件，改人格不用改代码。**
    """

    #: 唯一标识，用于 job_id 幂等键与结果归档
    name: ClassVar[str] = ""
    #: 中文显示名
    display_name: ClassVar[str] = ""
    #: 该投资人关注的核心维度，用于报告分组
    focus: ClassVar[str] = ""
    #: 策略规则变更后显式升级；账户收益按版本隔离。
    strategy_version: ClassVar[str] = "1"
    strategy_mode: ClassVar[str] = "persona"
    #: 使用哪个候选池（见 qr.factors.pools.POOLS），决定证据字段结构
    pool: ClassVar[str] = "momentum"
    #: 决策层用的模型（必须带 opencode-go/ 前缀才走套餐额度）
    model: ClassVar[str] = "opencode-go/deepseek-v4.1-flash"

    def __init__(
        self, llm=None, budget: Budget | None = None, *, write_memory: bool = True
    ) -> None:
        self.llm = llm
        self.budget = budget or Budget()
        self.write_memory = write_memory

    # ── 人格文件 ──
    def _persona_file(self, kind: str) -> str:
        """读 ``personas/<name>/SOUL.md`` 或 ``SKILL.md``。

        目录按投资人名组织，便于一个投资人扩展出多个文件（如 references/）。
        """
        p = PERSONA_DIR / self.name / f"{kind.upper()}.md"
        if not p.exists():
            # 文件缺失时人格会退化成只剩硬约束，模型变成通用助手——
            # 这是最隐蔽的失效：不报错、结果看着正常，但人格已经没了。
            warnings.warn(
                f"{self.name} 缺少人格文件 {p}，该投资人将以无人格状态运行",
                RuntimeWarning,
                stacklevel=2,
            )
            return ""
        text = p.read_text(encoding="utf-8")
        # 去掉 YAML frontmatter，只把正文给模型
        if text.startswith("---"):
            parts = text.split("---", 2)
            if len(parts) >= 3:
                text = parts[2]
        return text.strip()

    def persona_health(self) -> dict[str, bool]:
        """人格文件完整性。供 CLI/测试检查，避免静默退化。"""
        return {
            kind: (PERSONA_DIR / self.name / f"{kind.upper()}.md").exists()
            for kind in ("soul", "skill")
        }

    def build_system_prompt(self) -> str:
        soul = self._persona_file("soul")
        skill = self._persona_file("skill")
        blocks = [f"你是「{self.display_name}」这个投资人。"]
        if soul:
            blocks.append(soul)
        if skill:
            blocks.append(skill)
        blocks.append(
            "# 硬约束\n"
            "- 你只能使用我提供给你的证据，不许回忆或推断数据库里没有的数字。\n"
            "- 数据事实与你的经验判断必须分开：经验判断一律放 kb_claims 并标注置信度。\n"
            "- 证据不足就降低 conviction 或用 stance=pass，**不许编造**。\n"
            "- 不预测股价点位，不给出买卖建议。"
        )
        return "\n\n".join(blocks)

    @abc.abstractmethod
    def judge(self, candidate: Candidate) -> Decision:
        """对单个候选给出结论。"""

    def _degraded(self, candidate: Candidate, reason: str, *, stance=None) -> Decision:
        """预算耗尽/LLM 不可用时走规则兜底，并如实标记。"""
        from qr.contracts import Stance

        return Decision(
            agent=self.name,
            ts_code=candidate.security.ts_code,
            trade_date=candidate.context.trade_date,
            stance=stance or Stance.NEUTRAL,
            conviction=0,
            thesis=f"未调用 LLM（{reason}），本结论由规则兜底，仅供占位。",
            llm_called=False,
            degraded_reason=reason,
            db_evidence=candidate.context.db_evidence,
        )


_REGISTRY: dict[str, type[InvestorWorker]] = {}


def register(cls: type[InvestorWorker]) -> type[InvestorWorker]:
    """把投资人登记进插槽表。

    同一个类重复导入（模块被重复加载）不应报错——那会让插件系统很脆。
    只有**不同的类抢同一个名字**才报错。
    """
    if not cls.name:
        raise WorkerError(f"{cls.__name__} 必须定义 name")
    existing = _REGISTRY.get(cls.name)
    if existing is not None and existing is not cls:
        raise WorkerError(f"投资人名重复: {cls.name}（已被 {existing.__name__} 占用）")
    _REGISTRY[cls.name] = cls
    return cls


def get_investor(name: str, **kwargs) -> InvestorWorker:
    _load_builtin()
    if name not in _REGISTRY:
        raise WorkerError(f"未注册的投资人: {name}；已注册: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def list_investors() -> list[str]:
    _load_builtin()
    return sorted(_REGISTRY)


def _load_builtin() -> None:
    """导入内置投资人以触发注册。新增投资人需在此加一行。"""
    from qr.agents import buffett, weak_to_strong  # noqa: F401


def all_investors(**kwargs) -> list[InvestorWorker]:
    _load_builtin()
    return [get_investor(n, **kwargs) for n in sorted(_REGISTRY)]
