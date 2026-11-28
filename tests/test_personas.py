"""人格文件测试：目录结构 + 缺失告警。

人格文件丢失是最隐蔽的失效——不报错、报告照出，但模型变成通用助手。
这组测试就是防这个。
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from qr.agents.base import PERSONA_DIR, get_investor, list_investors


def test_persona_dir_layout():
    """每个投资人一个文件夹，里面 SOUL.md + SKILL.md。"""
    for name in list_investors():
        d = PERSONA_DIR / name
        assert d.is_dir(), f"{name} 缺少人格目录 {d}"
        assert (d / "SOUL.md").exists(), f"{name} 缺少 SOUL.md"
        assert (d / "SKILL.md").exists(), f"{name} 缺少 SKILL.md"


def test_persona_health_all_good():
    for name in list_investors():
        h = get_investor(name, llm=None).persona_health()
        assert all(h.values()), f"{name} 人格不完整: {h}"


def test_system_prompt_contains_soul_content():
    """system prompt 必须真的带上人格正文，不能只有硬约束。"""
    w = get_investor("buffett", llm=None)
    p = w.build_system_prompt()
    soul = (PERSONA_DIR / "buffett" / "SOUL.md").read_text(encoding="utf-8")
    # frontmatter 去掉后的第一句正文应出现在 prompt 里
    body = soul.split("---", 2)[2].strip() if soul.startswith("---") else soul
    first_line = next(
        (ln.strip() for ln in body.splitlines() if ln.strip() and not ln.startswith("#")),
        "",
    )
    assert first_line, "SOUL.md 没有正文"
    assert first_line[:20] in p, "人格正文未进入 system prompt"


def test_missing_persona_warns():
    """人格文件缺失必须告警，不许静默退化。"""
    import qr.agents.base as b

    w = get_investor("buffett", llm=None)
    orig = b.PERSONA_DIR
    try:
        b.PERSONA_DIR = Path("/tmp/qr_no_such_personas")
        with pytest.warns(RuntimeWarning, match="缺少人格文件"):
            p = w.build_system_prompt()
    finally:
        b.PERSONA_DIR = orig
    # 退化后只剩硬约束，明显更短
    assert len(p) < 400, "缺失人格时 prompt 应显著变短"


def test_persona_health_reports_missing():
    import qr.agents.base as b

    w = get_investor("buffett", llm=None)
    orig = b.PERSONA_DIR
    try:
        b.PERSONA_DIR = Path("/tmp/qr_no_such_personas")
        h = w.persona_health()
    finally:
        b.PERSONA_DIR = orig
    assert h == {"soul": False, "skill": False}
