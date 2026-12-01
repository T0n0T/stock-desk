"""Load and validate the declarative role registry."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from stock_desk.contracts import Frozen
from stock_desk.factors.models import StrategyFactorBinding
from stock_desk.router.models import InvestorDefinition

ROLE_DIR = Path(__file__).parent


class Manifest(Frozen):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    kind: Literal["researcher", "investor", "router", "evolution"]
    display_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    policy_id: str | None = None
    strategy_version: str | None = None
    pool: str | None = None
    mode: Literal["persona", "strict_rules"] | None = None
    factors: tuple[StrategyFactorBinding, ...] = ()

    @model_validator(mode="after")
    def validate_kind(self):
        investor_fields = (self.policy_id, self.strategy_version, self.pool, self.mode)
        if self.kind == "investor" and not all(investor_fields):
            raise ValueError("investor role requires policy, version, pool and mode")
        if self.kind != "investor" and (any(investor_fields) or self.factors):
            raise ValueError("only investors can declare policy and account settings")
        return self


class Role(Manifest):
    soul: str
    skill: str

    @property
    def prompt(self) -> str:
        return f"{self.soul}\n\n{self.skill}"

    def definition(self) -> InvestorDefinition:
        if self.kind != "investor":
            raise ValueError("role is not an investor")
        return InvestorDefinition(
            investor=self.name,
            display_name=self.display_name,
            account_id=f"{self.name}-paper",
            strategy_version=self.strategy_version,
            mode=self.mode,
        )


def load_roles(root: Path = ROLE_DIR) -> dict[str, Role]:
    from stock_desk.factors.builtin import DEFAULT_REGISTRY
    from stock_desk.policy.rules import get_policy
    from stock_desk.research.pools import POOLS

    roles = {}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or directory.name.startswith("_"):
            continue
        manifest = Manifest.model_validate(
            yaml.safe_load((directory / "manifest.yaml").read_text())
        )
        if manifest.name != directory.name:
            raise ValueError(f"role name must match directory: {directory.name}")
        soul, skill = (
            (directory / name).read_text(encoding="utf-8").strip()
            for name in ("SOUL.md", "SKILL.md")
        )
        if not soul or not skill:
            raise ValueError(f"empty role prompt: {manifest.name}")
        role = Role(**manifest.model_dump(), soul=soul, skill=skill)
        if role.kind == "investor":
            policy = get_policy(role.policy_id, role.strategy_version)
            if role.pool not in POOLS or policy.investor != role.name:
                raise ValueError(f"unknown pool or inconsistent policy: {role.name}")
            seen_factors: set[tuple[str, str]] = set()
            for binding in role.factors:
                key = (binding.factor_id, binding.factor_version)
                if key in seen_factors:
                    raise ValueError(f"duplicate factor binding in {role.name}: {key}")
                seen_factors.add(key)
                if not DEFAULT_REGISTRY.has(binding.factor_id, binding.factor_version):
                    raise ValueError(
                        f"unknown factor binding in {role.name}: {binding.factor_id}@{binding.factor_version}"
                    )
        roles[role.name] = role
    for required in ("researcher", "router"):
        if required not in roles or roles[required].kind != required:
            raise ValueError(f"missing {required} role")
    return roles
