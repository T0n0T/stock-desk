"""LLM 薄客户端：只负责「调模型 + 记成本 + 校验结构」。

为什么不用框架
--------------
* 回测要跑上千次调用，框架的隐藏状态会破坏可复现性。
* Budget 闸门、三边界契约都是本项目自定义的，框架接不进去。
* 出错时要能直接断点，不用猜框架内部做了什么。

鉴权
----
复用 Hermes 的 opencode-console provider：执行其 ``key_cmd`` 拿 access_token，
并补 ``x-opencode-session`` 头。**项目内不存任何密钥。**
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel, ValidationError

from qr.contracts import Budget

T = TypeVar("T", bound=BaseModel)

HERMES_CONFIG = Path(os.path.expanduser("~/.hermes/config.yaml"))
PROVIDER_NAME = "opencode-console"


class LlmError(RuntimeError):
    pass


class BudgetExhausted(LlmError):
    pass


class SchemaError(LlmError):
    """模型输出不符合契约。重试一次仍失败则抛此错。"""


@dataclass
class CallStats:
    calls: int = 0
    tokens: int = 0
    seconds: float = 0.0
    cache_hits: int = 0
    models: dict[str, int] = field(default_factory=dict)

    def record(self, model: str, tokens: int, elapsed: float) -> None:
        self.calls += 1
        self.tokens += tokens
        self.seconds += elapsed
        self.models[model] = self.models.get(model, 0) + 1


def _load_provider() -> dict:
    if not HERMES_CONFIG.exists():
        raise LlmError(f"找不到 Hermes 配置: {HERMES_CONFIG}")
    cfg = yaml.safe_load(HERMES_CONFIG.read_text(encoding="utf-8")) or {}
    prov = (cfg.get("providers") or {}).get(PROVIDER_NAME)
    if not prov:
        raise LlmError(f"配置里没有 provider: {PROVIDER_NAME}")
    return prov


def _access_token(prov: dict) -> str:
    """执行 key_cmd 取 token。返回值是 JSON，字段 access_token。"""
    cmd = prov.get("key_cmd")
    if not cmd:
        raise LlmError("provider 缺少 key_cmd")
    r = subprocess.run(cmd, check=False, shell=True, capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise LlmError(f"key_cmd 失败: {r.stderr[:200]}")
    raw = r.stdout.strip()
    try:
        return json.loads(raw)["access_token"]
    except (json.JSONDecodeError, KeyError) as e:
        raise LlmError(f"key_cmd 输出格式异常: {e}") from e


class LlmClient:
    """结构化补全客户端。一个实例内复用 session id（provider 要求会话亲和）。"""

    def __init__(
        self, budget: Budget | None = None, *, timeout: int = 90, cache_enabled: bool = True
    ) -> None:
        self.prov = _load_provider()
        self.budget = budget or Budget()
        self.timeout = timeout
        self.cache_enabled = cache_enabled
        self.session = str(uuid.uuid4())
        self.stats = CallStats()
        self._token: str | None = None

    # ── 底层请求 ──
    def _post(self, model: str, messages: list[dict], max_tokens: int) -> tuple[str, int]:
        if self._token is None:
            self._token = _access_token(self.prov)
        body = json.dumps({"model": model, "messages": messages, "max_tokens": max_tokens}).encode()
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            self.prov.get("session_affinity_header", "x-opencode-session"): self.session,
            **(self.prov.get("extra_headers") or {}),
        }
        api = self.prov["api"].rstrip("/")
        req = urllib.request.Request(f"{api}/chat/completions", data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                d = json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read()[:300].decode("utf-8", "ignore")
            raise LlmError(f"HTTP {e.code}: {detail}") from e
        except Exception as e:  # 网络/超时
            raise LlmError(f"{type(e).__name__}: {e}") from e
        content = (d.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        tokens = int((d.get("usage") or {}).get("total_tokens") or 0)
        return content, tokens

    # ── 对外接口 ──
    def complete_json(
        self,
        *,
        model: str,
        system: str,
        user: str,
        schema: type[T],
        max_tokens: int = 1500,
        retries: int = 1,
        prompt_version: str = "v1",
        use_cache: bool = True,
    ) -> T:
        """要求模型输出符合 ``schema`` 的 JSON，返回已校验的实例。

        **不用 response_format**：provider 兼容性不稳，改成「提示词强约束 +
        Pydantic 校验 + 一次重试」。这样任何模型都能用，失败也明确。

        缓存命中时不计预算、不计 token——那确实没花钱。
        """
        if self.budget.exhausted:
            raise BudgetExhausted(
                f"预算耗尽（calls {self.budget.used_llm_calls}/{self.budget.max_llm_calls}）"
            )

        cache_key = None
        if use_cache and self.cache_enabled:
            from qr.llm import cache as llm_cache

            cache_key = llm_cache.make_key(
                model=model, prompt_version=prompt_version, system=system, user=user
            )
            hit = llm_cache.get(cache_key)
            if hit is not None:
                self.stats.cache_hits += 1
                return schema.model_validate(hit)

        schema_hint = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        sys_msg = (
            f"{system}\n\n"
            "【输出要求】只输出一个 JSON 对象，不要 markdown 代码块、不要解释。\n"
            f"必须严格符合此 JSON Schema：\n{schema_hint}"
        )
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user},
        ]

        last_err: Exception | None = None
        for attempt in range(retries + 1):
            t0 = time.time()
            content, tokens = self._post(model, messages, max_tokens)
            elapsed = time.time() - t0
            self.stats.record(model, tokens, elapsed)
            self.budget = Budget(
                max_llm_calls=self.budget.max_llm_calls,
                max_cost_usd=self.budget.max_cost_usd,
                used_llm_calls=self.budget.used_llm_calls + 1,
                used_cost_usd=self.budget.used_cost_usd,
            )
            try:
                validated = schema.model_validate_json(_strip_fence(content))
            except (ValidationError, json.JSONDecodeError) as e:
                last_err = e
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"你上一次的输出不符合 Schema：{str(e)[:400]}\n"
                        "请只输出修正后的 JSON 对象。",
                    },
                ]
                continue

            if cache_key is not None:
                from qr.llm import cache as llm_cache

                llm_cache.put(
                    cache_key,
                    model=model,
                    prompt_version=prompt_version,
                    payload=validated.model_dump(),
                    tokens=tokens,
                )
            return validated
        raise SchemaError(f"结构化输出校验失败: {str(last_err)[:300]}")


def _strip_fence(s: str) -> str:
    """去掉模型可能加的 ```json 围栏。"""
    t = s.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()
