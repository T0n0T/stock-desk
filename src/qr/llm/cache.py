"""LLM 调用缓存：内容寻址，让回测可重放且不烧钱。

为什么需要
----------
回测 5 年 × 10 只 × 2 投资人 ≈ 3.6 万次调用。每次都真调既慢又贵，
而且**同样的输入必须得到同样的结果**，否则回测不可复现。

设计
----
key = sha256(model + prompt_version + system + user)
* 同 key 只调一次，命中直接复用
* 存 SQLite：单文件、无服务、支持按 key 精确查
* **prompt_version 进 key**：改了人格或方法论，旧缓存自动失效，
  不会用旧提示词的结论污染新回测

为什么不存向量库
----------------
这里要的是「同样输入精确命中」，不是「找相似」。向量检索会给出近似的
错误结果，而且无法解释为什么命中——对回测是灾难。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

CACHE_DB = Path("/home/pi/Documents/agents/quant-research/data/llm_cache.sqlite")


def _connect() -> sqlite3.Connection:
    CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(CACHE_DB), timeout=30)
    con.execute(
        """CREATE TABLE IF NOT EXISTS llm_cache (
               key TEXT PRIMARY KEY,
               model TEXT NOT NULL,
               prompt_version TEXT NOT NULL,
               payload TEXT NOT NULL,
               tokens INTEGER DEFAULT 0,
               created_at TEXT DEFAULT CURRENT_TIMESTAMP
           )"""
    )
    con.commit()
    return con


def make_key(*, model: str, prompt_version: str, system: str, user: str) -> str:
    h = hashlib.sha256()
    for part in (model, prompt_version, system, user):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")  # 分隔符，防拼接歧义
    return h.hexdigest()


def get(key: str) -> dict | None:
    con = _connect()
    try:
        row = con.execute("SELECT payload FROM llm_cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None
    finally:
        con.close()


def put(key: str, *, model: str, prompt_version: str, payload: dict,
        tokens: int = 0) -> None:
    con = _connect()
    try:
        con.execute(
            "INSERT OR REPLACE INTO llm_cache(key,model,prompt_version,payload,tokens)"
            " VALUES(?,?,?,?,?)",
            (key, model, prompt_version, json.dumps(payload, ensure_ascii=False), tokens),
        )
        con.commit()
    finally:
        con.close()


def stats() -> dict:
    con = _connect()
    try:
        n, tok = con.execute(
            "SELECT count(*), coalesce(sum(tokens),0) FROM llm_cache"
        ).fetchone()
        return {"entries": n, "tokens": tok}
    finally:
        con.close()
