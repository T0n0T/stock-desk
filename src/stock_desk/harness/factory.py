"""Compile Deep Agents graphs with explicit model and execution allowlists."""

from functools import wraps
from threading import RLock

from deepagents import SubAgentMiddleware, create_deep_agent
from deepagents.backends import StateBackend
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from pydantic_core import to_jsonable_python


class CallBudget:
    def __init__(self, limit, lock):
        self.limit, self.lock, self.used = limit, lock, 0
        # Tools share SQLite connections and researcher caches. Model calls only
        # take the budget lock and can run while another role is using a tool.
        self.tool_lock = RLock()

    def consume(self):
        with self.lock:
            if self.used >= self.limit:
                raise ValueError("harness model call budget exhausted")
            self.used += 1


class ToolBoundary(AgentMiddleware):
    def __init__(self, allowed, subagents, budget):
        self.allowed, self.subagents, self.budget = set(allowed), set(subagents), budget

    def wrap_model_call(self, request, handler):
        self.budget.consume()
        return handler(
            request.override(tools=[tool for tool in request.tools if tool.name in self.allowed])
        )

    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        name = call["name"]
        if name not in self.allowed or (
            name == "task" and call["args"].get("subagent_type") not in self.subagents
        ):
            return ToolMessage(
                content="Tool or role unavailable in this phase",
                name=name,
                tool_call_id=call["id"],
                status="error",
            )
        if name == "task":
            return handler(request)
        with self.budget.tool_lock:
            try:
                return handler(request)
            except (ValueError, RuntimeError, OSError) as exc:
                return ToolMessage(
                    content=str(exc), name=name, tool_call_id=call["id"], status="error"
                )


def _json_tool(tool):
    @wraps(tool)
    def execute(*args, **kwargs):
        return to_jsonable_python(tool(*args, **kwargs))

    return execute


def compile_role(role, model, tools, budget, *, instruction="", subagents=()):
    backend = StateBackend()
    allowed = [tool.__name__ for tool in tools]
    middleware = []
    if subagents:
        allowed.append("task")
        middleware.append(SubAgentMiddleware(backend=backend, subagents=subagents))
    middleware.append(ToolBoundary(allowed, [spec["name"] for spec in subagents], budget))
    return create_deep_agent(
        model=model,
        name=role.name,
        tools=[_json_tool(tool) for tool in tools],
        system_prompt=f"{role.prompt}\n\n{instruction}",
        backend=backend,
        subagents=subagents,
        middleware=middleware,
    )
