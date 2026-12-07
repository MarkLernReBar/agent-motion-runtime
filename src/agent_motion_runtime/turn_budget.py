"""Per-turn tool execution budget that forces final synthesis before recursion limits."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from .context import ToolResultMessage, extract_hints

__all__ = [
    "DEFAULT_MAX_TOOL_CALLS",
    "MAX_TOOL_CALLS_ENV",
    "reset_turn_execution_budget",
    "is_ping_turn",
    "max_tool_calls_for_context",
    "tool_attempts",
    "should_force_finalize",
    "TurnExecutionBudgetMiddleware",
]

DEFAULT_MAX_TOOL_CALLS = 28
MAX_TOOL_CALLS_ENV = "AGENT_MAX_TOOL_CALLS_PER_TURN"
_TURN_TOOL_ATTEMPTS_KEY = "turn_tool_attempts"
_FORCE_FINALIZE_KEY = "force_finalize_turn"


def reset_turn_execution_budget(context: Any | None) -> None:
    """Clear per-turn tool counters at the start of a new user turn."""
    if context is None:
        return
    hints = extract_hints(context)
    hints.pop(_TURN_TOOL_ATTEMPTS_KEY, None)
    hints.pop(_FORCE_FINALIZE_KEY, None)


def _runtime_context(runtime: Any) -> Any | None:
    if runtime is None:
        return None
    return getattr(runtime, "context", None)


def is_ping_turn(context: Any | None) -> bool:
    if context is None:
        return False
    hints = extract_hints(context)
    return hints.get("turnbrief_mode") == "ping" or hints.get("turn_mode") == "ping"


def max_tool_calls_for_context(
    context: Any | None,
    *,
    default_limit: int = DEFAULT_MAX_TOOL_CALLS,
    override_limit: int | None = None,
) -> int:
    if is_ping_turn(context):
        return 0
    if override_limit is not None:
        return max(1, min(int(override_limit), 80))
    raw = (os.getenv(MAX_TOOL_CALLS_ENV) or str(default_limit)).strip()
    try:
        value = int(raw)
    except ValueError:
        value = default_limit
    return max(1, min(value, 80))


def tool_attempts(context: Any | None) -> int:
    if context is None:
        return 0
    hints = extract_hints(context)
    try:
        return int(hints.get(_TURN_TOOL_ATTEMPTS_KEY) or 0)
    except (TypeError, ValueError):
        return 0


def _increment_tool_attempts(context: Any) -> int:
    hints = extract_hints(context)
    count = tool_attempts(context) + 1
    hints[_TURN_TOOL_ATTEMPTS_KEY] = count
    return count


def should_force_finalize(
    context: Any | None,
    *,
    override_limit: int | None = None,
) -> bool:
    if context is None:
        return False
    if is_ping_turn(context):
        return True
    hints = extract_hints(context)
    if hints.get(_FORCE_FINALIZE_KEY):
        return True
    return tool_attempts(context) >= max_tool_calls_for_context(
        context, override_limit=override_limit
    )


def _tool_call_id(tool_call: Any) -> str:
    if isinstance(tool_call, dict):
        return str(tool_call.get("id") or tool_call.get("tool_call_id") or "").strip()
    return str(
        getattr(tool_call, "id", None) or getattr(tool_call, "tool_call_id", None) or ""
    ).strip()


def _budget_error_message(
    context: Any,
    *,
    blocked: bool,
    override_limit: int | None = None,
) -> str:
    if is_ping_turn(context):
        return (
            "Connectivity check: respond in one short sentence with your verdict. "
            "Do not call tools, subagents, or retrieval."
        )
    limit = max_tool_calls_for_context(context, override_limit=override_limit)
    if blocked:
        return (
            f"Tool budget exhausted ({limit} calls this turn). "
            "Respond now with your verdict using context and tool results already "
            "in the thread. Do not call more tools."
        )
    return (
        f"Tool budget reached ({limit} calls). Finalize the turn in prose only; "
        "do not call more tools."
    )


def _default_error_factory(content: str, tool_call_id: str) -> Any:
    return ToolResultMessage(content=content, tool_call_id=tool_call_id, status="error")


class TurnExecutionBudgetMiddleware:
    """Cap tool-call attempts per turn and strip tools on the forced finalize pass."""

    name = "turn_execution_budget"

    def __init__(
        self,
        *,
        max_tool_calls: int | None = None,
        error_factory: Callable[[str, str], Any] = _default_error_factory,
    ) -> None:
        self.max_tool_calls = max_tool_calls
        self._error_factory = error_factory

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        context = _runtime_context(getattr(request, "runtime", None))
        if context is not None and should_force_finalize(
            context, override_limit=self.max_tool_calls
        ):
            extract_hints(context)[_FORCE_FINALIZE_KEY] = True
            request = request.override(tools=[], tool_choice=None)
        return handler(request)

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        context = _runtime_context(getattr(request, "runtime", None))
        if context is not None and should_force_finalize(
            context, override_limit=self.max_tool_calls
        ):
            extract_hints(context)[_FORCE_FINALIZE_KEY] = True
            request = request.override(tools=[], tool_choice=None)
        return await handler(request)

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        context = _runtime_context(getattr(request, "runtime", None))
        if context is None:
            return handler(request)

        count = _increment_tool_attempts(context)
        limit = max_tool_calls_for_context(context, override_limit=self.max_tool_calls)

        if count > limit:
            extract_hints(context)[_FORCE_FINALIZE_KEY] = True
            return self._error_factory(
                _budget_error_message(context, blocked=True, override_limit=self.max_tool_calls),
                _tool_call_id(getattr(request, "tool_call", None)),
            )

        if count == limit:
            extract_hints(context)[_FORCE_FINALIZE_KEY] = True

        return handler(request)

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        context = _runtime_context(getattr(request, "runtime", None))
        if context is None:
            return await handler(request)

        count = _increment_tool_attempts(context)
        limit = max_tool_calls_for_context(context, override_limit=self.max_tool_calls)

        if count > limit:
            extract_hints(context)[_FORCE_FINALIZE_KEY] = True
            return self._error_factory(
                _budget_error_message(context, blocked=True, override_limit=self.max_tool_calls),
                _tool_call_id(getattr(request, "tool_call", None)),
            )

        if count == limit:
            extract_hints(context)[_FORCE_FINALIZE_KEY] = True

        return await handler(request)
