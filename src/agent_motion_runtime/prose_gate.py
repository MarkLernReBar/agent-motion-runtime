"""Prose-before-artifact gate and coordinator wire prose counter."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from typing import Any

from .context import ToolResultMessage, extract_hints

__all__ = [
    "DEFAULT_MIN_PROSE_CHARS",
    "PROSE_GATED_TOOLS",
    "is_prose_gated_tool",
    "streamed_prose_chars",
    "has_streamed_prose",
    "format_prose_gate_rejection",
    "reset_coordinator_prose_counter",
    "record_coordinator_prose_delta",
    "coordinator_prose_chars_from_runtime",
    "ProseFirstMiddleware",
]

logger = logging.getLogger(__name__)

DEFAULT_MIN_PROSE_CHARS = 12
_COORDINATOR_PROSE_CHARS_KEY = "coordinator_streamed_prose_chars"

PROSE_GATED_TOOLS: frozenset[str] = frozenset(
    {
        "emit_artifact",
        "emit_component_artifact",
        "emit_entity_card",
        "emit_insight_card_preview",
        "emit_daily_brief_preview",
        "emit_briefing",
        "emit_research_report",
        "emit_pipeline_snapshot",
        "emit_call_recording",
        "emit_workflow_execution",
        "emit_agent_spec",
        "emit_outreach_sequence",
        "emit_onboarding_progress",
    }
)


def is_prose_gated_tool(
    tool_name: str,
    *,
    gated_tools: frozenset[str] = PROSE_GATED_TOOLS,
) -> bool:
    """Return whether ``tool_name`` must be preceded by visible assistant prose."""
    return str(tool_name or "") in gated_tools


def _message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in (None, "text"):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _is_human(message: Any) -> bool:
    cls = type(message).__name__.lower()
    if "human" in cls:
        return True
    role = getattr(message, "type", None) or getattr(message, "role", None)
    if role is None and isinstance(message, dict):
        role = message.get("type") or message.get("role")
    return str(role or "").lower() in {"human", "user"}


def _is_ai(message: Any) -> bool:
    cls = type(message).__name__.lower()
    if "aimessage" in cls or cls == "ai":
        return True
    role = getattr(message, "type", None) or getattr(message, "role", None)
    if role is None and isinstance(message, dict):
        role = message.get("type") or message.get("role")
    return str(role or "").lower() in {"ai", "assistant"}


def streamed_prose_chars(messages: Iterable[Any]) -> int:
    """Count visible assistant prose characters produced since the latest user message."""
    ordered = list(messages or [])
    start = 0
    for idx in range(len(ordered) - 1, -1, -1):
        if _is_human(ordered[idx]):
            start = idx + 1
            break
    total = 0
    for message in ordered[start:]:
        if _is_ai(message):
            total += len(_message_text(message).strip())
    return total


def has_streamed_prose(
    messages: Iterable[Any],
    min_chars: int = DEFAULT_MIN_PROSE_CHARS,
    *,
    wire_prose_chars: int = 0,
) -> bool:
    """Return True when state prose or wire-streamed prose meets ``min_chars``."""
    threshold = max(0, int(min_chars))
    return (
        streamed_prose_chars(messages) >= threshold
        or max(0, int(wire_prose_chars)) >= threshold
    )


def format_prose_gate_rejection(tool_name: str) -> str:
    """Build the tool-visible rejection prompting the model to emit prose first."""
    return (
        "prose-before-artifact rule: emit a prose verdict first, then re-emit "
        f"the artifact. Your {tool_name} payload was NOT emitted. Stream at "
        "least one full sentence of the answer in plain language (specific named "
        "entities, dates, amounts), then call this tool again."
    )


def reset_coordinator_prose_counter(context: Any | None) -> None:
    """Clear the wire prose counter at the start of a new user turn."""
    if context is None:
        return
    extract_hints(context).pop(_COORDINATOR_PROSE_CHARS_KEY, None)


def record_coordinator_prose_delta(context: Any, delta: str) -> None:
    """Accumulate visible coordinator text emitted as wire stream deltas."""
    if context is None:
        return
    text = str(delta or "")
    if not text.strip():
        return
    hints = extract_hints(context)
    prior = int(hints.get(_COORDINATOR_PROSE_CHARS_KEY) or 0)
    hints[_COORDINATOR_PROSE_CHARS_KEY] = prior + len(text.strip())


def coordinator_prose_chars_from_runtime(runtime: Any) -> int:
    """Return wire-streamed coordinator prose character count for the active turn."""
    if runtime is None:
        return 0
    context = getattr(runtime, "context", None)
    if context is None:
        return 0
    return int(extract_hints(context).get(_COORDINATOR_PROSE_CHARS_KEY) or 0)


def _tool_call_field(tool_call: Any, key: str) -> Any:
    if isinstance(tool_call, dict):
        return tool_call.get(key)
    return getattr(tool_call, key, None)


def _state_messages(state: Any) -> list[Any]:
    if isinstance(state, dict):
        return list(state.get("messages") or [])
    return list(getattr(state, "messages", None) or [])


def _build_error_message(content: str, tool_call_id: str) -> Any:
    return ToolResultMessage(content=content, tool_call_id=tool_call_id, status="error")


class ProseFirstMiddleware:
    """Block gated artifact emitters until a visible prose verdict has streamed."""

    name = "prose_first"

    def __init__(
        self,
        *,
        gated_tools: frozenset[str] = PROSE_GATED_TOOLS,
        min_prose_chars: int = DEFAULT_MIN_PROSE_CHARS,
        error_factory: Callable[[str, str], Any] = _build_error_message,
    ) -> None:
        self.gated_tools = frozenset(gated_tools)
        self.min_prose_chars = int(min_prose_chars)
        self._error_factory = error_factory

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        rejection = self._gate(request)
        if rejection is not None:
            return rejection
        return handler(request)

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        rejection = self._gate(request)
        if rejection is not None:
            return rejection
        return await handler(request)

    def _gate(self, request: Any) -> Any | None:
        try:
            tool_call = getattr(request, "tool_call", None)
            tool_name = str(_tool_call_field(tool_call, "name") or "")
            if not is_prose_gated_tool(tool_name, gated_tools=self.gated_tools):
                return None
            messages = _state_messages(getattr(request, "state", None))
            wire_chars = coordinator_prose_chars_from_runtime(getattr(request, "runtime", None))
            if has_streamed_prose(
                messages,
                min_chars=self.min_prose_chars,
                wire_prose_chars=wire_chars,
            ):
                return None
            content = format_prose_gate_rejection(tool_name)
            tool_call_id = str(_tool_call_field(tool_call, "id") or "")
            return self._error_factory(content, tool_call_id)
        except Exception:
            logger.debug("prose_first: gate failed; allowing tool call", exc_info=True)
            return None
