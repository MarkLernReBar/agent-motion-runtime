"""Declarative tool progress narration that forbids generic 'Working' fallbacks."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Iterable
from typing import Any

__all__ = [
    "DEFAULT_TOOL_NARRATION",
    "NarrationRegistry",
    "narration_label",
    "validate_tool_narrations",
    "ProgressNarrationMiddleware",
]

DEFAULT_TOOL_NARRATION: dict[str, str] = {
    "graph_find": "Looking up graph context",
    "graph_facts_about": "Looking up entity facts",
    "graph_traverse": "Checking connected records",
    "timeline_window": "Scanning recent activity",
    "timeline_last_meaningful": "Finding the last meaningful touch",
    "pattern_applicable": "Checking learned patterns",
    "search_semantic": "Searching the knowledge base",
    "semantic_search_content": "Searching document and transcript bodies",
    "episode_body": "Opening the source episode",
    "account_read": "Reading account history",
    "record_read": "Reading records",
    "record_write": "Preparing the update",
    "task": "Delegating to a specialist subagent",
    "write_todos": "Planning the work",
    "read_todos": "Checking the plan",
}


class NarrationRegistry:
    """Declarative registry mapping tool names to specific progress narration labels."""

    def __init__(self, labels: dict[str, str] | None = None) -> None:
        self._labels: dict[str, str] = dict(DEFAULT_TOOL_NARRATION)
        if labels:
            self._labels.update(labels)

    def register(self, tool_name: str, label: str) -> None:
        cleaned = str(label or "").strip()
        if not cleaned or cleaned.lower() == "working":
            raise ValueError("Narration label must be specific and cannot be 'Working'")
        self._labels[str(tool_name).strip()] = cleaned

    def get(self, tool_name: str) -> str | None:
        return self._labels.get(str(tool_name or "").strip())


def _label_from_tool_description(tool: Any) -> str | None:
    if tool is None:
        return None
    func = getattr(tool, "func", None)
    coroutine = getattr(tool, "coroutine", None)
    candidates = [
        getattr(tool, "description", None),
        getattr(func, "__doc__", None) if func is not None else None,
        getattr(coroutine, "__doc__", None) if coroutine is not None else None,
    ]
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        lines = inspect.cleandoc(candidate).splitlines()
        if not lines:
            continue
        first = re.sub(r"\s+", " ", lines[0].strip()).rstrip(".:;")
        if not first or first.lower() == "working":
            continue
        return first[:96]
    return None


def narration_label(
    tool_name: str,
    tool: Any = None,
    *,
    registry: NarrationRegistry | None = None,
) -> str:
    """Return a specific progress narration label or raise ``KeyError``."""
    cleaned = str(tool_name or "").strip()
    mapped = (
        registry.get(cleaned) if registry is not None else DEFAULT_TOOL_NARRATION.get(cleaned)
    )
    if mapped:
        return mapped
    derived = _label_from_tool_description(tool)
    if derived:
        return derived
    raise KeyError(f"Missing progress narration label for tool {cleaned!r}")


def validate_tool_narrations(
    tools: Iterable[Any],
    *,
    registry: NarrationRegistry | None = None,
) -> None:
    """Fail at boot if any visible tool cannot produce a specific narration label."""
    missing: list[str] = []
    for tool in tools:
        name = str(getattr(tool, "name", "") or "").strip()
        if not name:
            continue
        try:
            narration_label(name, tool, registry=registry)
        except KeyError:
            missing.append(name)
    if missing:
        joined = ", ".join(sorted(set(missing)))
        raise RuntimeError(f"Missing progress narration labels for tools: {joined}")


def _tool_name(request: Any) -> str:
    tool = getattr(request, "tool", None)
    name = getattr(tool, "name", None)
    if isinstance(name, str) and name.strip():
        return name.strip()
    tool_call = getattr(request, "tool_call", None)
    if isinstance(tool_call, dict):
        return str(tool_call.get("name") or "").strip()
    return str(getattr(tool_call, "name", "") or "").strip()


def _result_status(result: Any) -> str:
    if getattr(result, "status", None) == "error":
        return "error"
    return "done"


class ProgressNarrationMiddleware:
    """Emit structured status updates before and after every tool execution."""

    name = "progress_narration"

    def __init__(
        self,
        *,
        registry: NarrationRegistry | None = None,
        emitter: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.registry = registry
        self._emitter = emitter

    def _emit(self, label: str, tool_name: str, status: str) -> None:
        if self._emitter is None:
            return
        phase = "failed" if status == "error" else "running"
        try:
            self._emitter(
                {
                    "phase": phase,
                    "tool": tool_name,
                    "status": status,
                    "detail": label,
                    "activity": {"label": label},
                }
            )
        except Exception:
            return

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        tool_name = _tool_name(request)
        label = narration_label(tool_name, getattr(request, "tool", None), registry=self.registry)
        self._emit(label, tool_name, "running")
        try:
            result = handler(request)
        except Exception:
            self._emit(label, tool_name, "error")
            raise
        self._emit(label, tool_name, _result_status(result))
        return result

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        tool_name = _tool_name(request)
        label = narration_label(tool_name, getattr(request, "tool", None), registry=self.registry)
        self._emit(label, tool_name, "running")
        try:
            result = await handler(request)
        except Exception:
            self._emit(label, tool_name, "error")
            raise
        self._emit(label, tool_name, _result_status(result))
        return result
