"""Turn context protocols, runtime message envelopes, and request adapters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "ActionState",
    "FocalEntity",
    "PageHints",
    "TurnContext",
    "RuntimeContext",
    "RuntimeEnvelope",
    "TextMessage",
    "SystemPromptMessage",
    "ToolResultMessage",
    "ModelCallRequest",
    "ToolCallInvocation",
    "extract_hints",
]


class ActionState(StrEnum):
    """Lifecycle state for proposed writes during an interactive turn."""

    IDLE = "idle"
    DRAFT_PENDING = "draft_pending"
    EXECUTING = "executing"
    COMPLETED = "completed"


class FocalEntity(BaseModel):
    """Resolved entity reference bound to the active turn."""

    model_config = ConfigDict(frozen=True)

    entity_type: str
    entity_id: str
    name: str = ""


class PageHints(BaseModel):
    """Mutable per-turn hint bag carried on a turn context."""

    hints: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class TurnContext(Protocol):
    """Structural contract for per-invocation turn context objects."""

    org_id: str
    user_id: str | None
    account_id: str
    focal_entities: Sequence[Any]
    action_state: Any
    pending_action: Any


class RuntimeContext(BaseModel):
    """Default concrete ``TurnContext`` carrying scope, focal entities, and turn hints."""

    org_id: str = ""
    user_id: str | None = None
    account_id: str = ""
    workspace_id: str = ""
    focal_entities: list[FocalEntity] = Field(default_factory=list)
    action_state: ActionState = ActionState.IDLE
    pending_action: dict[str, Any] | None = None
    capability_scope: tuple[str, ...] = ()
    page: PageHints = Field(default_factory=PageHints)

    @property
    def hints(self) -> dict[str, Any]:
        return self.page.hints


@dataclass
class RuntimeEnvelope:
    """Framework-neutral stand-in for a LangGraph runtime carrier."""

    context: Any


@dataclass(frozen=True)
class TextMessage:
    """Minimal role-tagged chat message compatible with LangChain message duck-typing."""

    role: str
    content: Any
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def type(self) -> str:
        return self.role


@dataclass(frozen=True)
class SystemPromptMessage:
    """Minimal system message container."""

    content: str
    role: str = "system"

    @property
    def type(self) -> str:
        return "system"


@dataclass(frozen=True)
class ToolResultMessage:
    """Minimal tool-result message returned by middleware short-circuits."""

    content: str
    tool_call_id: str = ""
    status: str = "ok"
    role: str = "tool"

    @property
    def type(self) -> str:
        return "tool"


@dataclass
class ModelCallRequest:
    """Framework-neutral model request supporting immutable ``override(...)``."""

    messages: list[Any]
    system_message: Any = None
    runtime: Any = None
    tools: list[Any] = field(default_factory=list)
    tool_choice: Any = None

    def override(self, **kwargs: Any) -> ModelCallRequest:
        return ModelCallRequest(
            messages=kwargs.get("messages", self.messages),
            system_message=kwargs.get("system_message", self.system_message),
            runtime=kwargs.get("runtime", self.runtime),
            tools=kwargs.get("tools", self.tools),
            tool_choice=kwargs.get("tool_choice", self.tool_choice),
        )


@dataclass
class ToolCallInvocation:
    """Framework-neutral tool-call request passed to tool middleware."""

    tool_call: dict[str, Any]
    state: dict[str, Any] = field(default_factory=dict)
    runtime: Any = None
    tool: Any = None


def extract_hints(context: Any) -> dict[str, Any]:
    """Return (and initialize when mutable) the per-turn hints dict on ``context``."""
    page = getattr(context, "page", None)
    if page is not None:
        hints = getattr(page, "hints", None)
        if not isinstance(hints, dict):
            hints = {}
            page.hints = hints
        return hints
    hints = getattr(context, "hints", None)
    if isinstance(hints, dict):
        return hints
    if hasattr(context, "__dict__"):
        context.__dict__["hints"] = {}
        return context.__dict__["hints"]
    return {}
