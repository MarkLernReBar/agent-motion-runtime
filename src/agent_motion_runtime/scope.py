"""Concurrency-safe workspace aperture and narrowing-only subagent scope enforcement."""

from __future__ import annotations

import contextvars
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ScopeEscalationError",
    "WorkspaceContext",
    "SpawnContext",
    "set_scope",
    "get_account_id",
    "get_user_id",
    "within_aperture",
    "narrow_capabilities",
    "spawn_subagent",
]

_active_account_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "active_account_id", default=None
)
_active_user_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "active_user_id", default=None
)


class ScopeEscalationError(PermissionError):
    """Raised when a child context attempts to widen account aperture or capabilities."""


@dataclass(frozen=True)
class WorkspaceContext:
    """Per-invocation isolated aperture passed into an agent or subagent run.

    An empty ``account_id`` represents no active aperture; callers fail closed.
    """

    account_id: str = ""
    user_id: str | None = None
    tenant_id: str | None = None
    capability_scope: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpawnContext:
    """Recorded parent-to-child delegation context and trace metadata."""

    subagent_name: str
    parent_ctx: WorkspaceContext
    child_ctx: WorkspaceContext
    parent_run_id: str
    step_summary: str


def set_scope(account_id: str | None, user_id: str | None = None) -> None:
    """Set the single-threaded CLI ContextVar fallback (runtime context always takes precedence)."""
    _active_account_id.set(account_id)
    _active_user_id.set(user_id)


def _configurable(key: str) -> str | None:
    try:
        from langgraph.config import get_config

        cfg = get_config()
    except Exception:
        return None
    if not cfg:
        return None
    configurable = cfg.get("configurable") or {}
    val = configurable.get(key)
    return str(val) if val else None


def get_account_id(runtime: Any | None = None) -> str | None:
    """Resolve ``account_id`` per invocation: runtime context, runnable config, then CLI fallback."""
    if runtime is not None:
        ctx = getattr(runtime, "context", None)
        if ctx is not None:
            aid = getattr(ctx, "account_id", None)
            if aid:
                return str(aid)
    aid = _configurable("account_id")
    if aid:
        return aid
    return _active_account_id.get()


def get_user_id(runtime: Any | None = None) -> str | None:
    """Resolve ``user_id`` per invocation: runtime context, runnable config, then CLI fallback."""
    if runtime is not None:
        ctx = getattr(runtime, "context", None)
        if ctx is not None:
            uid = getattr(ctx, "user_id", None)
            if uid:
                return str(uid)
    uid = _configurable("user_id")
    if uid:
        return uid
    return _active_user_id.get()


def within_aperture(child_account: str, parent_ctx: WorkspaceContext) -> bool:
    """Return True only when ``child_account`` stays within ``parent_ctx.account_id``."""
    parent_acct = (parent_ctx.account_id or "").strip()
    child_acct = (child_account or "").strip()
    if not parent_acct or not child_acct:
        return False
    return child_acct == parent_acct


def narrow_capabilities(
    parent_scope: tuple[str, ...],
    requested: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    """Derive a child capability scope guaranteed to be a subset of ``parent_scope``.

    Raises ``ScopeEscalationError`` if ``requested`` includes any capability absent
    from ``parent_scope``.
    """
    parent_set = frozenset(parent_scope)
    if requested is None:
        return tuple(parent_scope)
    requested_tuple = tuple(requested)
    escalated = [cap for cap in requested_tuple if cap not in parent_set]
    if escalated:
        raise ScopeEscalationError(
            f"Subagent requested capabilities outside parent scope: {escalated!r}"
        )
    return requested_tuple


def spawn_subagent(
    name: str,
    parent_ctx: WorkspaceContext,
    *,
    account_id: str | None = None,
    requested_capabilities: tuple[str, ...] | None = None,
    step_summary: str = "",
    parent_run_id: str = "",
) -> dict[str, Any]:
    """Build a narrowed subagent context and audit trace, rejecting any widening."""
    child_account = account_id if account_id is not None else parent_ctx.account_id
    if not within_aperture(child_account, parent_ctx):
        raise ScopeEscalationError(
            f"Subagent '{name}' attempted to widen scope: "
            f"target={child_account!r} not within parent={parent_ctx.account_id!r}"
        )

    child_caps = narrow_capabilities(parent_ctx.capability_scope, requested_capabilities)
    child_ctx = WorkspaceContext(
        account_id=child_account,
        user_id=parent_ctx.user_id,
        tenant_id=parent_ctx.tenant_id,
        capability_scope=child_caps,
    )
    spawn = SpawnContext(
        subagent_name=name,
        parent_ctx=parent_ctx,
        child_ctx=child_ctx,
        parent_run_id=parent_run_id,
        step_summary=step_summary,
    )
    return {
        "context": child_ctx,
        "spawn": spawn,
        "trace": {
            "subagent_name": name,
            "account_id": child_account,
            "parent_run_id": parent_run_id,
            "step_summary": step_summary,
            "capability_scope": child_caps,
        },
    }
