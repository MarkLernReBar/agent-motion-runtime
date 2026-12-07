"""Workspace aperture and narrowing-only subagent scope tests."""

from __future__ import annotations

import pytest

from agent_motion_runtime.scope import (
    ScopeEscalationError,
    WorkspaceContext,
    get_account_id,
    narrow_capabilities,
    set_scope,
    spawn_subagent,
    within_aperture,
)


class _FakeRuntime:
    class context:
        account_id = "northstar"
        user_id = "alex"


class _FakeRuntimeNone:
    context = None


def test_context_accessor_runtime() -> None:
    assert get_account_id(_FakeRuntime()) == "northstar"


def test_context_accessor_fallback() -> None:
    set_scope("clearpath")
    assert get_account_id(_FakeRuntimeNone()) == "clearpath"
    set_scope(None)


def test_scope_narrow_or_equal() -> None:
    parent = WorkspaceContext(account_id="northstar", capability_scope=("read",))
    assert within_aperture("northstar", parent) is True
    assert within_aperture("clearpath", parent) is False


def test_scope_narrow_inherits_and_rejects_escalation() -> None:
    parent = WorkspaceContext(account_id="northstar", capability_scope=("read", "write"))
    assert narrow_capabilities(parent.capability_scope) == ("read", "write")
    assert narrow_capabilities(parent.capability_scope, ("read",)) == ("read",)
    with pytest.raises(ScopeEscalationError):
        narrow_capabilities(parent.capability_scope, ("read", "admin"))


def test_spawn_subagent_enforces_narrowing() -> None:
    parent = WorkspaceContext(
        account_id="northstar",
        user_id="alex",
        capability_scope=("read", "analyze"),
    )
    child = spawn_subagent("researcher", parent, requested_capabilities=("read",))
    assert child["context"].account_id == "northstar"
    assert child["context"].capability_scope == ("read",)

    with pytest.raises(ScopeEscalationError):
        spawn_subagent("rogue", parent, account_id="clearpath")
    with pytest.raises(ScopeEscalationError):
        spawn_subagent("rogue", parent, requested_capabilities=("read", "external_send"))
