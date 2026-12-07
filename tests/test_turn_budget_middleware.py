"""Unit tests for per-turn tool execution budgets and forced synthesis."""

from __future__ import annotations

import asyncio

import pytest

from agent_motion_runtime.context import (
    ModelCallRequest,
    PageHints,
    RuntimeContext,
    RuntimeEnvelope,
    ToolCallInvocation,
    ToolResultMessage,
)
from agent_motion_runtime.turn_budget import (
    MAX_TOOL_CALLS_ENV,
    TurnExecutionBudgetMiddleware,
    max_tool_calls_for_context,
    reset_turn_execution_budget,
    should_force_finalize,
    tool_attempts,
)


def test_ping_turn_allows_zero_tool_calls() -> None:
    ctx = RuntimeContext(
        org_id="org_test",
        user_id="user_test",
        page=PageHints(hints={"turnbrief_mode": "ping"}),
    )
    assert max_tool_calls_for_context(ctx) == 0
    assert should_force_finalize(ctx) is True


def test_reset_turn_execution_budget_clears_counters() -> None:
    ctx = RuntimeContext(
        org_id="org_test",
        user_id="user_test",
        page=PageHints(hints={"turn_tool_attempts": 9, "force_finalize_turn": True}),
    )
    reset_turn_execution_budget(ctx)
    assert tool_attempts(ctx) == 0
    assert should_force_finalize(ctx) is False


def test_should_force_finalize_when_attempts_reach_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MAX_TOOL_CALLS_ENV, "3")
    ctx = RuntimeContext(
        org_id="org_test",
        user_id="user_test",
        page=PageHints(hints={"turn_tool_attempts": 3}),
    )
    assert should_force_finalize(ctx) is True


def test_middleware_caps_tools_and_strips_tools_on_finalize_pass() -> None:
    ctx = RuntimeContext(org_id="org_1", user_id="user_1")
    rt = RuntimeEnvelope(ctx)
    mw = TurnExecutionBudgetMiddleware(max_tool_calls=2)

    ran: list[str] = []

    def tool_handler(req: ToolCallInvocation) -> ToolResultMessage:
        ran.append(req.tool_call["id"])
        return ToolResultMessage(content="ok", tool_call_id=req.tool_call["id"])

    r1 = mw.wrap_tool_call(ToolCallInvocation({"id": "c1", "name": "read"}, runtime=rt), tool_handler)
    r2 = mw.wrap_tool_call(ToolCallInvocation({"id": "c2", "name": "read"}, runtime=rt), tool_handler)
    r3 = mw.wrap_tool_call(ToolCallInvocation({"id": "c3", "name": "read"}, runtime=rt), tool_handler)

    assert r1.status == "ok" and r2.status == "ok"
    assert r3.status == "error"
    assert "Tool budget exhausted (2 calls this turn)" in r3.content
    assert ran == ["c1", "c2"]

    seen_tools: list[list] = []

    def model_handler(req: ModelCallRequest) -> str:
        seen_tools.append(req.tools)
        return "synthesized"

    req = ModelCallRequest(messages=[], runtime=rt, tools=["read", "write"], tool_choice="auto")
    assert mw.wrap_model_call(req, model_handler) == "synthesized"
    assert seen_tools == [[]]


def test_middleware_async_blocks_over_budget() -> None:
    ctx = RuntimeContext(org_id="org_1", user_id="user_1")
    rt = RuntimeEnvelope(ctx)
    mw = TurnExecutionBudgetMiddleware(max_tool_calls=1)

    async def tool_handler(req: ToolCallInvocation) -> ToolResultMessage:
        return ToolResultMessage(content="ok", tool_call_id=req.tool_call["id"])

    first = asyncio.run(
        mw.awrap_tool_call(ToolCallInvocation({"id": "c1", "name": "read"}, runtime=rt), tool_handler)
    )
    second = asyncio.run(
        mw.awrap_tool_call(ToolCallInvocation({"id": "c2", "name": "read"}, runtime=rt), tool_handler)
    )
    assert first.status == "ok"
    assert second.status == "error"
