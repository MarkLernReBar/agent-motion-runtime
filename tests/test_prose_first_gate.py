"""Unit tests for the prose-before-artifact gate and ProseFirstMiddleware."""

from __future__ import annotations

import asyncio
import unittest

from agent_motion_runtime.context import (
    RuntimeContext,
    RuntimeEnvelope,
    TextMessage,
    ToolCallInvocation,
    ToolResultMessage,
)
from agent_motion_runtime.prose_gate import (
    PROSE_GATED_TOOLS,
    ProseFirstMiddleware,
    format_prose_gate_rejection,
    has_streamed_prose,
    is_prose_gated_tool,
    record_coordinator_prose_delta,
    reset_coordinator_prose_counter,
    streamed_prose_chars,
)


def _human(text: str) -> TextMessage:
    return TextMessage(role="human", content=text)


def _ai(content, tool_calls=None) -> TextMessage:
    return TextMessage(role="assistant", content=content, tool_calls=tool_calls or [])


def _run_gate(request: ToolCallInvocation) -> tuple[ToolResultMessage, bool]:
    mw = ProseFirstMiddleware()
    calls = {"ran": False}

    def handler(req: ToolCallInvocation) -> ToolResultMessage:
        calls["ran"] = True
        return ToolResultMessage(content="ok", tool_call_id="tc-1")

    result = mw.wrap_tool_call(request, handler)
    return result, calls["ran"]


class ProseGateLogicTests(unittest.TestCase):
    def test_artifact_emitters_are_gated(self) -> None:
        self.assertTrue(is_prose_gated_tool("emit_artifact"))
        self.assertTrue(is_prose_gated_tool("emit_component_artifact"))
        self.assertTrue(is_prose_gated_tool("emit_insight_card_preview"))

    def test_control_tools_not_gated(self) -> None:
        for name in ("ask", "propose_action", "write_todos", "chip_entity", "cite_source", ""):
            self.assertFalse(is_prose_gated_tool(name), f"{name!r} should not be gated")

    def test_no_prose_after_user_turn(self) -> None:
        messages = [_human("what's the status of Acme?")]
        self.assertEqual(streamed_prose_chars(messages), 0)
        self.assertFalse(has_streamed_prose(messages))

    def test_tool_call_only_ai_message_is_not_prose(self) -> None:
        messages = [
            _human("status of Acme?"),
            _ai("", tool_calls=[{"name": "record_read", "args": {}, "id": "t1"}]),
        ]
        self.assertFalse(has_streamed_prose(messages))

    def test_visible_prose_counts(self) -> None:
        messages = [
            _human("status of Acme?"),
            _ai("Acme is at risk: the CTO has been silent for 12 days."),
        ]
        self.assertTrue(has_streamed_prose(messages))
        self.assertGreater(streamed_prose_chars(messages), 12)

    def test_only_current_turn_prose_counts(self) -> None:
        messages = [
            _human("first question"),
            _ai("Here is a long verdict from the previous turn."),
            _human("second question"),
        ]
        self.assertFalse(has_streamed_prose(messages))

    def test_content_blocks_text_is_counted(self) -> None:
        messages = [
            _human("status?"),
            _ai([{"type": "text", "text": "Acme is healthy and on track."}]),
        ]
        self.assertTrue(has_streamed_prose(messages))

    def test_rejection_message_matches_contract(self) -> None:
        msg = format_prose_gate_rejection("emit_artifact")
        self.assertTrue(msg.startswith("prose-before-artifact rule: emit a prose verdict first"))
        self.assertIn("emit_artifact", msg)

    def test_gated_set_is_frozen(self) -> None:
        self.assertIsInstance(PROSE_GATED_TOOLS, frozenset)

    def test_wire_prose_chars_satisfy_gate_without_state_message(self) -> None:
        messages = [_human("list deals")]
        self.assertFalse(has_streamed_prose(messages))
        self.assertTrue(has_streamed_prose(messages, wire_prose_chars=40))


class ProseFirstMiddlewareTests(unittest.TestCase):
    def test_gated_emit_without_prose_is_rejected(self) -> None:
        request = ToolCallInvocation(
            tool_call={"name": "emit_artifact", "args": {}, "id": "tc-1"},
            state={"messages": [_human("status of Acme?")]},
        )
        result, ran = _run_gate(request)
        self.assertFalse(ran)
        self.assertIsInstance(result, ToolResultMessage)
        self.assertIn("prose-before-artifact rule", result.content)
        self.assertEqual(result.status, "error")

    def test_gated_emit_with_prose_runs(self) -> None:
        request = ToolCallInvocation(
            tool_call={"name": "emit_artifact", "args": {}, "id": "tc-1"},
            state={
                "messages": [
                    _human("status of Acme?"),
                    _ai("Acme is at risk: the CTO has been silent 12 days."),
                ]
            },
        )
        result, ran = _run_gate(request)
        self.assertTrue(ran)
        self.assertEqual(result.content, "ok")

    def test_ungated_tool_always_runs(self) -> None:
        request = ToolCallInvocation(
            tool_call={"name": "record_read", "args": {}, "id": "tc-1"},
            state={"messages": [_human("who owns Acme?")]},
        )
        result, ran = _run_gate(request)
        self.assertTrue(ran)
        self.assertEqual(result.content, "ok")

    def test_gated_emit_allows_when_wire_prose_streamed(self) -> None:
        ctx = RuntimeContext(org_id="org-1", user_id="user-1")
        record_coordinator_prose_delta(
            ctx,
            "I found three active accounts with open technical reviews.",
        )
        request = ToolCallInvocation(
            tool_call={"name": "emit_artifact", "args": {}, "id": "tc-1"},
            state={"messages": [_human("show accounts table")]},
            runtime=RuntimeEnvelope(ctx),
        )
        result, ran = _run_gate(request)
        self.assertTrue(ran)
        self.assertEqual(result.content, "ok")

        reset_coordinator_prose_counter(ctx)
        result_after_reset, ran_after_reset = _run_gate(request)
        self.assertFalse(ran_after_reset)
        self.assertEqual(result_after_reset.status, "error")

    def test_async_gate_rejects_without_prose(self) -> None:
        request = ToolCallInvocation(
            tool_call={"name": "emit_insight_card_preview", "args": {}, "id": "tc-1"},
            state={"messages": [_human("status of Acme?")]},
        )
        mw = ProseFirstMiddleware()

        async def handler(req: ToolCallInvocation) -> ToolResultMessage:
            return ToolResultMessage(content="ok", tool_call_id="tc-1")

        result = asyncio.run(mw.awrap_tool_call(request, handler))
        self.assertIsInstance(result, ToolResultMessage)
        self.assertIn("prose-before-artifact rule", result.content)
