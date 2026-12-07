"""Unit tests for declarative progress narration and boot validation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent_motion_runtime.context import ToolCallInvocation, ToolResultMessage
from agent_motion_runtime.narration import (
    NarrationRegistry,
    ProgressNarrationMiddleware,
    narration_label,
    validate_tool_narrations,
)


def test_narration_forbids_generic_working_label() -> None:
    reg = NarrationRegistry()
    with pytest.raises(ValueError, match="Working"):
        reg.register("custom_tool", "Working")


def test_validate_tool_narrations_fails_on_unlabeled_tool() -> None:
    good = SimpleNamespace(name="graph_find", description="")
    bad = SimpleNamespace(name="mystery_tool", description="Working")
    with pytest.raises(RuntimeError, match="mystery_tool"):
        validate_tool_narrations([good, bad])


def test_progress_narration_emits_running_and_done() -> None:
    emitted: list[dict] = []
    mw = ProgressNarrationMiddleware(emitter=emitted.append)
    req = ToolCallInvocation(tool_call={"id": "t1", "name": "graph_find"})

    res = mw.wrap_tool_call(req, lambda _: ToolResultMessage(content="ok", tool_call_id="t1"))
    assert res.status == "ok"
    assert [e["status"] for e in emitted] == ["running", "done"]
    assert emitted[0]["detail"] == narration_label("graph_find")
