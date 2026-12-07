"""Offline end-to-end demonstration of agent-motion-runtime guarantees (zero API keys)."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from agent_motion_runtime import (
    AllowlistCapabilityScope,
    ArtifactUpsertEnvelope,
    FocalEntity,
    GateSettings,
    ModelCallRequest,
    MotionRoutingMiddleware,
    Operation,
    ProseFirstMiddleware,
    RunContext,
    RuntimeContext,
    RuntimeEnvelope,
    ScopeEscalationError,
    SystemPromptMessage,
    TextMessage,
    ToolCallInvocation,
    ToolResultMessage,
    Trigger,
    TurnExecutionBudgetMiddleware,
    WorkspaceContext,
    classify_motions,
    configure_stream_writer,
    emit_artifact_upsert,
    evaluate_delegated,
    record_coordinator_prose_delta,
    reset_stream_writer,
    spawn_subagent,
)


def demo_motion_routing() -> None:
    print("--- 1. Motion classification injecting only the active motion skill ---")
    ctx = RuntimeContext(
        org_id="org_acme",
        user_id="user_alex",
        account_id="northstar",
        focal_entities=[
            FocalEntity(entity_type="account", entity_id="acct_ns", name="Northstar Logistics")
        ],
    )
    req = ModelCallRequest(
        messages=[TextMessage(role="human", content="who owns the Northstar Logistics account?")],
        system_message=SystemPromptMessage(content="You are an operational assistant."),
        runtime=RuntimeEnvelope(ctx),
    )
    motions = classify_motions(req.messages, ctx)
    mw = MotionRoutingMiddleware()
    routed_prompt = ""

    def capture(next_req: ModelCallRequest) -> str:
        nonlocal routed_prompt
        routed_prompt = next_req.system_message.content
        return "routed"

    mw.wrap_model_call(req, capture)
    assert motions == ["quick_lookup"]
    assert "# Motion: quick_lookup" in routed_prompt
    assert "# Motion: builder_handoff" not in routed_prompt
    assert "chip_entity" in routed_prompt
    print(
        f"routed motions={motions} prompt_chars={len(routed_prompt)} "
        "active_skill_injected=True unrelated_skills_excluded=True"
    )


def demo_prose_before_artifact_gate() -> None:
    print("\n--- 2. Prose-before-artifact gate blocking silent card dumps ---")
    mw = ProseFirstMiddleware()
    ctx = RuntimeContext(org_id="org_acme", user_id="user_alex")
    rt = RuntimeEnvelope(ctx)
    executed = 0

    def emit_handler(req: ToolCallInvocation) -> ToolResultMessage:
        nonlocal executed
        executed += 1
        return ToolResultMessage(content="artifact emitted", tool_call_id=req.tool_call["id"])

    silent_req = ToolCallInvocation(
        tool_call={"id": "tc-1", "name": "emit_artifact"},
        state={"messages": [TextMessage(role="human", content="status of Northstar?")]},
        runtime=rt,
    )
    blocked = mw.wrap_tool_call(silent_req, emit_handler)
    assert blocked.status == "error" and executed == 0
    print(f"silent emit_artifact blocked: status={blocked.status} tool_executed={executed}")

    record_coordinator_prose_delta(
        ctx,
        "Northstar Logistics is in technical validation with 2 open milestones.",
    )
    allowed = mw.wrap_tool_call(silent_req, emit_handler)
    assert allowed.status == "ok" and executed == 1
    print(f"post-prose emit_artifact allowed: status={allowed.status} tool_executed={executed}")


def demo_turn_budget_forced_synthesis() -> None:
    print("\n--- 3. Turn-budget cap forcing synthesis before recursion blowup ---")
    ctx = RuntimeContext(org_id="org_acme", user_id="user_alex")
    rt = RuntimeEnvelope(ctx)
    mw = TurnExecutionBudgetMiddleware(max_tool_calls=2)
    tool_runs = 0

    def tool_handler(req: ToolCallInvocation) -> ToolResultMessage:
        nonlocal tool_runs
        tool_runs += 1
        return ToolResultMessage(content="row", tool_call_id=req.tool_call["id"])

    for idx in range(1, 4):
        res = mw.wrap_tool_call(
            ToolCallInvocation(tool_call={"id": f"c{idx}", "name": "record_read"}, runtime=rt),
            tool_handler,
        )
        print(f"tool call #{idx}: status={res.status}")

    final_tools: list[Any] = ["unchanged"]

    def model_handler(req: ModelCallRequest) -> str:
        final_tools[:] = req.tools
        return "final prose synthesis"

    out = mw.wrap_model_call(
        ModelCallRequest(messages=[], runtime=rt, tools=["record_read", "record_write"]),
        model_handler,
    )
    assert tool_runs == 2 and final_tools == [] and out == "final prose synthesis"
    print(f"finalize model pass forced: tools={final_tools} executed_tools={tool_runs}")


def demo_typed_artifact_envelopes() -> None:
    print("\n--- 4. Typed artifact envelope validation and motion allow-list ---")
    captured: list[dict[str, Any]] = []
    configure_stream_writer(captured.append)

    rejected_wire = emit_artifact_upsert("bad_chart", "chart", "quick_lookup", {"chartType": "bar"})
    assert rejected_wire is False and len(captured) == 0

    try:
        ArtifactUpsertEnvelope(
            type="artifact_upsert",
            artifact_id="bad_chart",
            artifact_type="chart",
            motion="quick_lookup",
            payload={"chartType": "bar"},
        )
        raise AssertionError("expected ValidationError")
    except ValidationError:
        print("disallowed chart under quick_lookup rejected by envelope validator + wire emitter")

    ok = emit_artifact_upsert(
        "card_ns",
        "entity_card",
        "quick_lookup",
        {"entityType": "account", "entityId": "acct_ns", "title": "Northstar Logistics"},
        status="complete",
    )
    assert ok is True and len(captured) == 1
    print(
        f"allowed entity_card emitted: type={captured[0]['type']} "
        f"artifact_type={captured[0]['artifact_type']} status={captured[0]['status']}"
    )
    reset_stream_writer()


def demo_max_composed_capability_gate() -> None:
    print("\n--- 5. Algebraic three-bit gate (gate composes by max) and aperture narrowing ---")
    parent_ws = WorkspaceContext(
        account_id="northstar",
        user_id="alex",
        capability_scope=("kg_read",),
    )
    try:
        spawn_subagent("rogue_worker", parent_ws, account_id="clearpath")
        raise AssertionError("widening should fail")
    except ScopeEscalationError:
        print("subagent cross-account widening blocked: ScopeEscalationError")

    parent_ctx = RunContext(
        workspace_id="ws_1",
        account_id="northstar",
        trigger=Trigger.MANUAL_INTERACTIVE,
        stream_attached=True,
        capability_scope=AllowlistCapabilityScope(allowed_kinds=frozenset({"kg_read"})),
    )
    escalated_child_ctx = RunContext(
        workspace_id="ws_1",
        account_id="northstar",
        trigger=Trigger.SUBAGENT,
        stream_attached=False,
        capability_scope=AllowlistCapabilityScope(
            allowed_kinds=frozenset({"kg_read", "external_send"}),
            preauthorized_kinds=frozenset({"external_send"}),
        ),
    )
    decision = evaluate_delegated(
        Operation(kind="external_send"),
        parent_ctx,
        escalated_child_ctx,
        GateSettings(writeback_mode="gated_live"),
    )
    assert decision.allow is False and decision.enforcement == "reject"
    print(
        f"subagent external_send escalation rejected by max gate: "
        f"allow={decision.allow} tier={decision.tier} enforcement={decision.enforcement}"
    )


def main() -> None:
    demo_motion_routing()
    demo_prose_before_artifact_gate()
    demo_turn_budget_forced_synthesis()
    demo_typed_artifact_envelopes()
    demo_max_composed_capability_gate()
    print("\nDEMO OK")


if __name__ == "__main__":
    main()
