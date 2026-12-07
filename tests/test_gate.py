"""Three-bit capability gate, algebraic max composition, and writeback filter tests."""

from __future__ import annotations

import pytest

from agent_motion_runtime.gate import (
    AllowlistCapabilityScope,
    GateDecision,
    GateSettings,
    Operation,
    RunContext,
    Trigger,
    build_candidate,
    compose_decisions,
    evaluate,
    evaluate_delegated,
    should_persist,
    tier,
)
from agent_motion_runtime.scope import ScopeEscalationError


class _AllowAllScope:
    def permits(self, op: Operation) -> bool:
        return True

    def preauthorized(self, op: Operation) -> bool:
        return False


@pytest.fixture
def ctx() -> RunContext:
    return RunContext(
        workspace_id="ws_1",
        account_id="northstar",
        user_id="alex",
        trigger=Trigger.MANUAL_INTERACTIVE,
        stream_attached=True,
        capability_scope=_AllowAllScope(),
    )


@pytest.fixture
def settings() -> GateSettings:
    return GateSettings(writeback_mode="dry_run")


def test_tier_0_none() -> None:
    assert tier({"durable": False, "unattended": False, "write_blast_radius": False}) == 0


def test_tier_1_low_blast() -> None:
    assert tier({"durable": False, "unattended": False, "write_blast_radius": True}) == 1


def test_tier_2_durable_only() -> None:
    assert tier({"durable": True, "unattended": False, "write_blast_radius": False}) == 2


def test_tier_3_two_bits() -> None:
    assert tier({"durable": True, "unattended": True, "write_blast_radius": False}) == 3
    assert tier({"durable": True, "unattended": False, "write_blast_radius": True}) == 3
    assert tier({"durable": False, "unattended": True, "write_blast_radius": True}) == 3


def test_tier_4_max() -> None:
    assert tier({"durable": True, "unattended": True, "write_blast_radius": True}) == 4


def test_read_tool_tier0(ctx: RunContext, settings: GateSettings) -> None:
    dec = evaluate(Operation(kind="kg_read"), ctx, settings)
    assert dec.allow is True
    assert dec.tier == 0
    assert dec.enforcement == "none"


def test_routine_turn_not_persisted(ctx: RunContext, settings: GateSettings) -> None:
    dec = evaluate(Operation(kind="kg_write", explicit_save=False), ctx, settings)
    assert dec.allow is False
    assert "bloat" in dec.reason.lower()


def test_explicit_save_dry_run_logs(ctx: RunContext, settings: GateSettings) -> None:
    dec = evaluate(Operation(kind="kg_write", explicit_save=True), ctx, settings)
    assert dec.allow is False
    assert dec.enforcement == "log"
    assert "dry_run" in dec.reason


def test_scheduled_kg_write_is_max_gate() -> None:
    scheduled_ctx = RunContext(
        workspace_id="ws_1",
        account_id="northstar",
        trigger=Trigger.SCHEDULED,
        stream_attached=False,
        capability_scope=_AllowAllScope(),
    )
    dec = evaluate(
        Operation(kind="kg_write", explicit_save=True),
        scheduled_ctx,
        GateSettings(writeback_mode="gated_live"),
    )
    assert dec.tier == 4
    assert dec.enforcement == "hitl"
    assert dec.allow is False


def test_sandbox_local_write_low_tier(ctx: RunContext, settings: GateSettings) -> None:
    dec = evaluate(Operation(kind="kg_write", sandbox_local=True), ctx, settings)
    assert dec.tier <= 1


def test_out_of_scope_rejected(settings: GateSettings) -> None:
    no_scope = AllowlistCapabilityScope(allowed_kinds=frozenset({"kg_read"}))
    no_scope_ctx = RunContext(
        workspace_id="ws_1",
        account_id="northstar",
        capability_scope=no_scope,
    )
    dec = evaluate(Operation(kind="kg_write"), no_scope_ctx, settings)
    assert dec.allow is False
    assert dec.enforcement == "reject"


def test_gate_composes_by_max_prevents_subagent_privilege_escalation() -> None:
    live = GateSettings(writeback_mode="gated_live")
    parent_scope = AllowlistCapabilityScope(allowed_kinds=frozenset({"kg_read"}))
    escalated_child_scope = AllowlistCapabilityScope(
        allowed_kinds=frozenset({"kg_read", "kg_write", "external_send"}),
        preauthorized_kinds=frozenset({"kg_write", "external_send"}),
    )

    parent_ctx = RunContext(
        workspace_id="ws_1",
        account_id="northstar",
        trigger=Trigger.MANUAL_INTERACTIVE,
        stream_attached=True,
        capability_scope=parent_scope,
    )
    child_ctx = RunContext(
        workspace_id="ws_1",
        account_id="northstar",
        trigger=Trigger.SUBAGENT,
        stream_attached=False,
        capability_scope=escalated_child_scope,
    )

    # Even though child claims preauthorized external_send, parent denies it -> max wins (reject).
    dec = evaluate_delegated(Operation(kind="external_send"), parent_ctx, child_ctx, live)
    assert dec.allow is False
    assert dec.enforcement == "reject"
    assert dec.tier >= 3


def test_delegated_gate_rejects_cross_account_widening() -> None:
    live = GateSettings(writeback_mode="gated_live")
    parent_ctx = RunContext(workspace_id="ws_1", account_id="northstar")
    child_ctx = RunContext(workspace_id="ws_1", account_id="clearpath", trigger=Trigger.SUBAGENT)
    dec = evaluate_delegated(Operation(kind="kg_read"), parent_ctx, child_ctx, live)
    assert dec.allow is False
    assert dec.enforcement == "reject"
    assert "widening" in dec.reason


def test_allowlist_scope_narrow_rejects_escalation() -> None:
    parent = AllowlistCapabilityScope(allowed_kinds=frozenset({"kg_read", "artifact_create"}))
    child = parent.narrow(allowed_kinds={"kg_read"})
    assert child.permits(Operation(kind="kg_read")) is True
    assert child.permits(Operation(kind="artifact_create")) is False

    with pytest.raises(ScopeEscalationError):
        parent.narrow(allowed_kinds={"kg_read", "external_send"})


def test_compose_decisions_algebraic_properties() -> None:
    d_low = GateDecision(
        allow=True,
        tier=1,
        bits={"durable": False, "unattended": False, "write_blast_radius": True},
        enforcement="log",
        reason="low",
    )
    d_high = GateDecision(
        allow=False,
        tier=4,
        bits={"durable": True, "unattended": True, "write_blast_radius": True},
        enforcement="hitl",
        reason="needs human approval",
    )
    ab = compose_decisions(d_low, d_high)
    ba = compose_decisions(d_high, d_low)
    assert ab.tier == ba.tier == 4
    assert ab.enforcement == ba.enforcement == "hitl"
    assert ab.allow is False and ba.allow is False


def test_writeback_candidate_filter() -> None:
    routine = build_candidate(
        [
            {"role": "user", "content": "What stage is Northstar in?"},
            {"role": "assistant", "content": "Technical validation."},
        ],
        account_id="northstar",
    )
    assert routine is not None
    assert should_persist(routine).persist is False

    explicit = build_candidate(
        [
            {"role": "user", "content": "Remember that Claire prefers async email updates."},
            {"role": "assistant", "content": "Noted."},
        ],
        account_id="northstar",
    )
    assert explicit is not None
    assert should_persist(explicit).persist is True
