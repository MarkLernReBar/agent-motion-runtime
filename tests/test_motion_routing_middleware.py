"""Unit tests for MotionRoutingMiddleware, MotionSkillRegistry, and deterministic motion routing."""

from __future__ import annotations

import asyncio

import pytest

from agent_motion_runtime.context import (
    ActionState,
    FocalEntity,
    ModelCallRequest,
    RuntimeContext,
    RuntimeEnvelope,
    SystemPromptMessage,
    TextMessage,
)
from agent_motion_runtime.motions import (
    BUILDER_HANDOFF,
    CLARIFICATION,
    DEEP_READ,
    META_BRIEF,
    MOTIONS,
    MULTI_STEP_ACTION,
    QUICK_LOOKUP,
    RECOVERY,
    SINGLE_WRITE,
    STRATEGIC_REASONING,
    MotionRoutingMiddleware,
    MotionSkillRegistry,
    build_motion_preamble,
    classify_motion,
    classify_motions,
    load_motion_skill,
)


def _msg(text: str) -> TextMessage:
    return TextMessage(role="human", content=text)


@pytest.mark.parametrize(
    "prompt,expected",
    [
        # quick_lookup
        ("find Acme's owner", QUICK_LOOKUP),
        ("who owns the Northstar account?", QUICK_LOOKUP),
        ("what's the stage of the Clearpath deal?", QUICK_LOOKUP),
        ("look up the email for Claire Rivera", QUICK_LOOKUP),
        ("show me today's tasks", QUICK_LOOKUP),
        # single_write
        ("update Acme stage to closed-won", SINGLE_WRITE),
        ("log a call with the Northstar contact", SINGLE_WRITE),
        ("create a follow-up task for tomorrow", SINGLE_WRITE),
        ("move the Clearpath deal to negotiation", SINGLE_WRITE),
        # multi_step_action
        ("update Acme to closed-won, then create a renewal task", MULTI_STEP_ACTION),
        ("log the call and then schedule a follow-up", MULTI_STEP_ACTION),
        ("first create the deal, next assign it to me", MULTI_STEP_ACTION),
        # strategic_reasoning
        ("why is Clearpath at risk?", STRATEGIC_REASONING),
        ("Walk me through the Clearpath risk", STRATEGIC_REASONING),
        ("Walk me through the Harborline - Alex Morgan risk", STRATEGIC_REASONING),
        ("why is the Clearpath deal stalling?", STRATEGIC_REASONING),
        ("prep me for the Acme call", STRATEGIC_REASONING),
        ("brief me on the Northstar relationship", STRATEGIC_REASONING),
        ("should we push to close this quarter?", STRATEGIC_REASONING),
        # deep_read
        ("give me the full picture on Acme", DEEP_READ),
        ("compare the Clearpath and Northstar deals", DEEP_READ),
        ("walk me through the account history", DEEP_READ),
        ("summarize everything about this account", DEEP_READ),
        # builder_handoff
        ("build me an agent that triages inbound tickets", BUILDER_HANDOFF),
        ("design a workflow for onboarding", BUILDER_HANDOFF),
        ("create an engine to score requests", BUILDER_HANDOFF),
        # recovery
        ("that's not right, undo", RECOVERY),
        ("no that's wrong", RECOVERY),
        ("why did you pick that account?", RECOVERY),
        ("revert the last change", RECOVERY),
        # clarification
        ("it?", CLARIFICATION),
        ("that one", CLARIFICATION),
        ("follow up with them", CLARIFICATION),
        ("email them", CLARIFICATION),
        ("send a follow-up to her", CLARIFICATION),
        ("update it", CLARIFICATION),
        # meta_brief
        ("what can you do?", META_BRIEF),
        ("remember that I prefer concise answers", META_BRIEF),
        ("call me Alex from now on", META_BRIEF),
    ],
)
def test_classifier_maps_clear_prompts(prompt: str, expected: str) -> None:
    assert classify_motion([_msg(prompt)]) == expected


def test_every_classified_motion_is_canonical() -> None:
    for prompt in [
        "find Acme's owner",
        "update Acme stage to closed-won",
        "why is Clearpath at risk?",
        "build me an agent",
        "that's not right, undo",
        "it?",
        "",
        "asdf qwerty zxcv random noise",
    ]:
        assert classify_motion([_msg(prompt)]) in MOTIONS


def test_bundled_skills_exist_for_every_motion() -> None:
    for motion in MOTIONS:
        skill = load_motion_skill(motion)
        assert skill, f"bundled skill missing for {motion}"
        assert motion in skill


def test_pending_confirmation_continues_single_write() -> None:
    ctx = RuntimeContext(
        org_id="org_1",
        user_id="user_1",
        action_state=ActionState.DRAFT_PENDING,
        pending_action={"action": "update_deal_stage"},
    )
    assert classify_motion([_msg("yes, do it")], ctx) == SINGLE_WRITE


def test_vague_reference_with_focal_entity_is_not_clarification() -> None:
    ctx = RuntimeContext(
        org_id="org_1",
        user_id="user_1",
        focal_entities=[FocalEntity(entity_type="account", entity_id="acme_1", name="Acme")],
    )
    assert classify_motion([_msg("that one")], ctx) != CLARIFICATION


def test_recovery_beats_write_verb() -> None:
    assert classify_motion([_msg("undo that update")]) == RECOVERY


def test_clarification_also_loads_meta_brief() -> None:
    motions = classify_motions([_msg("it?")])
    assert motions[0] == CLARIFICATION
    assert META_BRIEF in motions


def test_decision_question_routes_to_reasoning_not_write() -> None:
    assert classify_motion([_msg("should we update Acme to closed-won?")]) == STRATEGIC_REASONING


def test_reasoning_flavored_write_loads_reasoning_support() -> None:
    motions = classify_motions([_msg("update Acme to closed-won; what's the risk if we wait?")])
    assert SINGLE_WRITE in motions or MULTI_STEP_ACTION in motions
    assert STRATEGIC_REASONING in motions


def test_single_motion_for_plain_lookup() -> None:
    assert classify_motions([_msg("find Acme's owner")]) == [QUICK_LOOKUP]


def test_load_motion_skill_unknown_motion_returns_empty() -> None:
    assert load_motion_skill("not_a_motion") == ""


def test_registry_missing_file_is_graceful(tmp_path) -> None:
    reg = MotionSkillRegistry(
        motions_dir=tmp_path,
        artifacts_skill_path=tmp_path / "missing-artifacts.md",
    )
    assert reg.load_motion(QUICK_LOOKUP) == ""
    assert build_motion_preamble([QUICK_LOOKUP], registry=reg) == ""


def test_build_preamble_present_when_skill_exists(tmp_path) -> None:
    (tmp_path / f"{QUICK_LOOKUP}.md").write_text("LOOKUP SKILL BODY", encoding="utf-8")
    reg = MotionSkillRegistry(
        motions_dir=tmp_path,
        artifacts_skill_path=tmp_path / "missing-artifacts.md",
    )
    preamble = build_motion_preamble([QUICK_LOOKUP], registry=reg)
    assert "LOOKUP SKILL BODY" in preamble
    assert "quick_lookup" in preamble


def test_build_preamble_includes_focal_entity_tool_directive(tmp_path) -> None:
    (tmp_path / f"{STRATEGIC_REASONING}.md").write_text("REASONING SKILL", encoding="utf-8")
    reg = MotionSkillRegistry(motions_dir=tmp_path)
    ctx = RuntimeContext(
        org_id="org_1",
        user_id="user_1",
        focal_entities=[
            FocalEntity(entity_type="deal", entity_id="deal-clearpath", name="Clearpath Q3"),
            FocalEntity(entity_type="account", entity_id="acct-clearpath", name="Clearpath Robotics"),
        ],
    )
    preamble = build_motion_preamble([STRATEGIC_REASONING], ctx, registry=reg)
    assert "chip_entity" in preamble
    assert "deal-clearpath" in preamble
    assert "propose_reasoning_block" in preamble


def test_middleware_prepends_only_active_skill_to_system_prompt(tmp_path) -> None:
    (tmp_path / f"{QUICK_LOOKUP}.md").write_text("QUICK LOOKUP SKILL", encoding="utf-8")
    (tmp_path / f"{DEEP_READ}.md").write_text("DEEP READ SKILL", encoding="utf-8")
    artifacts_file = tmp_path / "artifacts.md"
    artifacts_file.write_text("ARTIFACTS REF", encoding="utf-8")
    reg = MotionSkillRegistry(motions_dir=tmp_path, artifacts_skill_path=artifacts_file)

    middleware = MotionRoutingMiddleware(registry=reg)
    request = ModelCallRequest(
        messages=[_msg("find Acme's owner")],
        system_message=SystemPromptMessage(content="BASE PROMPT"),
    )

    seen: dict[str, str] = {}

    def handler(next_request: ModelCallRequest) -> str:
        seen["system"] = next_request.system_message.content
        return "ok"

    assert middleware.wrap_model_call(request, handler) == "ok"
    assert "QUICK LOOKUP SKILL" in seen["system"]
    assert "DEEP READ SKILL" not in seen["system"]
    assert "ARTIFACTS REF" in seen["system"]
    assert "BASE PROMPT" in seen["system"]
    assert seen["system"].index("QUICK LOOKUP SKILL") < seen["system"].index("BASE PROMPT")


def test_middleware_is_noop_when_skill_missing(tmp_path) -> None:
    reg = MotionSkillRegistry(
        motions_dir=tmp_path,
        artifacts_skill_path=tmp_path / "missing.md",
    )
    middleware = MotionRoutingMiddleware(registry=reg)
    request = ModelCallRequest(
        messages=[_msg("find Acme's owner")],
        system_message=SystemPromptMessage(content="BASE PROMPT"),
    )

    seen: dict[str, str] = {}

    def handler(next_request: ModelCallRequest) -> str:
        seen["system"] = next_request.system_message.content
        return "ok"

    assert middleware.wrap_model_call(request, handler) == "ok"
    assert seen["system"] == "BASE PROMPT"


def test_middleware_never_raises_on_bad_request() -> None:
    middleware = MotionRoutingMiddleware()

    class Broken:
        @property
        def messages(self):
            raise RuntimeError("boom")

        runtime = None

        def override(self, **kwargs):
            raise AssertionError("override should not run")

    assert middleware.wrap_model_call(Broken(), lambda _: "ok") == "ok"


def test_middleware_async_path_prepends_skill(tmp_path) -> None:
    (tmp_path / f"{DEEP_READ}.md").write_text("DEEP READ SKILL", encoding="utf-8")
    artifacts_file = tmp_path / "artifacts.md"
    artifacts_file.write_text("ARTIFACTS REF", encoding="utf-8")
    reg = MotionSkillRegistry(motions_dir=tmp_path, artifacts_skill_path=artifacts_file)

    middleware = MotionRoutingMiddleware(registry=reg)
    request = ModelCallRequest(
        messages=[_msg("give me the full picture on Acme")],
        system_message=SystemPromptMessage(content="BASE"),
        runtime=RuntimeEnvelope(RuntimeContext(org_id="org_1")),
    )

    seen: dict[str, str] = {}

    async def handler(next_request: ModelCallRequest) -> str:
        seen["system"] = next_request.system_message.content
        return "ok"

    assert asyncio.run(middleware.awrap_model_call(request, handler)) == "ok"
    assert "DEEP READ SKILL" in seen["system"]


def test_latest_user_text_ignores_assistant_messages() -> None:
    messages = [
        _msg("find Acme's owner"),
        TextMessage(role="assistant", content="The owner is Claire."),
    ]
    assert classify_motion(messages) == QUICK_LOOKUP
