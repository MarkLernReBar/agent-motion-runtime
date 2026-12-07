"""Motion-to-artifact allow-list enforcing which artifact types each motion may emit."""

from __future__ import annotations

from typing import Final

__all__ = ["MOTION_ARTIFACT_ALLOWLIST", "is_artifact_allowed_for_motion"]

MOTION_ARTIFACT_ALLOWLIST: Final[dict[str, tuple[str, ...]]] = {
    "quick_lookup": ("entity_card",),
    "deep_read": ("entity_card", "data_table", "timeline", "chart"),
    "single_write": ("pending_action_card", "document_draft", "calendar_invite_draft"),
    "multi_step_action": ("plan", "pending_action_card"),
    "strategic_reasoning": ("chart", "timeline"),
    "clarification": ("data_table",),
    "builder_handoff": ("node_canvas",),
    "recovery": ("pending_action_card",),
    "meta_brief": (),
}


def is_artifact_allowed_for_motion(
    motion: str,
    artifact_type: str,
    *,
    allowlist: dict[str, tuple[str, ...]] | None = None,
) -> bool:
    """Return True when ``artifact_type`` is permitted for ``motion``."""
    table = allowlist if allowlist is not None else MOTION_ARTIFACT_ALLOWLIST
    normalized_motion = str(motion or "meta_brief").strip().lower() or "meta_brief"
    allowed = table.get(normalized_motion, table.get("meta_brief", ()))
    return str(artifact_type or "").strip() in allowed
