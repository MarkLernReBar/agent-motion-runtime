"""Unit tests for the motion-to-artifact allow-list."""

from __future__ import annotations

from agent_motion_runtime.artifacts.motion_canon import (
    MOTION_ARTIFACT_ALLOWLIST,
    is_artifact_allowed_for_motion,
)


def test_single_write_allows_document_draft() -> None:
    assert is_artifact_allowed_for_motion("single_write", "document_draft") is True


def test_quick_lookup_rejects_chart() -> None:
    assert is_artifact_allowed_for_motion("quick_lookup", "chart") is False


def test_unknown_motion_falls_back_to_meta_brief_empty_list() -> None:
    assert is_artifact_allowed_for_motion("not_a_motion", "document_draft") is False
    assert MOTION_ARTIFACT_ALLOWLIST["meta_brief"] == ()
