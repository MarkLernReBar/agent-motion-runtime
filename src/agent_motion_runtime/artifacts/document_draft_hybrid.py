"""Hybrid document draft lifecycle: inline streaming draft promoted to full artifact."""

from __future__ import annotations

import re
import uuid
from typing import Any

from .envelope import _write_custom_wire, emit_artifact_upsert

__all__ = [
    "ACTIVE_DOCUMENT_DRAFT_INLINE_UI_ID",
    "INLINE_MAX_PROSE_WORDS",
    "word_count",
    "should_promote_document_draft",
    "build_document_draft_inline_ui_message",
    "stream_document_draft_inline",
    "promote_document_draft_to_artifact",
    "emit_document_draft_hybrid_from_component",
    "remove_document_draft_inline",
    "new_document_draft_artifact_id",
]

ACTIVE_DOCUMENT_DRAFT_INLINE_UI_ID = "active-document-draft-inline"
INLINE_MAX_PROSE_WORDS = 200


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", str(text or "")))


def should_promote_document_draft(
    content: str,
    *,
    editable: bool = True,
    force_complete: bool = False,
    user_opened_drawer: bool = False,
) -> bool:
    if force_complete or user_opened_drawer:
        return True
    if editable:
        return True
    return word_count(content) > INLINE_MAX_PROSE_WORDS


def build_document_draft_inline_ui_message(
    props: dict[str, Any],
    *,
    message_id: str | None = None,
    merge: bool = False,
    ui_id: str | None = None,
) -> dict[str, Any]:
    payload = {
        "docType": props.get("docType") or props.get("doc_type") or "document",
        "subject": props.get("subject"),
        "content": props.get("content") or props.get("body") or "",
        "artifactId": props.get("artifactId") or props.get("artifact_id"),
    }
    metadata: dict[str, Any] = {"merge": merge}
    if message_id:
        metadata["message_id"] = message_id
    return {
        "type": "ui",
        "id": ui_id or ACTIVE_DOCUMENT_DRAFT_INLINE_UI_ID,
        "name": "documentDraftInline",
        "props": payload,
        "metadata": metadata,
    }


def _build_remove_ui_message(ui_id: str) -> dict[str, Any]:
    return {"type": "remove-ui", "id": ui_id}


def stream_document_draft_inline(
    *,
    artifact_id: str,
    doc_type: str,
    subject: str | None,
    content: str,
    message_id: str | None = None,
    ui_id: str | None = None,
) -> dict[str, Any] | None:
    """Emit or merge an inline draft preview message on the custom wire."""
    ui_message = build_document_draft_inline_ui_message(
        {
            "docType": doc_type,
            "subject": subject,
            "content": content,
            "artifactId": artifact_id,
        },
        message_id=message_id,
        merge=True,
        ui_id=ui_id,
    )
    return ui_message if _write_custom_wire(ui_message) else None


def promote_document_draft_to_artifact(
    *,
    artifact_id: str,
    motion: str,
    doc_type: str,
    subject: str | None,
    body: str,
    editable: bool = True,
    send_action: dict[str, Any] | None = None,
    ui_id: str | None = None,
    open_drawer: bool = False,
    component_name: str | None = None,
    extra_props: dict[str, Any] | None = None,
) -> bool:
    """Promote an inline draft into a full ``document_draft`` artifact and remove inline UI."""
    draft_props: dict[str, Any] = {
        "docType": doc_type,
        "subject": subject,
        "body": body,
        "editable": editable,
    }
    if send_action:
        draft_props["sendAction"] = send_action
    if isinstance(extra_props, dict):
        for key, value in extra_props.items():
            if key not in draft_props and value is not None:
                draft_props[key] = value
    wire_payload: dict[str, Any] = draft_props
    if component_name:
        wire_payload = {
            "componentName": component_name,
            "props": draft_props,
        }
    promoted = emit_artifact_upsert(
        artifact_id,
        "document_draft",
        motion,
        wire_payload,
        status="complete",
        open_drawer=open_drawer,
    )
    if promoted and ui_id:
        remove_document_draft_inline(ui_id)
    return promoted


def _document_draft_fields_from_payload(
    component_name: str,
    payload: dict[str, Any],
) -> tuple[str, str | None, str, bool]:
    props = payload if isinstance(payload, dict) else {}
    body = str(
        props.get("body") or props.get("content") or props.get("markdown") or ""
    ).strip()
    subject_raw = str(props.get("subject") or props.get("title") or "").strip()
    subject = subject_raw or None
    doc_type = str(
        props.get("docType") or props.get("doc_type") or component_name or "document"
    ).strip()
    editable = props.get("editable", True)
    if isinstance(editable, str):
        editable = editable.lower() not in ("false", "0", "no")
    return doc_type, subject, body, bool(editable)


def emit_document_draft_hybrid_from_component(
    *,
    artifact_id: str,
    component_name: str,
    payload: dict[str, Any],
    motion: str = "single_write",
    status: str = "complete",
    open_drawer: bool = False,
    select: bool = False,
    actions: list[dict[str, Any]] | None = None,
) -> bool:
    """Stream an inline draft preview, then promote to full artifact when rules match."""
    doc_type, subject, body, editable = _document_draft_fields_from_payload(
        component_name,
        payload,
    )
    ui_id = ACTIVE_DOCUMENT_DRAFT_INLINE_UI_ID
    streamed = stream_document_draft_inline(
        artifact_id=artifact_id,
        doc_type=doc_type,
        subject=subject,
        content=body,
        ui_id=ui_id,
    )
    force_complete = str(status or "").strip().lower() == "complete"
    if not should_promote_document_draft(
        body,
        editable=editable,
        force_complete=force_complete,
        user_opened_drawer=open_drawer,
    ):
        return streamed is not None

    send_action = None
    if isinstance(payload, dict):
        candidate = payload.get("sendAction") or payload.get("send_action")
        if isinstance(candidate, dict):
            send_action = candidate
    wire_payload = dict(payload) if isinstance(payload, dict) else {}
    if actions:
        wire_payload["actions"] = actions

    return promote_document_draft_to_artifact(
        artifact_id=artifact_id,
        motion=motion or "single_write",
        doc_type=doc_type,
        subject=subject,
        body=body,
        editable=editable,
        send_action=send_action,
        ui_id=ui_id,
        open_drawer=open_drawer or select,
        component_name=component_name,
        extra_props=wire_payload,
    )


def remove_document_draft_inline(ui_id: str) -> bool:
    return _write_custom_wire(_build_remove_ui_message(ui_id))


def new_document_draft_artifact_id(prefix: str = "draft") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"
