"""Typed artifact custom-event envelopes, Pydantic validators, and stream emitters."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, model_validator

from .motion_canon import is_artifact_allowed_for_motion

logger = logging.getLogger(__name__)

ArtifactEventType = Literal[
    "artifact_upsert",
    "artifact_delta",
    "artifact_replace",
    "artifact_status",
    "artifact_open",
    "artifact_select",
    "pending_action_created",
    "canvas_update",
    "suggestion_chips",
]

ARTIFACT_EVENT_TYPES: tuple[str, ...] = (
    "artifact_upsert",
    "artifact_delta",
    "artifact_replace",
    "artifact_status",
    "artifact_open",
    "artifact_select",
    "pending_action_created",
    "canvas_update",
    "suggestion_chips",
)

ArtifactType = Literal[
    "entity_chip",
    "reasoning_block",
    "entity_card",
    "data_table",
    "timeline",
    "chart",
    "plan",
    "document_draft",
    "calendar_invite_draft",
    "node_canvas",
    "form_preview",
    "pending_action_card",
]

ARTIFACT_TYPES: tuple[str, ...] = (
    "entity_chip",
    "reasoning_block",
    "entity_card",
    "data_table",
    "timeline",
    "chart",
    "plan",
    "document_draft",
    "calendar_invite_draft",
    "node_canvas",
    "form_preview",
    "pending_action_card",
)

ArtifactStatus = Literal["streaming", "complete", "error"]
ARTIFACT_STATUSES: tuple[str, ...] = ("streaming", "complete", "error")

Motion = Literal[
    "quick_lookup",
    "deep_read",
    "single_write",
    "multi_step_action",
    "strategic_reasoning",
    "clarification",
    "builder_handoff",
    "recovery",
    "meta_brief",
]


class ArtifactUpsertEnvelope(BaseModel):
    """Pydantic boundary validator for ``artifact_upsert`` and ``artifact_replace`` envelopes."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["artifact_upsert", "artifact_replace"]
    artifact_id: str
    artifact_type: ArtifactType
    motion: Motion
    payload: dict[str, Any]
    status: ArtifactStatus = "streaming"
    open_drawer: bool | None = None
    select: bool | None = None

    @model_validator(mode="after")
    def _check_motion_allowlist(self) -> ArtifactUpsertEnvelope:
        if not is_artifact_allowed_for_motion(self.motion, self.artifact_type):
            raise ValueError(
                f"motion {self.motion!r} cannot emit artifact_type {self.artifact_type!r}"
            )
        return self


def is_reserved_event_type(event_type: str) -> bool:
    """Return True iff ``event_type`` is one of the reserved artifact event types."""
    return event_type in ARTIFACT_EVENT_TYPES


def is_valid_artifact_type(artifact_type: str) -> bool:
    """Return True iff ``artifact_type`` belongs to the canonical artifact vocabulary."""
    return artifact_type in ARTIFACT_TYPES


_CONFIGURED_WRITER: Callable[[dict[str, Any]], Any] | None = None


def configure_stream_writer(writer: Callable[[dict[str, Any]], Any]) -> None:
    """Install a custom stream writer callable (used by tests, demos, and non-LangGraph hosts)."""
    global _CONFIGURED_WRITER
    _CONFIGURED_WRITER = writer


def reset_stream_writer() -> None:
    """Remove any configured stream writer."""
    global _CONFIGURED_WRITER
    _CONFIGURED_WRITER = None


def _resolve_writer() -> Callable[[dict[str, Any]], Any] | None:
    if _CONFIGURED_WRITER is not None:
        return _CONFIGURED_WRITER
    try:
        from langgraph.config import get_stream_writer
    except Exception:
        return None
    try:
        writer = get_stream_writer()
    except Exception:
        return None
    if writer is None or not callable(writer):
        return None
    return writer


def _write_custom_wire(data: dict[str, Any]) -> bool:
    writer = _resolve_writer()
    if writer is None:
        return False
    try:
        writer(data)
    except Exception:
        logger.debug("custom wire: writer raised; degrading silently", exc_info=True)
        return False
    return True


def _write_envelope(envelope: dict[str, Any]) -> bool:
    event_type = envelope.get("type")
    if not isinstance(event_type, str) or not is_reserved_event_type(event_type):
        logger.warning("artifact envelope: refusing non-reserved event type %r", event_type)
        return False
    return _write_custom_wire(envelope)


def emit_artifact_upsert(
    artifact_id: str,
    artifact_type: str,
    motion: str,
    payload: dict[str, Any],
    status: str = "streaming",
    *,
    open_drawer: bool = False,
    select: bool = False,
) -> bool:
    """Validate and emit a reserved ``artifact_upsert`` envelope (best-effort, never raises)."""
    if not is_valid_artifact_type(artifact_type):
        logger.warning("artifact_upsert: unknown artifact_type %r; skipping", artifact_type)
        return False
    if not is_artifact_allowed_for_motion(motion, artifact_type):
        logger.warning(
            "artifact_upsert: motion %r cannot emit artifact_type %r; skipping",
            motion,
            artifact_type,
        )
        return False
    if status not in ARTIFACT_STATUSES:
        logger.warning("artifact_upsert: unknown status %r; skipping", status)
        return False

    envelope: dict[str, Any] = {
        "type": "artifact_upsert",
        "artifact_id": artifact_id,
        "artifact_type": artifact_type,
        "motion": motion,
        "payload": payload,
        "status": status,
    }
    if open_drawer:
        envelope["open_drawer"] = True
    if select:
        envelope["select"] = True
    wrote = _write_envelope(envelope)
    if wrote and open_drawer:
        emit_artifact_open(artifact_id)
    return wrote


def emit_artifact_delta(artifact_id: str, patch: dict[str, Any]) -> bool:
    """Emit an ``artifact_delta`` partial merge patch."""
    return _write_envelope(
        {
            "type": "artifact_delta",
            "artifact_id": artifact_id,
            "patch": patch,
        }
    )


def emit_artifact_replace(
    artifact_id: str,
    artifact_type: str,
    motion: str,
    payload: dict[str, Any],
    status: str = "complete",
) -> bool:
    """Validate and emit a full-payload ``artifact_replace`` envelope."""
    if not is_valid_artifact_type(artifact_type):
        logger.warning("artifact_replace: unknown artifact_type %r; skipping", artifact_type)
        return False
    if not is_artifact_allowed_for_motion(motion, artifact_type):
        logger.warning(
            "artifact_replace: motion %r cannot emit artifact_type %r; skipping",
            motion,
            artifact_type,
        )
        return False
    if status not in ARTIFACT_STATUSES:
        logger.warning("artifact_replace: unknown status %r; skipping", status)
        return False
    return _write_envelope(
        {
            "type": "artifact_replace",
            "artifact_id": artifact_id,
            "artifact_type": artifact_type,
            "motion": motion,
            "payload": payload,
            "status": status,
        }
    )


def emit_artifact_status(artifact_id: str, status: str) -> bool:
    """Emit an ``artifact_status`` lifecycle transition."""
    if status not in ARTIFACT_STATUSES:
        logger.warning("artifact_status: unknown status %r; skipping", status)
        return False
    return _write_envelope(
        {
            "type": "artifact_status",
            "artifact_id": artifact_id,
            "status": status,
        }
    )


def emit_artifact_open(artifact_id: str) -> bool:
    """Emit an ``artifact_open`` drawer-open request."""
    return _write_envelope({"type": "artifact_open", "artifact_id": artifact_id})


def emit_artifact_select(artifact_id: str) -> bool:
    """Emit an ``artifact_select`` focus selection event."""
    return _write_envelope({"type": "artifact_select", "artifact_id": artifact_id})


_COMPONENT_ARTIFACT_TYPE_BY_NAME: dict[str, str] = {
    "daily_brief": "document_draft",
    "recommendation_feed": "data_table",
    "task_list": "data_table",
    "account_360": "entity_card",
    "relationship_map": "node_canvas",
    "pattern_promotion_digest": "data_table",
    "call_recording": "timeline",
    "draft_email": "document_draft",
    "email_draft": "document_draft",
    "meeting_brief": "document_draft",
    "account_brief": "document_draft",
    "deal_health_card": "entity_card",
    "research_dossier": "document_draft",
    "calendar_invite": "calendar_invite_draft",
    "pipeline_snapshot": "data_table",
    "data_table": "data_table",
    "plan": "plan",
}

_DEFAULT_COMPONENT_ARTIFACT_TYPE = "entity_card"


def resolve_component_artifact_type(
    name: str,
    *,
    overrides: dict[str, str] | None = None,
) -> str:
    """Map a component name onto a reserved ``artifact_type``, degrading to ``entity_card``."""
    lookup = _COMPONENT_ARTIFACT_TYPE_BY_NAME
    if overrides:
        lookup = {**_COMPONENT_ARTIFACT_TYPE_BY_NAME, **overrides}
    candidate = lookup.get(str(name or "").strip().lower())
    if candidate and is_valid_artifact_type(candidate):
        return candidate
    return _DEFAULT_COMPONENT_ARTIFACT_TYPE


def emit_component_artifact_event(
    *,
    component_name: str,
    artifact_id: str,
    payload: dict[str, Any],
    motion: str = "meta_brief",
    actions: list[dict[str, Any]] | None = None,
    status: str = "complete",
    open_drawer: bool = False,
    select: bool = False,
) -> bool:
    """Emit a component artifact mapped onto a reserved ``artifact_type``."""
    artifact_type = resolve_component_artifact_type(component_name)
    wire_payload: dict[str, Any] = {
        "componentName": str(component_name or ""),
        "props": payload if isinstance(payload, dict) else {},
    }
    if actions:
        wire_payload["actions"] = actions
    if artifact_type == "document_draft":
        from .document_draft_hybrid import emit_document_draft_hybrid_from_component

        effective_motion = motion if motion != "meta_brief" else "single_write"
        return emit_document_draft_hybrid_from_component(
            artifact_id=artifact_id,
            component_name=str(component_name or ""),
            payload=payload if isinstance(payload, dict) else {},
            motion=effective_motion,
            status=status,
            open_drawer=open_drawer,
            select=select,
            actions=actions,
        )
    return emit_artifact_upsert(
        artifact_id=artifact_id,
        artifact_type=artifact_type,
        motion=motion,
        payload=wire_payload,
        status=status,
        open_drawer=open_drawer,
        select=select,
    )


def emit_entity_card_artifact(
    artifact_id: str,
    *,
    entity_type: str,
    entity_id: str,
    title: str,
    motion: str = "deep_read",
    subtitle: str = "",
    fields: list[dict[str, Any]] | None = None,
    chips: list[EntityRef] | None = None,
    health: str | None = None,
    actions: list[ArtifactAction] | None = None,
    status: str = "complete",
    open_drawer: bool = False,
    select: bool = False,
) -> bool:
    """Emit an ``entity_card`` artifact with camelCase payload fields."""
    card_props: dict[str, Any] = {
        "entityType": str(entity_type or "").strip(),
        "entityId": str(entity_id or "").strip(),
        "title": str(title or "").strip(),
    }
    if subtitle:
        card_props["subtitle"] = subtitle
    if fields:
        card_props["fields"] = fields
    if chips:
        card_props["chips"] = chips
    if health:
        card_props["health"] = health
    if actions:
        card_props["actions"] = actions
    return emit_artifact_upsert(
        artifact_id=artifact_id,
        artifact_type="entity_card",
        motion=motion,
        payload={"componentName": "entity_card", "props": card_props},
        status=status,
        open_drawer=open_drawer,
        select=select,
    )


# ---------------------------------------------------------------------------
# CamelCase wire payload TypedDict contracts
# ---------------------------------------------------------------------------


class EntityRef(TypedDict, total=False):
    entityType: str
    entityId: str
    label: str
    engine: str


class ArtifactAction(TypedDict, total=False):
    id: str
    label: str
    blastRadius: str
    reversible: bool


class EntityChipPayload(TypedDict, total=False):
    entityType: str
    entityId: str
    label: str
    subtitle: str


class ReasoningBlockItem(TypedDict, total=False):
    label: str
    detail: str
    citation: str


class ReasoningBlockPayload(TypedDict, total=False):
    heading: str
    items: list[ReasoningBlockItem]


class EntityCardField(TypedDict, total=False):
    label: str
    value: Any
    emphasis: str


class EntityCardPayload(TypedDict, total=False):
    entityType: str
    entityId: str
    title: str
    subtitle: str
    fields: list[EntityCardField]
    chips: list[EntityRef]
    health: str
    actions: list[ArtifactAction]


class DataTableColumn(TypedDict, total=False):
    key: str
    label: str
    sortable: bool
    type: str
    align: str


class DataTableCell(TypedDict, total=False):
    value: Any
    entityRef: EntityRef
    tone: str


class DataTableDefaultSort(TypedDict, total=False):
    key: str
    direction: str


class DataTablePayload(TypedDict, total=False):
    columns: list[DataTableColumn]
    rows: list[dict[str, DataTableCell]]
    defaultSort: DataTableDefaultSort
    footerSummary: dict[str, Any]
    caption: str


class TimelineEvent(TypedDict, total=False):
    ts: str
    title: str
    body: Any
    type: str
    entityRef: EntityRef
    flag: str


class TimelineRange(TypedDict, total=False):
    start: str
    end: str


class TimelinePayload(TypedDict, total=False):
    events: list[TimelineEvent]
    range: TimelineRange


class ChartPoint(TypedDict, total=False):
    x: Any
    y: float


class ChartSeries(TypedDict, total=False):
    name: str
    points: list[ChartPoint]
    accentToken: str


class ChartAnnotation(TypedDict, total=False):
    x: Any
    y: float
    label: str
    tone: str


class ChartPayload(TypedDict, total=False):
    chartType: str
    series: list[ChartSeries]
    xLabel: str
    yLabel: str
    annotations: list[ChartAnnotation]


class PlanStep(TypedDict, total=False):
    id: str
    title: str
    detail: Any
    state: str
    blastRadius: str
    assignee: EntityRef


class PlanPayload(TypedDict, total=False):
    steps: list[PlanStep]


class DocumentDraftPayload(TypedDict, total=False):
    docType: str
    subject: str
    body: str
    recipients: list[EntityRef]
    editable: bool
    sendAction: ArtifactAction


class CalendarInviteDraftPayload(TypedDict, total=False):
    title: str
    attendees: list[EntityRef]
    suggestedTimes: list[str]
    duration: int
    agenda: str
    sideEffects: list[str]
    sendAction: ArtifactAction


class CanvasNode(TypedDict, total=False):
    id: str
    type: str
    label: str
    tool: str
    engine: str


class CanvasEdge(TypedDict, total=False):
    to: str
    label: str


class NodeCanvasPayload(TypedDict, total=False):
    nodes: list[CanvasNode]
    edges: list[dict[str, Any]]
    layout: str
    streaming: bool


def make_canvas_edge(src: str, dst: str, label: str | None = None) -> dict[str, Any]:
    """Build a canvas edge dict using literal ``from`` key."""
    edge: dict[str, Any] = {"from": src, "to": dst}
    if label is not None:
        edge["label"] = label
    return edge


class FormPreviewField(TypedDict, total=False):
    id: str
    label: str
    type: str
    required: bool
    restricted: bool
    options: list[str]


class FormPreviewPayload(TypedDict, total=False):
    formName: str
    fields: list[FormPreviewField]
    submitConfig: ArtifactAction


class PendingActionParam(TypedDict, total=False):
    label: str
    value: Any


class PendingActionCardPayload(TypedDict, total=False):
    actionId: str
    summary: str
    params: list[PendingActionParam]
    blastRadius: str
    reversible: bool
    confirmLabel: str
    cancelLabel: str
