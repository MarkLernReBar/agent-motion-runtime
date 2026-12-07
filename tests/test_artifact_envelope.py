"""Contract tests for typed artifact envelopes, Pydantic boundary validation, and hybrid drafts."""

from __future__ import annotations

import unittest
from typing import Any

from pydantic import ValidationError

import agent_motion_runtime.artifacts.envelope as envelope
from agent_motion_runtime.artifacts import (
    ARTIFACT_EVENT_TYPES,
    ARTIFACT_STATUSES,
    ARTIFACT_TYPES,
    ArtifactUpsertEnvelope,
    configure_stream_writer,
    emit_artifact_delta,
    emit_artifact_open,
    emit_artifact_replace,
    emit_artifact_select,
    emit_artifact_status,
    emit_artifact_upsert,
    emit_component_artifact_event,
    is_reserved_event_type,
    is_valid_artifact_type,
    reset_stream_writer,
    resolve_component_artifact_type,
)


class _CapturingWriter:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def __call__(self, event: dict[str, Any]) -> None:
        self.events.append(event)


class EmitEnvelopeShapeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.writer = _CapturingWriter()
        configure_stream_writer(self.writer)

    def tearDown(self) -> None:
        reset_stream_writer()

    def test_upsert_exact_shape(self) -> None:
        ok = emit_artifact_upsert(
            artifact_id="deal_acme_card",
            artifact_type="entity_card",
            motion="deep_read",
            payload={"title": "Acme"},
            status="streaming",
        )
        self.assertTrue(ok)
        self.assertEqual(len(self.writer.events), 1)
        self.assertEqual(
            self.writer.events[0],
            {
                "type": "artifact_upsert",
                "artifact_id": "deal_acme_card",
                "artifact_type": "entity_card",
                "motion": "deep_read",
                "payload": {"title": "Acme"},
                "status": "streaming",
            },
        )

    def test_upsert_status_defaults_to_streaming(self) -> None:
        emit_artifact_upsert("a1", "data_table", "deep_read", {"rows": []})
        self.assertEqual(self.writer.events[0]["status"], "streaming")

    def test_upsert_open_drawer_emits_open_envelope(self) -> None:
        ok = emit_artifact_upsert(
            artifact_id="deals-table",
            artifact_type="data_table",
            motion="deep_read",
            payload={"columns": [], "rows": []},
            status="complete",
            open_drawer=True,
        )
        self.assertTrue(ok)
        self.assertEqual(len(self.writer.events), 2)
        self.assertTrue(self.writer.events[0]["open_drawer"])
        self.assertEqual(self.writer.events[1]["type"], "artifact_open")
        self.assertEqual(self.writer.events[1]["artifact_id"], "deals-table")

    def test_delta_exact_shape(self) -> None:
        ok = emit_artifact_delta("deal_acme_card", {"title": "Acme Corp"})
        self.assertTrue(ok)
        self.assertEqual(
            self.writer.events[0],
            {
                "type": "artifact_delta",
                "artifact_id": "deal_acme_card",
                "patch": {"title": "Acme Corp"},
            },
        )

    def test_status_exact_shape(self) -> None:
        ok = emit_artifact_status("deal_acme_card", "complete")
        self.assertTrue(ok)
        self.assertEqual(
            self.writer.events[0],
            {
                "type": "artifact_status",
                "artifact_id": "deal_acme_card",
                "status": "complete",
            },
        )

    def test_replace_exact_shape(self) -> None:
        ok = emit_artifact_replace(
            artifact_id="plan_1",
            artifact_type="plan",
            motion="multi_step_action",
            payload={"steps": []},
        )
        self.assertTrue(ok)
        self.assertEqual(
            self.writer.events[0],
            {
                "type": "artifact_replace",
                "artifact_id": "plan_1",
                "artifact_type": "plan",
                "motion": "multi_step_action",
                "payload": {"steps": []},
                "status": "complete",
            },
        )

    def test_open_and_select_shapes(self) -> None:
        emit_artifact_open("x")
        emit_artifact_select("y")
        self.assertEqual(
            self.writer.events,
            [
                {"type": "artifact_open", "artifact_id": "x"},
                {"type": "artifact_select", "artifact_id": "y"},
            ],
        )

    def test_emitted_types_are_all_reserved(self) -> None:
        emit_artifact_upsert("a", "chart", "deep_read", {})
        emit_artifact_delta("a", {})
        emit_artifact_status("a", "complete")
        emit_artifact_replace("a", "chart", "deep_read", {})
        emit_artifact_open("a")
        emit_artifact_select("a")
        for event in self.writer.events:
            self.assertIn(event["type"], ARTIFACT_EVENT_TYPES)
            self.assertTrue(is_reserved_event_type(event["type"]))


class EmitGuardrailTests(unittest.TestCase):
    def setUp(self) -> None:
        self.writer = _CapturingWriter()
        configure_stream_writer(self.writer)

    def tearDown(self) -> None:
        reset_stream_writer()

    def test_unknown_artifact_type_is_noop(self) -> None:
        ok = emit_artifact_upsert("a", "not_a_real_type", "deep_read", {})
        self.assertFalse(ok)
        self.assertEqual(self.writer.events, [])

    def test_unknown_status_on_upsert_is_noop(self) -> None:
        ok = emit_artifact_upsert("a", "entity_card", "deep_read", {}, status="weird")
        self.assertFalse(ok)
        self.assertEqual(self.writer.events, [])

    def test_unknown_status_on_status_event_is_noop(self) -> None:
        ok = emit_artifact_status("a", "weird")
        self.assertFalse(ok)
        self.assertEqual(self.writer.events, [])

    def test_pydantic_envelope_model_enforces_motion_allowlist(self) -> None:
        valid = ArtifactUpsertEnvelope(
            type="artifact_upsert",
            artifact_id="a1",
            artifact_type="entity_card",
            motion="quick_lookup",
            payload={"title": "Northstar"},
            status="complete",
        )
        self.assertEqual(valid.artifact_type, "entity_card")
        with self.assertRaises(ValidationError):
            ArtifactUpsertEnvelope(
                type="artifact_upsert",
                artifact_id="a2",
                artifact_type="chart",
                motion="quick_lookup",
                payload={},
            )


class NoWriterDegradesSilentlyTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_stream_writer()

    def test_all_emits_return_false_without_writer(self) -> None:
        self.assertFalse(emit_artifact_upsert("a", "entity_card", "deep_read", {}))
        self.assertFalse(emit_artifact_delta("a", {}))
        self.assertFalse(emit_artifact_status("a", "complete"))
        self.assertFalse(emit_artifact_replace("a", "plan", "multi_step_action", {}))
        self.assertFalse(emit_artifact_open("a"))
        self.assertFalse(emit_artifact_select("a"))


class WriterRaisesDegradesSilentlyTests(unittest.TestCase):
    def setUp(self) -> None:
        def _raising(_event: dict[str, Any]) -> None:
            raise RuntimeError("no active run")

        configure_stream_writer(_raising)

    def tearDown(self) -> None:
        reset_stream_writer()

    def test_upsert_swallows_writer_error(self) -> None:
        self.assertFalse(emit_artifact_upsert("a", "entity_card", "deep_read", {}))


class VocabularyTests(unittest.TestCase):
    def test_reserved_event_types_match_spec(self) -> None:
        self.assertEqual(
            set(ARTIFACT_EVENT_TYPES),
            {
                "artifact_upsert",
                "artifact_delta",
                "artifact_replace",
                "artifact_status",
                "artifact_open",
                "artifact_select",
                "pending_action_created",
                "canvas_update",
                "suggestion_chips",
            },
        )

    def test_artifact_type_vocabulary_matches_spec(self) -> None:
        self.assertEqual(
            set(ARTIFACT_TYPES),
            {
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
            },
        )

    def test_statuses_match_spec(self) -> None:
        self.assertEqual(set(ARTIFACT_STATUSES), {"streaming", "complete", "error"})

    def test_is_valid_artifact_type(self) -> None:
        self.assertTrue(is_valid_artifact_type("entity_card"))
        self.assertFalse(is_valid_artifact_type("kanban"))


def _typed_dict_keys(td: Any) -> set[str]:
    keys = set(getattr(td, "__annotations__", {}).keys())
    keys |= set(getattr(td, "__optional_keys__", frozenset()))
    keys |= set(getattr(td, "__required_keys__", frozenset()))
    return keys


class PayloadFieldCasingTests(unittest.TestCase):
    def test_entity_ref_fields(self) -> None:
        self.assertEqual(
            _typed_dict_keys(envelope.EntityRef),
            {"entityType", "entityId", "label", "engine"},
        )

    def test_artifact_action_fields(self) -> None:
        self.assertEqual(
            _typed_dict_keys(envelope.ArtifactAction),
            {"id", "label", "blastRadius", "reversible"},
        )

    def test_entity_card_payload_fields(self) -> None:
        self.assertEqual(
            _typed_dict_keys(envelope.EntityCardPayload),
            {"entityType", "entityId", "title", "subtitle", "fields", "chips", "health", "actions"},
        )
        self.assertEqual(
            _typed_dict_keys(envelope.EntityCardField),
            {"label", "value", "emphasis"},
        )

    def test_data_table_payload_fields(self) -> None:
        self.assertEqual(
            _typed_dict_keys(envelope.DataTablePayload),
            {"columns", "rows", "defaultSort", "footerSummary", "caption"},
        )
        self.assertEqual(
            _typed_dict_keys(envelope.DataTableColumn),
            {"key", "label", "sortable", "type", "align"},
        )
        self.assertEqual(
            _typed_dict_keys(envelope.DataTableCell),
            {"value", "entityRef", "tone"},
        )
        self.assertEqual(
            _typed_dict_keys(envelope.DataTableDefaultSort),
            {"key", "direction"},
        )

    def test_timeline_payload_fields(self) -> None:
        self.assertEqual(_typed_dict_keys(envelope.TimelinePayload), {"events", "range"})
        self.assertEqual(
            _typed_dict_keys(envelope.TimelineEvent),
            {"ts", "title", "body", "type", "entityRef", "flag"},
        )
        self.assertEqual(_typed_dict_keys(envelope.TimelineRange), {"start", "end"})

    def test_chart_payload_fields(self) -> None:
        self.assertEqual(
            _typed_dict_keys(envelope.ChartPayload),
            {"chartType", "series", "xLabel", "yLabel", "annotations"},
        )
        self.assertEqual(
            _typed_dict_keys(envelope.ChartSeries),
            {"name", "points", "accentToken"},
        )
        self.assertEqual(_typed_dict_keys(envelope.ChartPoint), {"x", "y"})
        self.assertEqual(
            _typed_dict_keys(envelope.ChartAnnotation),
            {"x", "y", "label", "tone"},
        )

    def test_plan_payload_fields(self) -> None:
        self.assertEqual(_typed_dict_keys(envelope.PlanPayload), {"steps"})
        self.assertEqual(
            _typed_dict_keys(envelope.PlanStep),
            {"id", "title", "detail", "state", "blastRadius", "assignee"},
        )

    def test_document_draft_payload_fields(self) -> None:
        self.assertEqual(
            _typed_dict_keys(envelope.DocumentDraftPayload),
            {"docType", "subject", "body", "recipients", "editable", "sendAction"},
        )

    def test_calendar_invite_draft_payload_fields(self) -> None:
        self.assertEqual(
            _typed_dict_keys(envelope.CalendarInviteDraftPayload),
            {"title", "attendees", "suggestedTimes", "duration", "agenda", "sideEffects", "sendAction"},
        )

    def test_node_canvas_payload_fields(self) -> None:
        self.assertEqual(
            _typed_dict_keys(envelope.NodeCanvasPayload),
            {"nodes", "edges", "layout", "streaming"},
        )
        self.assertEqual(
            _typed_dict_keys(envelope.CanvasNode),
            {"id", "type", "label", "tool", "engine"},
        )

    def test_node_canvas_edge_uses_from_keyword(self) -> None:
        edge = envelope.make_canvas_edge("n1", "n2", "calls")
        self.assertEqual(edge, {"from": "n1", "to": "n2", "label": "calls"})
        self.assertEqual(envelope.make_canvas_edge("a", "b"), {"from": "a", "to": "b"})

    def test_form_preview_payload_fields(self) -> None:
        self.assertEqual(
            _typed_dict_keys(envelope.FormPreviewPayload),
            {"formName", "fields", "submitConfig"},
        )
        self.assertEqual(
            _typed_dict_keys(envelope.FormPreviewField),
            {"id", "label", "type", "required", "restricted", "options"},
        )

    def test_pending_action_card_payload_fields(self) -> None:
        self.assertEqual(
            _typed_dict_keys(envelope.PendingActionCardPayload),
            {"actionId", "summary", "params", "blastRadius", "reversible", "confirmLabel", "cancelLabel"},
        )
        self.assertEqual(_typed_dict_keys(envelope.PendingActionParam), {"label", "value"})

    def test_no_snake_case_leaks_in_artifact_payloads(self) -> None:
        artifact_payloads = [
            envelope.EntityRef,
            envelope.ArtifactAction,
            envelope.EntityCardPayload,
            envelope.EntityCardField,
            envelope.DataTablePayload,
            envelope.DataTableColumn,
            envelope.DataTableCell,
            envelope.DataTableDefaultSort,
            envelope.TimelinePayload,
            envelope.TimelineEvent,
            envelope.TimelineRange,
            envelope.ChartPayload,
            envelope.ChartSeries,
            envelope.ChartPoint,
            envelope.ChartAnnotation,
            envelope.PlanPayload,
            envelope.PlanStep,
            envelope.DocumentDraftPayload,
            envelope.CalendarInviteDraftPayload,
            envelope.NodeCanvasPayload,
            envelope.CanvasNode,
            envelope.FormPreviewPayload,
            envelope.FormPreviewField,
            envelope.PendingActionCardPayload,
            envelope.PendingActionParam,
        ]
        for td in artifact_payloads:
            for key in _typed_dict_keys(td):
                self.assertNotIn("_", key, f"{td.__name__}.{key} must be camelCase")


class CamelCasePayloadWireShapeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.writer = _CapturingWriter()
        configure_stream_writer(self.writer)

    def tearDown(self) -> None:
        reset_stream_writer()

    def test_entity_card_upsert_matches_wire_shape(self) -> None:
        payload: envelope.EntityCardPayload = {
            "entityType": "deal",
            "entityId": "deal_acme",
            "title": "Acme Corp",
            "subtitle": "Enterprise",
            "fields": [{"label": "ARR", "value": "$1.2M", "emphasis": "strong"}],
            "chips": [{"entityType": "contact", "entityId": "c1", "label": "Claire"}],
            "health": "green",
            "actions": [{"id": "open", "label": "Open", "blastRadius": "Low", "reversible": True}],
        }
        ok = emit_artifact_upsert(
            artifact_id="deal_acme_card",
            artifact_type="entity_card",
            motion="deep_read",
            payload=payload,  # type: ignore[arg-type]
            status="complete",
        )
        self.assertTrue(ok)
        event = self.writer.events[0]
        self.assertEqual(
            set(event.keys()),
            {"type", "artifact_id", "artifact_type", "motion", "payload", "status"},
        )
        self.assertEqual(event["payload"], payload)

    def test_pending_action_card_uses_camel_blast_radius(self) -> None:
        payload: envelope.PendingActionCardPayload = {
            "actionId": "send_email_42",
            "summary": "Send follow-up email to Acme",
            "params": [{"label": "To", "value": "claire@acme.example"}],
            "blastRadius": "High",
            "reversible": False,
            "confirmLabel": "Send",
            "cancelLabel": "Cancel",
        }
        emit_artifact_upsert(
            "pac_42", "pending_action_card", "single_write", payload, "complete"  # type: ignore[arg-type]
        )
        wire = self.writer.events[0]["payload"]
        self.assertEqual(wire["blastRadius"], "High")
        self.assertNotIn("blast_radius", wire)

    def test_node_canvas_edge_from_key_survives_on_wire(self) -> None:
        payload = {
            "nodes": [{"id": "n1", "type": "facilitator", "label": "Plan"}],
            "edges": [envelope.make_canvas_edge("n1", "n2", "delegates")],
            "layout": "auto",
            "streaming": True,
        }
        emit_artifact_upsert("canvas_1", "node_canvas", "builder_handoff", payload)
        wire = self.writer.events[0]["payload"]
        self.assertEqual(wire["edges"][0], {"from": "n1", "to": "n2", "label": "delegates"})


class ComponentArtifactEventTests(unittest.TestCase):
    def setUp(self) -> None:
        self.writer = _CapturingWriter()
        configure_stream_writer(self.writer)

    def tearDown(self) -> None:
        reset_stream_writer()

    def test_known_component_maps_to_reserved_type(self) -> None:
        self.assertEqual(resolve_component_artifact_type("daily_brief"), "document_draft")
        self.assertEqual(resolve_component_artifact_type("data_table"), "data_table")
        self.assertEqual(resolve_component_artifact_type("relationship_map"), "node_canvas")

    def test_unknown_component_degrades_to_valid_type(self) -> None:
        resolved = resolve_component_artifact_type("totally_made_up_kind")
        self.assertIn(resolved, ARTIFACT_TYPES)

    def test_emits_hybrid_document_draft_artifact_upsert_envelope(self) -> None:
        ok = emit_component_artifact_event(
            component_name="daily_brief",
            artifact_id="db-1",
            payload={"body": "Executive summary for Northstar Logistics."},
            motion="single_write",
        )
        self.assertTrue(ok)
        self.assertEqual(len(self.writer.events), 3)
        self.assertEqual(self.writer.events[0]["type"], "ui")
        self.assertEqual(self.writer.events[1]["type"], "artifact_upsert")
        self.assertEqual(self.writer.events[1]["artifact_type"], "document_draft")
        self.assertEqual(self.writer.events[2]["type"], "remove-ui")

    def test_actions_ride_in_payload(self) -> None:
        emit_component_artifact_event(
            component_name="account_360",
            artifact_id="a360",
            payload={"title": "Acme"},
            actions=[{"id": "open", "label": "Open"}],
            motion="deep_read",
        )
        self.assertEqual(
            self.writer.events[0]["payload"]["actions"],
            [{"id": "open", "label": "Open"}],
        )

    def test_no_writer_degrades_silently(self) -> None:
        reset_stream_writer()
        self.assertFalse(
            emit_component_artifact_event(
                component_name="daily_brief", artifact_id="db-1", payload={}
            )
        )
