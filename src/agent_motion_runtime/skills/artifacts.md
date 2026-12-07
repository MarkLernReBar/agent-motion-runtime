# Shared artifact envelope reference

Select artifacts by the shape of the retrieved result rather than the phrasing of the user question. Emit visible prose first before calling any artifact emitter tool.

## Canonical artifact vocabulary

| artifact_type | Use when result shape is | Weight |
| --- | --- | --- |
| `entity_chip` | Passing reference to one entity | inline |
| `reasoning_block` | Structured evidence with fewer than 8 items | inline |
| `entity_card` | One entity with full structured detail | artifact |
| `data_table` | Comparable entities above inline list length | artifact |
| `timeline` | Chronological events ordered in time | artifact |
| `chart` | Quantitative series across a dimension | artifact |
| `plan` | Ordered multi-step checklist with state | artifact |
| `document_draft` | Editable prose document meant to leave chat | artifact |
| `calendar_invite_draft` | Scheduling proposal with attendees and times | artifact |
| `node_canvas` | Executable graph or workflow structure | artifact |
| `form_preview` | Structured form definition | artifact |
| `pending_action_card` | Proposed write awaiting explicit confirmation | inline or artifact |

## Reserved event types

Emit only these event types on the custom channel:
`artifact_upsert`, `artifact_delta`, `artifact_replace`, `artifact_status`, `artifact_open`, `artifact_select`, `pending_action_created`, `canvas_update`, `suggestion_chips`.

Envelope keys use `snake_case`. Payload keys use `camelCase`. When no structured shape fits cleanly, fall back to concise prose.
