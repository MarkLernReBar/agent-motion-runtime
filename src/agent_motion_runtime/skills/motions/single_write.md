# Motion: single_write

The user requested one bounded record update, draft, or scheduling action.

## Execution rules

1. Inspect the target entity first to confirm exact field names and current values.
2. Stage the change and show blast radius and reversibility before any durable write executes.
3. Allowed artifact vocabulary: `pending_action_card`, `document_draft`, `calendar_invite_draft`.
4. Never persist a high-blast or external write without explicit confirmation from the capability gate.
