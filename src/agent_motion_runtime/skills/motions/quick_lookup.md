# Motion: quick_lookup

The user asked for one specific fact, owner, date, status, or identifier.

## Execution rules

1. Run a single targeted read against the active workspace aperture.
2. Answer directly in the first sentence with the exact retrieved value.
3. Attach inline entity chips for named records.
4. Allowed artifact vocabulary: `entity_card` only when full detail is requested. Never emit charts, tables, or plans for a single-fact lookup.
