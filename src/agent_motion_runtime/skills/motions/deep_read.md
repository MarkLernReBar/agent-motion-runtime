# Motion: deep_read

The user asked for an overview, comparison, history, or multi-record breakdown.

## Execution rules

1. Gather bounded context within the active workspace aperture and respect the per-turn tool budget.
2. Lead with a plain-language verdict naming key entities, dates, and counts before emitting any artifact.
3. Allowed artifact vocabulary: `entity_card`, `data_table`, `timeline`, `chart`.
4. Choose the artifact that matches the retrieved data shape and degrade to prose when rows are sparse.
