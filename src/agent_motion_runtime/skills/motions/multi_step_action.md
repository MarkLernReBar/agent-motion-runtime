# Motion: multi_step_action

The user requested an ordered multi-step workflow combining two or more actions.

## Execution rules

1. Decompose the request into explicit ordered steps with per-step inputs, outputs, and blast radius.
2. Emit a prose summary first, then track progress in a `plan` artifact and gate durable writes with `pending_action_card`.
3. Allowed artifact vocabulary: `plan`, `pending_action_card`.
4. Stop and request confirmation before crossing any high-blast or irreversible step.
