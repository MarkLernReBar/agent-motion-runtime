# agent-motion-runtime

**Stop static prompt bloat, silent artifact dumps, runaway tool loops, and subagent privilege escalation inside live agent turns.**

`agent-motion-runtime` enforces deterministic motion-scoped skill injection, prose-before-artifact tool gating, hard per-turn tool budgets, motion-allowlisted typed artifact envelopes, and max-composed three-bit capability gates on Python 3.11+ with only `pydantic` required at runtime.

[![CI](https://github.com/MarkLernReBar/agent-motion-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/MarkLernReBar/agent-motion-runtime/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests: 149 passed](https://img.shields.io/badge/tests-149%20passed-brightgreen)
![Dependencies: pydantic](https://img.shields.io/badge/deps-pydantic-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

## Why standard approaches break

Packing every behavioral rule into a static system prompt and running an unguarded tool loop lets models burn context tokens, dump empty UI cards without explanation, loop until recursion crash, and escalate privileges across subagent hops.

| Failure mode | What naive setups do | What agent-motion-runtime guarantees mechanically |
| --- | --- | --- |
| Bloated static system prompts | Inject every workflow instruction and artifact schema on every turn, confusing tool choice and inflating prompt tokens. | `classify_motions` maps each turn into 9 deterministic interaction motions (`quick_lookup`, `deep_read`, `single_write`, `multi_step_action`, `strategic_reasoning`, `clarification`, `builder_handoff`, `recovery`, `meta_brief`) and `MotionRoutingMiddleware` prepends only the matched skill for that turn. |
| Silent card dumps before visible answers | Allow the model to emit UI cards or tables before streaming any explanation, leaving users staring at silent spinner states or unexplained panels. | `ProseFirstMiddleware` counts visible assistant characters in the current turn across both message state and live wire deltas (`record_coordinator_prose_delta`), returning an error `ToolResultMessage` whenever a gated emitter runs before `DEFAULT_MIN_PROSE_CHARS` (12 chars) of prose. |
| Runaway tool loops and recursion crashes | Let models invoke tools until LangGraph throws `GraphRecursionError`, returning nothing to the user. | `TurnExecutionBudgetMiddleware` caps tool attempts per turn (0 on `ping` turns, configurable cap up to 80) and strips `tools=[]` with `tool_choice=None` on the finalize model pass to force a prose synthesis. |
| Mis-typed or unallowlisted UI artifacts | Let frontends infer UI types from prose or emit arbitrary event names and snake_case props that break component bindings. | `ArtifactUpsertEnvelope` and `emit_artifact_upsert` validate against 9 reserved event types, 12 canonical artifact types, camelCase payload TypedDicts, and `MOTION_ARTIFACT_ALLOWLIST` (for example rejecting `chart` during `quick_lookup`). |
| Subagent privilege escalation and cross-tenant widening | Rely on module globals for tenant scope and let delegated subagents claim broader write permissions than their parent run. | `WorkspaceContext` isolates apertures per invocation across concurrent threads, `spawn_subagent` rejects widening with `ScopeEscalationError`, and `evaluate_delegated` composes parent and child three-bit gates by `max` on tier and enforcement (`none < log < confirm < hitl < reject`). |

## Verify in 30 seconds

Run the full 149-test suite, linter, type checker, and offline proof with zero API keys and no LangGraph server:

```bash
git clone https://github.com/MarkLernReBar/agent-motion-runtime.git
cd agent-motion-runtime
python3 -m pip install -e ".[dev]"

PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 examples/demo.py
ruff check src tests examples
mypy src --ignore-missing-imports
```

Captured output from `PYTHONPATH=src python3 examples/demo.py`:

```text
--- 1. Motion classification injecting only the active motion skill ---
routed motions=['quick_lookup'] prompt_chars=2871 active_skill_injected=True unrelated_skills_excluded=True

--- 2. Prose-before-artifact gate blocking silent card dumps ---
silent emit_artifact blocked: status=error tool_executed=0
post-prose emit_artifact allowed: status=ok tool_executed=1

--- 3. Turn-budget cap forcing synthesis before recursion blowup ---
tool call #1: status=ok
tool call #2: status=ok
tool call #3: status=error
finalize model pass forced: tools=[] executed_tools=2

--- 4. Typed artifact envelope validation and motion allow-list ---
artifact_upsert: motion 'quick_lookup' cannot emit artifact_type 'chart'; skipping
disallowed chart under quick_lookup rejected by envelope validator + wire emitter
allowed entity_card emitted: type=artifact_upsert artifact_type=entity_card status=complete

--- 5. Algebraic three-bit gate (gate composes by max) and aperture narrowing ---
subagent cross-account widening blocked: ScopeEscalationError
subagent external_send escalation rejected by max gate: allow=False tier=3 enforcement=reject

DEMO OK
```

## Architecture

Each incoming turn passes through deterministic routing, budget enforcement, prose-first gating, typed artifact emission, and algebraic capability composition without coupling to any single model provider.

```mermaid
flowchart LR
    U["User Turn + TurnContext"] --> MR["MotionRoutingMiddleware<br/>classify_motions -> prepend active skill"]
    MR --> TB["TurnExecutionBudgetMiddleware<br/>cap calls; strip tools=[] on finalize"]
    TB --> PG["ProseFirstMiddleware<br/>state + wire prose >= 12 chars"]
    PG -->|"prose absent"| REJ["Error ToolResultMessage<br/>emit prose verdict first"]
    PG -->|"prose streamed"| ART["Artifact Envelope + Allowlist<br/>9 reserved events, 12 types"]
    TB --> GATE{"Three-Bit Capability Gate<br/>durable | unattended | high_blast"}
    GATE -->|"delegated subagent"| MAX["evaluate_delegated<br/>aperture narrowing + max(parent, child)"]
    MAX -->|"escalation or widening"| DENY["Reject / ScopeEscalationError"]
```

### 1. Motion-scoped skill routing

`MotionRoutingMiddleware` classifies the latest user message and turn state (`ActionState.DRAFT_PENDING`, `focal_entities`) via `classify_motions`, loads the matched markdown skill from `MotionSkillRegistry`, and prepends it to the turn's system message via `request.override(...)`. Missing skill files degrade cleanly to the base system prompt.

```python
from agent_motion_runtime import (
    ModelCallRequest,
    MotionRoutingMiddleware,
    SystemPromptMessage,
    TextMessage,
)

middleware = MotionRoutingMiddleware()
request = ModelCallRequest(
    messages=[TextMessage(role="human", content="who owns the Northstar account?")],
    system_message=SystemPromptMessage(content="You are an operational assistant."),
)
routed = middleware.wrap_model_call(request, lambda req: req)
```

### 2. Prose-before-artifact gating and per-turn tool budgets

`ProseFirstMiddleware` inspects assistant text since the latest user message plus wire-streamed deltas recorded via `record_coordinator_prose_delta`. Gated artifact tools (`emit_artifact`, `emit_entity_card`, and sibling card emitters) fail closed until at least 12 characters of visible prose exist, while control tools (`ask`, `propose_action`, `write_todos`, `chip_entity`) pass immediately.

`TurnExecutionBudgetMiddleware` counts tool attempts per turn in the context hint map. Once attempts reach the configured limit (or 0 on `ping` turns), the middleware rejects extra tool calls and overrides the next model call with `tools=[]` and `tool_choice=None`.

### 3. Typed artifact envelopes and hybrid draft promotion

`ArtifactUpsertEnvelope` validates `artifact_type`, `motion`, `status`, and `MOTION_ARTIFACT_ALLOWLIST` with Pydantic. `emit_artifact_upsert` and `emit_component_artifact_event` emit `snake_case` envelopes carrying `camelCase` payload fields over an injectable stream writer (or LangGraph `get_stream_writer()` when installed). `emit_document_draft_hybrid_from_component` streams an inline draft preview, promotes it to a full `document_draft` artifact once ready, and removes the temporary inline entry.

### 4. Algebraic three-bit capability gate and workspace aperture

`three_bits` computes `durable`, `unattended`, and `write_blast_radius` into a 5-level tier lattice (`0` to `4`). `compose_decisions` forms a join-semilattice under `max` for tier, risk bits, and enforcement rank (`none < log < confirm < hitl < reject`). `evaluate_delegated` checks account aperture equality and composes parent and child decisions by `max`, so a subagent claiming pre-authorized writes cannot bypass a read-only parent scope.

## Install and optional adapters

Core runtime modules require only Python 3.11+ and `pydantic>=2.0`. Install the optional `[langgraph]` extra when wiring directly into LangGraph agents:

```bash
pip install "git+https://github.com/MarkLernReBar/agent-motion-runtime.git"
pip install "agent-motion-runtime[langgraph] @ git+https://github.com/MarkLernReBar/agent-motion-runtime.git"
```

## Project layout

```text
src/agent_motion_runtime/
  context.py                    TurnContext protocol, RuntimeContext, message and request models
  motions.py                    9-motion deterministic classifier, MotionSkillRegistry, MotionRoutingMiddleware
  prose_gate.py                 prose-before-artifact gate, wire prose counter, ProseFirstMiddleware
  turn_budget.py                per-turn tool cap and forced-synthesis TurnExecutionBudgetMiddleware
  narration.py                  declarative NarrationRegistry and boot-time tool narration validator
  scope.py                      concurrency-safe WorkspaceContext and narrowing-only spawn_subagent
  gate.py                       three-bit capability gate, compose_decisions (max), writeback filter
  artifacts/
    motion_canon.py             MOTION_ARTIFACT_ALLOWLIST enforcing allowed artifact types per motion
    envelope.py                 Pydantic ArtifactUpsertEnvelope, camelCase payload TypedDicts, emitters
    document_draft_hybrid.py    inline draft streaming and promotion to document_draft artifacts
  skills/
    artifacts.md                shared domain-neutral artifact reference skill
    motions/*.md                9 bundled domain-neutral motion skill specifications
examples/demo.py                offline proof of all five runtime guarantees
tests/                          149 unit tests across routing, gates, budgets, envelopes, and concurrency
```

<!-- PORTFOLIO_STACK_START -->
## Part of the Proof-Carrying Agents stack

Every repository under [`MarkLernReBar`](https://github.com/MarkLernReBar) replaces an agent guess with a mechanical proof.

| Layer | Repository | Mechanical guarantee |
| --- | --- | --- |
| Perception and decisions | [`decision-spec`](https://github.com/MarkLernReBar/decision-spec) | Selection over generation makes hallucinated citations unrepresentable |
| Perception and decisions | [`evidence-web`](https://github.com/MarkLernReBar/evidence-web) | Per-hop DNS pinning and structural CAPTCHA guards block SSRF and fake empty results |
| Perception and decisions | [`mail-oracle`](https://github.com/MarkLernReBar/mail-oracle) | RFC 1035 DNS topology and a 4-tier colleague lattice replace blind email guessing |
| Memory and knowledge | [`scoped-agent-kg`](https://github.com/MarkLernReBar/scoped-agent-kg) | Partition-pinned Cypher, single-tx outbox commits, NodeIndexSeek lenses, and natural-key edge deduplication prevent tenant leaks and edge bloat |
| Agent runtime and control | [`agent-motion-runtime`](https://github.com/MarkLernReBar/agent-motion-runtime) (this repo) | Motion-scoped skill routing, prose-before-artifact gates, turn budgets, and max-composed capability gates bound live turns |
| Tools, streams, and effects | [`mcp-grant-proxy`](https://github.com/MarkLernReBar/mcp-grant-proxy) | Zero raw API keys inside the agent process via single-use HMAC-SHA256 grants |
| Tools, streams, and effects | [`agui-replay-ledger`](https://github.com/MarkLernReBar/agui-replay-ledger) | Crash-safe, tenant-isolated, hash-chained AG-UI stream replay in one SQLite file |
| Tools, streams, and effects | [`django-tenant-outbox`](https://github.com/MarkLernReBar/django-tenant-outbox) | Pre-effect authority checks and two-phase effect-once idempotency prevent double-charges |
| Evals and governance | [`agent-behavior-eval`](https://github.com/MarkLernReBar/agent-behavior-eval) | Paired A/B workspaces, negative controls, and null-replay calibration expose fake eval wins |
| Evals and governance | [`arch-check`](https://github.com/MarkLernReBar/arch-check) | AST import boundaries and repo-verified YAML claims block architecture drift in CI |
| Fleet operations | [`survive-cap`](https://github.com/MarkLernReBar/survive-cap) | Kaplan-Meier survival curves and SHA-256 snapshot seals stop 2.4x queue overbooking |
| Fleet operations | [`bb-change-gate`](https://github.com/MarkLernReBar/bb-change-gate) | Zero-LLM `flock` SHA-256 gate skips unchanged cron ticks at $0 |
<!-- PORTFOLIO_STACK_END -->

## License

MIT. See [LICENSE](LICENSE).
