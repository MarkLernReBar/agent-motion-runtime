"""Algebraic three-bit capability gate where composed gates always take max strictness.

Risk is determined by three orthogonal bits:
  - ``durable``: persists beyond the current turn.
  - ``unattended``: executes without a human attached to the live stream.
  - ``write_blast_radius``: mutates shared state or triggers external side effects.

Composed parent/child or layered policy gates combine by ``max`` on tier, bitwise
OR on risk bits, and ``max`` on enforcement strictness
(``none < log < confirm < hitl < reject``), making privilege escalation by a
delegated subagent algebraically impossible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

from .scope import ScopeEscalationError

__all__ = [
    "OpKind",
    "Enforcement",
    "ENFORCEMENT_RANK",
    "DURABLE_KINDS",
    "HIGH_BLAST_KINDS",
    "Trigger",
    "GateSettings",
    "CapabilityScope",
    "AllowlistCapabilityScope",
    "Operation",
    "RunContext",
    "GateDecision",
    "three_bits",
    "tier",
    "compose_decisions",
    "evaluate",
    "evaluate_delegated",
    "EpisodeCandidate",
    "WritebackDecision",
    "build_candidate",
    "should_persist",
]

OpKind = Literal[
    "kg_write",
    "kg_read",
    "artifact_create",
    "artifact_update",
    "schema_extension",
    "record_write",
    "external_send",
    "sandbox_run",
    "workflow_step",
]

Enforcement = Literal["none", "log", "confirm", "hitl", "reject"]

ENFORCEMENT_RANK: dict[Enforcement, int] = {
    "none": 0,
    "log": 1,
    "confirm": 2,
    "hitl": 3,
    "reject": 4,
}

_RANK_TO_ENFORCEMENT: dict[int, Enforcement] = {v: k for k, v in ENFORCEMENT_RANK.items()}

DURABLE_KINDS: frozenset[str] = frozenset(
    {
        "kg_write",
        "artifact_create",
        "artifact_update",
        "schema_extension",
        "record_write",
    }
)

HIGH_BLAST_KINDS: frozenset[str] = frozenset(
    {
        "kg_write",
        "schema_extension",
        "record_write",
        "external_send",
    }
)


class Trigger(StrEnum):
    MANUAL_INTERACTIVE = "manual_interactive"
    SCHEDULED = "scheduled"
    SIGNAL = "signal"
    SUBAGENT = "subagent"


@dataclass(frozen=True)
class GateSettings:
    writeback_mode: Literal["off", "dry_run", "gated_live"] = "dry_run"


@runtime_checkable
class CapabilityScope(Protocol):
    def permits(self, op: Operation) -> bool: ...

    def preauthorized(self, op: Operation) -> bool: ...


@dataclass(frozen=True)
class AllowlistCapabilityScope:
    """Concrete capability scope supporting narrowing-only delegation."""

    allowed_kinds: frozenset[str]
    preauthorized_kinds: frozenset[str] = field(default_factory=frozenset)

    def permits(self, op: Operation) -> bool:
        return op.kind in self.allowed_kinds

    def preauthorized(self, op: Operation) -> bool:
        return op.kind in self.preauthorized_kinds and op.kind in self.allowed_kinds

    def narrow(
        self,
        *,
        allowed_kinds: frozenset[str] | set[str] | tuple[str, ...],
        preauthorized_kinds: frozenset[str] | set[str] | tuple[str, ...] = (),
    ) -> AllowlistCapabilityScope:
        req_allowed = frozenset(allowed_kinds)
        req_preauth = frozenset(preauthorized_kinds)
        if not req_allowed.issubset(self.allowed_kinds):
            extra = sorted(req_allowed - self.allowed_kinds)
            raise ScopeEscalationError(
                f"Cannot widen capability scope with ungranted operations: {extra}"
            )
        if not req_preauth.issubset(self.preauthorized_kinds):
            extra = sorted(req_preauth - self.preauthorized_kinds)
            raise ScopeEscalationError(
                f"Cannot widen preauthorized operations beyond parent scope: {extra}"
            )
        return AllowlistCapabilityScope(
            allowed_kinds=req_allowed,
            preauthorized_kinds=req_preauth,
        )


@dataclass(frozen=True)
class Operation:
    kind: OpKind
    target_types: tuple[str, ...] = ()
    sandbox_local: bool = False
    explicit_save: bool = False
    payload_summary: str = ""


@dataclass(frozen=True)
class RunContext:
    workspace_id: str = ""
    account_id: str | None = None
    user_id: str | None = None
    trigger: Trigger = Trigger.MANUAL_INTERACTIVE
    stream_attached: bool = True
    capability_scope: Any = None


@dataclass
class GateDecision:
    allow: bool
    tier: int
    bits: dict[str, bool] = field(default_factory=dict)
    enforcement: Enforcement = "none"
    reason: str = ""
    audit: dict[str, Any] = field(default_factory=dict)


def three_bits(op: Operation, ctx: RunContext) -> dict[str, bool]:
    durable = (op.kind in DURABLE_KINDS) and not op.sandbox_local
    unattended = not (ctx.trigger is Trigger.MANUAL_INTERACTIVE and ctx.stream_attached)
    high_blast = (op.kind in HIGH_BLAST_KINDS) and not op.sandbox_local
    return {
        "durable": durable,
        "unattended": unattended,
        "write_blast_radius": high_blast,
    }


def tier(bits: dict[str, bool]) -> int:
    d, u, w = bits["durable"], bits["unattended"], bits["write_blast_radius"]
    n = sum((d, u, w))
    if n == 0:
        return 0
    if n == 1:
        return 1 if not d else 2
    if n == 2:
        return 3
    return 4


def compose_decisions(*decisions: GateDecision) -> GateDecision:
    """Algebraically compose gate decisions by taking ``max`` on risk and strictness.

    Properties:
      - Associative, commutative, and idempotent join-semilattice over
        ``(tier, bits, enforcement)``.
      - ``allow`` is True only when every composed decision allows the operation.
      - Strictest enforcement wins under ``none < log < confirm < hitl < reject``.
    """
    if not decisions:
        raise ValueError("compose_decisions requires at least one GateDecision")
    if len(decisions) == 1:
        return decisions[0]

    composed_bits = {
        "durable": any(d.bits.get("durable", False) for d in decisions),
        "unattended": any(d.bits.get("unattended", False) for d in decisions),
        "write_blast_radius": any(d.bits.get("write_blast_radius", False) for d in decisions),
    }
    max_tier = max(max(d.tier for d in decisions), tier(composed_bits))
    max_rank = max(ENFORCEMENT_RANK[d.enforcement] for d in decisions)
    strictest_enforcement = _RANK_TO_ENFORCEMENT[max_rank]
    allow = all(d.allow for d in decisions) and strictest_enforcement not in ("hitl", "reject")

    strictest = max(decisions, key=lambda d: (ENFORCEMENT_RANK[d.enforcement], d.tier, not d.allow))
    return GateDecision(
        allow=allow,
        tier=max_tier,
        bits=composed_bits,
        enforcement=strictest_enforcement,
        reason=strictest.reason,
        audit={"composed_tiers": [d.tier for d in decisions]},
    )


def evaluate(
    op: Operation,
    ctx: RunContext,
    settings: Any = None,
) -> GateDecision:
    """Evaluate one operation against the three-bit gate policy."""
    cfg = settings if settings is not None else GateSettings()
    bits = three_bits(op, ctx)
    t = tier(bits)

    if op.kind in DURABLE_KINDS | {"external_send"} and ctx.capability_scope is not None:
        permits = getattr(ctx.capability_scope, "permits", lambda _: True)
        if not permits(op):
            return GateDecision(
                allow=False,
                tier=t,
                bits=bits,
                enforcement="reject",
                reason="operation outside granted capability scope",
            )

    if t == 0:
        return GateDecision(True, t, bits, "none", "ephemeral in-loop sandboxed")
    if t == 1:
        return GateDecision(True, t, bits, "log", "low-blast; audited only")

    if op.kind == "kg_write" and not op.explicit_save:
        return GateDecision(
            False,
            t,
            bits,
            "reject",
            "routine turn skipped to prevent unbounded graph bloat",
        )

    writeback_mode = getattr(cfg, "writeback_mode", "dry_run")
    if writeback_mode == "off" and op.kind in DURABLE_KINDS:
        return GateDecision(False, t, bits, "reject", "writeback_mode=off")
    if writeback_mode == "dry_run" and op.kind in DURABLE_KINDS:
        return GateDecision(
            False,
            t,
            bits,
            "log",
            "dry_run: logged intended write, persisted nothing",
        )

    if t == 2:
        return GateDecision(True, t, bits, "confirm", "durable, low-blast, in-loop")

    if ctx.capability_scope is not None:
        preauth = getattr(ctx.capability_scope, "preauthorized", lambda _: False)
        if preauth(op):
            return GateDecision(True, t, bits, "log", "pre-authorized scope; audited")

    return GateDecision(False, t, bits, "hitl", "max gate: requires human approval")


def evaluate_delegated(
    op: Operation,
    parent_ctx: RunContext,
    child_ctx: RunContext,
    settings: Any = None,
) -> GateDecision:
    """Evaluate a subagent operation under parent+child max composition.

    Rejects immediately if ``child_ctx`` targets a different ``account_id`` than
    ``parent_ctx`` or claims permissions that ``parent_ctx`` lacks. Otherwise
    composes ``evaluate(op, parent_ctx)`` and ``evaluate(op, child_ctx)`` by max.
    """
    if parent_ctx.account_id and child_ctx.account_id != parent_ctx.account_id:
        bits = three_bits(op, child_ctx)
        return GateDecision(
            allow=False,
            tier=max(tier(bits), 4),
            bits=bits,
            enforcement="reject",
            reason=(
                f"subagent aperture widening rejected: child={child_ctx.account_id!r} "
                f"!= parent={parent_ctx.account_id!r}"
            ),
        )

    parent_decision = evaluate(op, parent_ctx, settings)
    child_decision = evaluate(op, child_ctx, settings)
    return compose_decisions(parent_decision, child_decision)


# --------------------------------------------------------------------------- #
# Turn writeback filter (anti-bloat guard for routine chat turns)
# --------------------------------------------------------------------------- #

_EXPLICIT_SAVE = re.compile(
    r"\b(remember|save this|note that|keep this|don'?t forget|log that|make a note)\b",
    re.IGNORECASE,
)


@dataclass
class EpisodeCandidate:
    account_id: str
    user_text: str
    assistant_text: str
    explicit_save: bool

    def to_episode(self) -> dict[str, Any]:
        return {
            "account_id": self.account_id,
            "name": "Agent conversation turn",
            "content": f"User: {self.user_text}\nAssistant: {self.assistant_text}",
            "source": "agent:writeback",
        }


@dataclass
class WritebackDecision:
    persist: bool
    reason: str
    bits: dict[str, bool] = field(default_factory=dict)


def _role_of(msg: Any) -> str:
    cls = type(msg).__name__.lower()
    if "human" in cls:
        return "human"
    if "ai" in cls:
        return "ai"
    if isinstance(msg, dict):
        return str(msg.get("role", "")).lower()
    return str(getattr(msg, "type", "") or getattr(msg, "role", "") or "").lower()


def _last_text(messages: list[Any], *, want_human: bool) -> str | None:
    for msg in reversed(messages):
        role = _role_of(msg)
        is_human = role in ("human", "user")
        if is_human == want_human:
            content = getattr(msg, "content", None)
            if content is None and isinstance(msg, dict):
                content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return None


def build_candidate(messages: list[Any], account_id: str | None) -> EpisodeCandidate | None:
    """Extract the latest ``(user, assistant)`` exchange as a writeback candidate."""
    if not account_id or not messages:
        return None
    user_text = _last_text(messages, want_human=True)
    assistant_text = _last_text(messages, want_human=False)
    if not user_text or not assistant_text:
        return None
    return EpisodeCandidate(
        account_id=account_id,
        user_text=user_text,
        assistant_text=assistant_text,
        explicit_save=bool(_EXPLICIT_SAVE.search(user_text)),
    )


def should_persist(candidate: EpisodeCandidate, settings: Any = None) -> WritebackDecision:
    bits = {"durable": True, "unattended": True, "write_blast_radius": True}
    if candidate.explicit_save:
        return WritebackDecision(True, "explicit user save-intent", bits)
    return WritebackDecision(
        False,
        "routine turn skipped to prevent unbounded graph bloat (durable+unattended+high-blast)",
        bits,
    )
