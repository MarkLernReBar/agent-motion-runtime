"""Deterministic motion routing and per-turn skill injection middleware.

Turns are routed by interaction motion (lookup, deep read, write, multi-step
workflow, reasoning, clarification, builder handoff, recovery, meta/brief)
rather than by domain topic. Only the matched motion skill is prepended to the
system message for that turn, keeping the base prompt lean.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

from .context import SystemPromptMessage

__all__ = [
    "QUICK_LOOKUP",
    "DEEP_READ",
    "SINGLE_WRITE",
    "MULTI_STEP_ACTION",
    "STRATEGIC_REASONING",
    "CLARIFICATION",
    "BUILDER_HANDOFF",
    "RECOVERY",
    "META_BRIEF",
    "MOTIONS",
    "ARTIFACT_CAPABLE_MOTIONS",
    "MotionSkillRegistry",
    "MotionRoutingMiddleware",
    "classify_motion",
    "classify_motions",
    "build_motion_preamble",
    "load_motion_skill",
    "load_artifacts_skill",
]

logger = logging.getLogger("agent_motion_runtime.motions")

QUICK_LOOKUP = "quick_lookup"
DEEP_READ = "deep_read"
SINGLE_WRITE = "single_write"
MULTI_STEP_ACTION = "multi_step_action"
STRATEGIC_REASONING = "strategic_reasoning"
CLARIFICATION = "clarification"
BUILDER_HANDOFF = "builder_handoff"
RECOVERY = "recovery"
META_BRIEF = "meta_brief"

MOTIONS: tuple[str, ...] = (
    QUICK_LOOKUP,
    DEEP_READ,
    SINGLE_WRITE,
    MULTI_STEP_ACTION,
    STRATEGIC_REASONING,
    CLARIFICATION,
    BUILDER_HANDOFF,
    RECOVERY,
    META_BRIEF,
)

ARTIFACT_CAPABLE_MOTIONS: frozenset[str] = frozenset(
    {
        QUICK_LOOKUP,
        DEEP_READ,
        SINGLE_WRITE,
        MULTI_STEP_ACTION,
        STRATEGIC_REASONING,
        BUILDER_HANDOFF,
        RECOVERY,
    }
)

_PRIMITIVE_SHAPE_MOTIONS: frozenset[str] = frozenset(
    {QUICK_LOOKUP, DEEP_READ, STRATEGIC_REASONING}
)

_SKILLS_DIR = Path(__file__).resolve().parent / "skills"
_MOTIONS_DIR = _SKILLS_DIR / "motions"
_ARTIFACTS_SKILL_PATH = _SKILLS_DIR / "artifacts.md"


class MotionSkillRegistry:
    """Declarative filesystem or in-memory registry for motion skill documents."""

    def __init__(
        self,
        *,
        motions_dir: Path | None = None,
        artifacts_skill_path: Path | None = None,
        inline_skills: dict[str, str] | None = None,
        inline_artifacts_skill: str | None = None,
    ) -> None:
        self.motions_dir = motions_dir if motions_dir is not None else _MOTIONS_DIR
        self.artifacts_skill_path = (
            artifacts_skill_path if artifacts_skill_path is not None else _ARTIFACTS_SKILL_PATH
        )
        self._inline_skills = dict(inline_skills or {})
        self._inline_artifacts = inline_artifacts_skill
        self._cache: dict[str, str] = {}
        self._artifacts_cache: str | None = None

    def clear_cache(self) -> None:
        self._cache.clear()
        self._artifacts_cache = None

    def load_motion(self, motion: str) -> str:
        if motion not in MOTIONS:
            logger.warning("motion_routing: unknown motion %r; no skill loaded", motion)
            return ""
        if motion in self._inline_skills:
            return self._inline_skills[motion].strip()
        if motion in self._cache:
            return self._cache[motion]
        path = self.motions_dir / f"{motion}.md"
        try:
            text = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            logger.info("motion_routing: skill %r absent at %s; using base prompt", motion, path)
            text = ""
        except OSError as exc:
            logger.warning("motion_routing: failed reading %s: %s", path, exc)
            text = ""
        self._cache[motion] = text
        return text

    def load_artifacts(self) -> str:
        if self._inline_artifacts is not None:
            return self._inline_artifacts.strip()
        if self._artifacts_cache is not None:
            return self._artifacts_cache
        try:
            text = self.artifacts_skill_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            logger.info(
                "motion_routing: artifacts skill absent at %s; omitting artifact reference",
                self.artifacts_skill_path,
            )
            text = ""
        except OSError as exc:
            logger.warning("motion_routing: failed reading %s: %s", self.artifacts_skill_path, exc)
            text = ""
        self._artifacts_cache = text
        return text


@cache
def load_motion_skill(motion: str) -> str:
    """Return the bundled skill markdown for ``motion``, or ``""`` when absent."""
    if motion not in MOTIONS:
        logger.warning("motion_routing: unknown motion %r; no skill loaded", motion)
        return ""
    path = _MOTIONS_DIR / f"{motion}.md"
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        logger.info("motion_routing: skill %r not found at %s; falling back to base prompt", motion, path)
        return ""
    except OSError as exc:
        logger.warning("motion_routing: failed to read skill %s: %s", path, exc)
        return ""


@lru_cache(maxsize=1)
def load_artifacts_skill() -> str:
    """Return the shared artifact reference skill markdown, or ``""`` when absent."""
    try:
        return _ARTIFACTS_SKILL_PATH.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        logger.info(
            "motion_routing: artifacts.md not found at %s; omitting artifact reference",
            _ARTIFACTS_SKILL_PATH,
        )
        return ""
    except OSError as exc:
        logger.warning("motion_routing: failed to read artifacts.md: %s", exc)
        return ""


def _focal_entity_directive(motions: Iterable[str], context: Any | None) -> str:
    motion_list = list(motions)
    if not context or not any(m in _PRIMITIVE_SHAPE_MOTIONS for m in motion_list):
        return ""
    focal = list(getattr(context, "focal_entities", None) or [])
    if not focal:
        return ""

    lines = [
        "## Resolved focal entities (structured rendering via tools)",
        "",
        "These IDs are already resolved in the turn context. For each entity named in "
        "visible prose, call `chip_entity` with the exact label and `entity_id` below. "
        "For judgment and read motions, call `propose_reasoning_block` (collapsed evidence) "
        "and `propose_choice_bar` (2 to 4 next moves) when the active motion skill requires them.",
        "",
        "Emit structured items only through tool calls rather than raw markdown fences or XML tags.",
        "",
    ]
    for ref in focal[:8]:
        entity_type = str(getattr(ref, "entity_type", None) or "").strip()
        entity_id = str(getattr(ref, "entity_id", None) or "").strip()
        label = str(getattr(ref, "name", None) or "").strip() or entity_id
        if entity_type and entity_id:
            lines.append(f"- **{entity_type}**: {label} (`entity_id={entity_id}`)")
    return "\n".join(lines).strip()


def build_motion_preamble(
    motions: Iterable[str],
    context: Any | None = None,
    *,
    registry: MotionSkillRegistry | None = None,
) -> str:
    """Assemble the per-turn system-prompt preamble for ``motions``."""
    ordered: list[str] = []
    seen: set[str] = set()
    for motion in motions:
        if motion and motion not in seen and motion in MOTIONS:
            seen.add(motion)
            ordered.append(motion)
    if not ordered:
        return ""

    sections: list[str] = []
    want_artifacts = False
    for motion in ordered:
        skill_text = registry.load_motion(motion) if registry is not None else load_motion_skill(motion)
        if skill_text:
            sections.append(f"## Motion: {motion}\n\n{skill_text}")
        if motion in ARTIFACT_CAPABLE_MOTIONS:
            want_artifacts = True

    if want_artifacts:
        artifacts_text = (
            registry.load_artifacts() if registry is not None else load_artifacts_skill()
        )
        if artifacts_text:
            sections.append(artifacts_text)

    if not sections:
        return ""

    header = (
        "# Active response motion\n\n"
        f"Routed motion(s) for this turn: {', '.join(ordered)}.\n"
        "Follow the matched motion skeleton(s) below. The active motion pre-filters the "
        "allowed artifact vocabulary. Select artifacts by the shape of the result, not the "
        "shape of the question."
    )
    focal_directive = _focal_entity_directive(ordered, context)
    body_sections = [*sections]
    if focal_directive:
        body_sections.append(focal_directive)
    return "\n\n".join([header, *body_sections]).strip()


# ----------------------------------------------------------------------------
# Deterministic rule-based classifier
# ----------------------------------------------------------------------------

_RECOVERY_PATTERNS = (
    r"\bthat'?s not right\b",
    r"\bthat'?s wrong\b",
    r"\bthat is wrong\b",
    r"\bthat'?s incorrect\b",
    r"\bnot what i (asked|meant|wanted)\b",
    r"\byou (got|were) (it )?wrong\b",
    r"\byou made a mistake\b",
    r"\bwrong\b.*\b(answer|account|deal|contact|record|entity)\b",
    r"\bundo\b",
    r"\brevert\b",
    r"\broll ?back\b",
    r"\btake (that|it) back\b",
    r"\bredo\b",
    r"\bwhy did you\b",
    r"\bwhy didn'?t you\b",
    r"\bthat'?s not what i\b",
    r"\bno,? that'?s\b",
)

_BUILDER_PATTERNS = (
    r"\bbuild (me )?(an?|the|my) "
    r"(agent|engine|workflow|facilitator|bot|assistant|automation|pipeline|flow)\b",
    r"\b(design|create|set ?up|make|spin up|scaffold) (me )?(an?|the|my) "
    r"(agent|engine|workflow|facilitator|bot|assistant|automation|pipeline|flow)\b",
    r"\b(agent|workflow|facilitator) builder\b",
    r"\bnode canvas\b",
    r"\bbuild .*\b(agent|engine|workflow|facilitator)\b",
)

_WRITE_VERB_PATTERNS = (
    r"\bupdate\b",
    r"\bchange\b",
    r"\bset\b",
    r"\bmove\b",
    r"\bcreate\b",
    r"\badd\b",
    r"\blog\b",
    r"\brecord\b",
    r"\bschedule\b",
    r"\bsend\b",
    r"\bdraft\b",
    r"\bassign\b",
    r"\bclose\b",
    r"\bmark\b",
    r"\bdelete\b",
    r"\bremove\b",
    r"\barchive\b",
    r"\brename\b",
    r"\bedit\b",
    r"\bpush\b",
    r"\bsync\b",
)

_REASONING_PATTERNS = (
    r"\bwhy is\b",
    r"\bwhy are\b",
    r"\bwhy did\b(?!.*\byou\b)",
    r"\bwhy might\b",
    r"\bwhy would\b",
    r"\bprep me\b",
    r"\bprepare me\b",
    r"\bbrief me\b",
    r"\bget me ready\b",
    r"\bwhat'?s (the )?risk\b",
    r"\bat risk\b",
    r"\bshould (i|we)\b",
    r"\bwhat should\b",
    r"\bhow do (i|we) (handle|approach|win|save|rescue)\b",
    r"\bstrateg(y|ic|ize)\b",
    r"\bgame ?plan\b",
    r"\bthink through\b",
    r"\breason (about|through)\b",
    r"\bmake the case\b",
    r"\bpros and cons\b",
    r"\btrade ?offs?\b",
    r"\bforecast gap\b",
    r"\bflagged deals\b",
    r"\bneed action today\b",
    r"\bmeetings still need prep\b",
    r"\bwalk me through\b.*\brisk\b",
    r"\bwhy is\b.*\bstalling\b",
    r"\bwhat should (i|we) do about\b",
)

_OPERATIONAL_REASONING_PATTERNS = (
    r"\bflagged deals\b",
    r"\bforecast gap\b",
    r"\bquarter target\b",
    r"\bmeetings still need prep\b",
    r"\bpipeline risk\b",
    r"\bslipping commitments\b",
    r"\breplies needing response\b",
)

_DECISION_QUESTION_PATTERNS = (
    r"\bshould (i|we)\b",
    r"\bwhy (is|are|did|might|would|should)\b",
    r"\bwhat should\b",
    r"\bdo you think\b",
    r"\bis it worth\b",
    r"\bwould it (be|make sense)\b",
    r"\bwhat'?s the (best|right) (way|move|play|call)\b",
)

_DEEP_READ_PATTERNS = (
    r"\bfull picture\b",
    r"\bdeep ?dive\b",
    r"\bcompare\b",
    r"\bcomparison\b",
    r"\bvs\.?\b",
    r"\bversus\b",
    r"\boverview\b",
    r"\beverything (about|on)\b",
    r"\ball (the )?(deals|accounts|contacts|activity|details|records)\b",
    r"\bwalk me through\b",
    r"\bbreak ?down\b",
    r"\btell me about\b",
    r"\bgive me (the|a) (full|complete|whole|detailed)\b",
    r"\bsumm(ary|arize)\b",
    r"\btimeline\b",
    r"\bhistory of\b",
    r"\bhow (is|are) .* (doing|performing|trending)\b",
)

_QUICK_LOOKUP_PATTERNS = (
    r"\bfind\b",
    r"\bwho (is|owns|manages|runs|leads)\b",
    r"\bwho'?s\b",
    r"\bwhat'?s (the|their|his|her|its)\b",
    r"\bwhat is (the|their|his|her|its)\b",
    r"\bwhich\b",
    r"\bwhen (is|was|did)\b",
    r"\bwhere (is|are)\b",
    r"\bhow many\b",
    r"\bhow much\b",
    r"\blook ?up\b",
    r"\bshow me\b",
    r"\bget (me )?(the )?(owner|email|phone|stage|status|value|amount|name|number)\b",
    r"\bpull up\b",
    r"\bdo (i|we) have\b",
)

_META_PATTERNS = (
    r"\bwhat can you (do|help)\b",
    r"\bwhat are you (able|capable)\b",
    r"\bhow do you work\b",
    r"\bwhat'?s your\b",
    r"\bwhat are your (capabilities|features|skills)\b",
    r"\bcan you\b.*\?",
    r"\bremember (that|this|to)\b",
    r"\b(save|set) (my|the) preference\b",
    r"\btone preference\b",
    r"\bhow do i (change|set|update)\b.*\bpreference\b",
    r"\bfrom now on\b",
    r"\bi prefer\b",
    r"\bcall me\b",
    r"\bmy name is\b",
    r"\bhelp\b\s*$",
    r"\bwho are you\b",
    r"\bwhat do you know\b",
)

_VAGUE_REFERENCE_PATTERNS = (
    r"^\s*(it|that|this|them|those|these|they|he|she|him|her)\b",
    r"\bthe (one|deal|account|contact|thing|record)\s*$",
    r"\bwhat about (it|that|this|them)\b",
    r"\band (it|that|this|them)\?*\s*$",
    r"\bsend it to (them|him|her|the team)\b",
)

_VAGUE_OBJECT_REFERENCE_PATTERNS = (
    r"\b(?:follow\s+up|follow-up|email|message|draft|send|call|contact|update|log|move|assign)\b"
    r"[^.!?]{0,80}\b(?:with|to|for|about)?\s*"
    r"(?:them|him|her|it|that(?!\s+(?:account|deal|contact|person|company|task|workflow|activity|call|meeting|record|ticket)\b)"
    r"|this(?!\s+(?:account|deal|contact|person|company|task|workflow|activity|call|meeting|record|ticket)\b))\b",
    r"\b(?:with|to|for|about)\s+"
    r"(?:them|him|her|it|that(?!\s+(?:account|deal|contact|person|company|task|workflow|activity|call|meeting|record|ticket)\b)"
    r"|this(?!\s+(?:account|deal|contact|person|company|task|workflow|activity|call|meeting|record|ticket)\b))\b",
)

_CONFIRM_PATTERNS = (
    r"^\s*(yes|yep|yeah|yup|ok|okay|sure|do it|go ahead|confirm|approved?|send it|proceed)\b",
)

_MULTI_STEP_CONNECTORS = (
    r"\bthen\b",
    r"\band then\b",
    r"\bafter that\b",
    r"\bfirst .* (then|and|next)\b",
    r"\bnext,?\b",
    r"\bfinally\b",
    r"\bstep \d\b",
    r"\b\d\.\s",
)


def _compile(patterns: Iterable[str]) -> list[re.Pattern[str]]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


_RECOVERY_RE = _compile(_RECOVERY_PATTERNS)
_BUILDER_RE = _compile(_BUILDER_PATTERNS)
_WRITE_VERB_RE = _compile(_WRITE_VERB_PATTERNS)
_REASONING_RE = _compile(_REASONING_PATTERNS)
_DECISION_QUESTION_RE = _compile(_DECISION_QUESTION_PATTERNS)
_DEEP_READ_RE = _compile(_DEEP_READ_PATTERNS)
_QUICK_LOOKUP_RE = _compile(_QUICK_LOOKUP_PATTERNS)
_META_RE = _compile(_META_PATTERNS)
_VAGUE_RE = _compile(_VAGUE_REFERENCE_PATTERNS)
_VAGUE_OBJECT_RE = _compile(_VAGUE_OBJECT_REFERENCE_PATTERNS)
_CONFIRM_RE = _compile(_CONFIRM_PATTERNS)
_MULTI_STEP_RE = _compile(_MULTI_STEP_CONNECTORS)
_OPERATIONAL_REASONING_RE = _compile(_OPERATIONAL_REASONING_PATTERNS)

_CONCRETE_REFERENT_RE = re.compile(
    r"\b(?:the|a|an|this|that)\s+"
    r"(?:account|deal|contact|person|company|task|workflow|activity|call|meeting|record|ticket)\b",
    re.IGNORECASE,
)


def _any(regexes: list[re.Pattern[str]], text: str) -> bool:
    return any(rx.search(text) for rx in regexes)


def _count_matches(regexes: list[re.Pattern[str]], text: str) -> int:
    return sum(1 for rx in regexes if rx.search(text))


def _has_multi_step_structure(text: str) -> bool:
    if _any(_MULTI_STEP_RE, text):
        return _any(_WRITE_VERB_RE, text)
    if " and " in text and _count_matches(_WRITE_VERB_RE, text) >= 2:
        return True
    return False


def _has_local_antecedent_for_object_pronoun(text: str) -> bool:
    pronoun_match = re.search(r"\b(?:it|that|this)\b", text, re.IGNORECASE)
    if not pronoun_match:
        return False
    before = text[: pronoun_match.start()]
    return bool(_CONCRETE_REFERENT_RE.search(before))


def _is_vague_reference(text: str, has_focal_entities: bool) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if has_focal_entities:
        return False
    if _any(_VAGUE_RE, stripped) and len(stripped.split()) <= 5:
        return True
    if _any(_VAGUE_OBJECT_RE, stripped) and not _has_local_antecedent_for_object_pronoun(stripped):
        return True
    return False


def _latest_user_text(messages: list[Any]) -> str:
    if not messages:
        return ""
    for message in reversed(messages):
        cls = type(message).__name__.lower()
        if "human" in cls:
            content = getattr(message, "content", "")
            return content if isinstance(content, str) else str(getattr(message, "text", content))
        if "aimessage" in cls or cls == "ai":
            continue
        role = getattr(message, "role", None) or getattr(message, "type", None)
        if str(role).lower() in {"human", "user"}:
            content = getattr(message, "content", "")
            return content if isinstance(content, str) else str(content)
        if isinstance(message, dict) and str(message.get("role") or "").lower() in {"human", "user"}:
            content = message.get("content") or ""
            return content if isinstance(content, str) else str(content)
    return ""


def _is_pending_confirmation(context: Any, lowered_text: str) -> bool:
    pending = getattr(context, "pending_action", None)
    action_state = getattr(context, "action_state", None)
    state_name = getattr(action_state, "name", "") or str(action_state or "")
    drafting = "DRAFT_PENDING" in state_name.upper() or bool(pending)
    return drafting and _any(_CONFIRM_RE, lowered_text)


def classify_motion(
    messages: list[Any],
    context: Any | None = None,
) -> str:
    """Deterministically classify a turn into one of the 9 canonical motions."""
    text = _latest_user_text(messages).strip()
    lowered = text.lower()
    has_focal = bool(context and getattr(context, "focal_entities", None))

    if _any(_RECOVERY_RE, lowered):
        return RECOVERY

    if context is not None and _is_pending_confirmation(context, lowered):
        return SINGLE_WRITE

    if _any(_BUILDER_RE, lowered):
        return BUILDER_HANDOFF

    if _is_vague_reference(lowered, has_focal):
        return CLARIFICATION

    if _any(_META_RE, lowered):
        return META_BRIEF

    is_write = _any(_WRITE_VERB_RE, lowered)
    is_reasoning = _any(_REASONING_RE, lowered)
    is_decision_question = _any(_DECISION_QUESTION_RE, lowered)
    is_deep = _any(_DEEP_READ_RE, lowered)
    is_quick = _any(_QUICK_LOOKUP_RE, lowered)

    if is_decision_question:
        return STRATEGIC_REASONING

    if is_write:
        if _has_multi_step_structure(lowered):
            return MULTI_STEP_ACTION
        return SINGLE_WRITE

    if is_reasoning or _any(_OPERATIONAL_REASONING_RE, lowered):
        return STRATEGIC_REASONING

    if is_deep:
        return DEEP_READ

    if is_quick:
        return QUICK_LOOKUP

    if len(lowered.split()) >= 3:
        return DEEP_READ
    return META_BRIEF


def classify_motions(
    messages: list[Any],
    context: Any | None = None,
) -> list[str]:
    """Return the ordered list of motions to inject for this turn."""
    primary = classify_motion(messages, context)
    motions = [primary]

    text = _latest_user_text(messages).lower()
    if primary == CLARIFICATION and META_BRIEF not in motions:
        motions.append(META_BRIEF)

    if primary in {SINGLE_WRITE, MULTI_STEP_ACTION} and _any(_REASONING_RE, text):
        motions.append(STRATEGIC_REASONING)

    return motions


def _prepend_system_message(request: Any, preamble: str) -> Any:
    if not preamble:
        return request
    current = getattr(request, "system_message", None)
    if current is None:
        base_text = ""
        msg_cls: type[Any] = SystemPromptMessage
    elif isinstance(current, str):
        base_text = current
        msg_cls = SystemPromptMessage
    else:
        raw_content = getattr(current, "content", "")
        base_text = raw_content if isinstance(raw_content, str) else str(raw_content)
        msg_cls = type(current)
    new_content = f"{preamble}\n\n{base_text}".strip() if base_text else preamble
    return request.override(system_message=msg_cls(content=new_content))


class MotionRoutingMiddleware:
    """Classify the turn motion and prepend only the matched skill to the system prompt."""

    name = "motion_routing"

    def __init__(self, *, registry: MotionSkillRegistry | None = None) -> None:
        self.registry = registry

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(self._route(request))

    async def awrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return await handler(self._route(request))

    def _route(self, request: Any) -> Any:
        try:
            runtime = getattr(request, "runtime", None)
            context = getattr(runtime, "context", None) if runtime is not None else None
            messages = list(getattr(request, "messages", []) or [])
            motions = classify_motions(messages, context)
            preamble = build_motion_preamble(motions, context, registry=self.registry)
            if not preamble:
                return request
            return _prepend_system_message(request, preamble)
        except Exception:
            logger.exception("motion_routing: routing failed; using base prompt")
            return request
