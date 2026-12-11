"""Deterministic scoring of one prompt scene.

Pure functions only: no network, no ``lsda_gca`` imports, no filesystem.

Scoring definitions (plan §4.3, §1.3; offline spec §8):
- CFF: per scene, entity-equal mean of ``satisfied / F_ie``.  Entities with
  ``F_ie = 0`` do not enter CFF.  ``CFF-L`` maps an unresolved requirement to
  0 while ``CFF-U`` maps it to 1, so the truth lies in ``[CFF-L, CFF-U]``.
- SRF: scene-internal mean over required presence + relation requirements.
- Complete Entity: fraction of featured entities whose requirements are all
  satisfied (L) / all satisfied-or-unresolved (U).
- An explicitly absent entity (``instance_state=absent``) contributes 0 for all
  of its features and keeps the denominator.  An unresolved or ambiguous
  presence propagates ``unresolved`` downstream.  Execution-missing judge
  slots are *not* ``not_satisfied``: they are excluded from complete-case
  denominators and reported separately (the all-scene view counts them as
  unresolved).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from . import normalize
from .checklist import CFF, PRESENCE, RELATION, ChecklistItem, SceneIndex

SATISFIED = "satisfied"
NOT_SATISFIED = "not_satisfied"
UNRESOLVED = "unresolved"
MISSING = "missing"
STATUSES = (SATISFIED, NOT_SATISFIED, UNRESOLVED, MISSING)

POLICY_COMPLETE_CASE = "complete_case"
POLICY_ALL_SCENE = "all_scene"
POLICIES = (POLICY_COMPLETE_CASE, POLICY_ALL_SCENE)

_STATE_ALIASES = {
    "unique": "unique",
    "present": "unique",
    "single": "unique",
    "visible": "unique",
    "absent": "absent",
    "missing": "absent",
    "not_visible": "absent",
    "not visible": "absent",
    "none": "absent",
    "multiple_candidates": "multiple_candidates",
    "multiple candidates": "multiple_candidates",
    "multiple": "multiple_candidates",
    "several": "multiple_candidates",
    "candidates": "multiple_candidates",
    "ambiguous": "multiple_candidates",
    "uncertain": "uncertain",
    "unclear": "uncertain",
    "unsure": "uncertain",
    "unknown": "uncertain",
    "low": "uncertain",
}

_EXPLICIT_ABSENT_REASONS = {"explicit_absent", "entity_absent", "participant_absent", "absent"}


# ---------------------------------------------------------------------------
# Judge JSON -> deterministic item verdict
# ---------------------------------------------------------------------------


@dataclass
class ItemEval:
    verdict: str
    reason: str
    normalized: dict[str, Any] = field(default_factory=dict)
    matched_variant: str | None = None
    instance_state: str = ""
    visibility: str = ""
    skipped_call: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "reason": self.reason,
            "normalized": self.normalized,
            "matched_variant": self.matched_variant,
            "instance_state": self.instance_state,
            "visibility": self.visibility,
            "skipped_call": self.skipped_call,
        }


def normalize_instance_state(value: Any, default: str = "unique") -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    return _STATE_ALIASES.get(text, default)


def classify_item(item: ChecklistItem, parsed: Any) -> ItemEval:
    """Map one observer JSON payload to satisfied / not_satisfied / unresolved."""
    if parsed is None or not isinstance(parsed, Mapping):
        return ItemEval(UNRESOLVED, "unparsed")
    state_raw = parsed.get("instance_state")
    if state_raw is None or str(state_raw).strip() == "":
        state = "unique"
    else:
        state = normalize_instance_state(state_raw, default="uncertain")
    observation, evidence, visibility = normalize.normalize_parsed(parsed)
    normalized = observation.to_dict()
    if evidence:
        normalized["evidence"] = evidence
    base = ItemEval(
        verdict=UNRESOLVED,
        reason="",
        normalized=normalized,
        instance_state=state,
        visibility=visibility,
    )

    if not isinstance(parsed.get("observation"), (Mapping, str)) and not evidence:
        base.reason = "missing_observation"
        return base
    if state == "absent":
        base.verdict = NOT_SATISFIED
        base.reason = "explicit_absent"
        return base
    if state in ("multiple_candidates", "uncertain"):
        base.verdict = UNRESOLVED
        base.reason = f"instance_{state}"
        return base
    if visibility == "low":
        base.verdict = UNRESOLVED
        base.reason = "visibility_low"
        return base
    if item.kind == PRESENCE:
        base.verdict = SATISFIED
        base.reason = "presence_visible"
        return base
    if item.kind == RELATION:
        return _finish_match(base, normalize.match_relation(item.accepted_visual_variants, item.visual_requirement, observation))
    if item.kind == CFF:
        category = normalize.DIMENSION_TO_CATEGORY.get(item.dimension)
        if category and category in normalize.VOCAB:
            return _finish_match(
                base,
                normalize.match_attribute(
                    category,
                    item.accepted_visual_variants,
                    item.variant_mode,
                    item.visual_requirement,
                    observation,
                ),
            )
        # Unknown attribute dimension: conservative lexical fallback only.
        fallback = normalize.token_fallback(item.visual_requirement, observation)
        if fallback == SATISFIED:
            base.verdict = SATISFIED
            base.reason = "dimension_token_fallback_matched"
        elif fallback == NOT_SATISFIED:
            base.verdict = NOT_SATISFIED
            base.reason = "dimension_token_fallback_mismatch"
        else:
            base.verdict = UNRESOLVED
            base.reason = "unsupported_dimension"
        return base
    base.verdict = UNRESOLVED
    base.reason = "unsupported_kind"
    return base


def _finish_match(base: ItemEval, match: normalize.MatchResult) -> ItemEval:
    base.verdict = match.verdict
    base.reason = match.reason
    base.matched_variant = match.matched_variant
    if match.expected:
        base.normalized["expected"] = [sorted(group) for group in match.expected]
    if match.missing:
        base.normalized["missing"] = list(match.missing)
    return base


# ---------------------------------------------------------------------------
# Judge cache entries -> per-item outcomes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ItemOutcome:
    item_id: str
    status: str
    reason: str = ""
    skipped: bool = False
    image_sha: str = ""
    arm: str = ""


def entry_to_outcome(item: ChecklistItem, entry: Mapping[str, Any] | None) -> ItemOutcome:
    if not entry:
        return ItemOutcome(item.item_id, MISSING, "judge_missing")
    status = str(entry.get("status") or "").strip().lower()
    skipped = bool(entry.get("skipped_call"))
    if status == MISSING:
        return ItemOutcome(item.item_id, MISSING, str(entry.get("error_code") or "judge_missing"), skipped)
    eval_payload = entry.get("eval")
    if isinstance(eval_payload, Mapping):
        verdict = str(eval_payload.get("verdict") or "").strip().lower()
        if verdict in (SATISFIED, NOT_SATISFIED, UNRESOLVED):
            return ItemOutcome(item.item_id, verdict, str(eval_payload.get("reason") or ""), skipped)
    parsed = entry.get("parsed")
    if parsed is not None and isinstance(parsed, Mapping):
        result = classify_item(item, parsed)
        return ItemOutcome(item.item_id, result.verdict, result.reason, skipped)
    if status == UNRESOLVED:
        return ItemOutcome(item.item_id, UNRESOLVED, str(entry.get("reason") or "unresolved"), skipped)
    return ItemOutcome(item.item_id, UNRESOLVED, "no_eval")


def outcomes_from_entries(
    scene: SceneIndex,
    items_by_id: Mapping[str, ChecklistItem],
    entries_by_item: Mapping[str, Mapping[str, Any] | None],
) -> dict[str, ItemOutcome]:
    """Build item outcomes for one image; absent judge entries are ``missing``."""
    outcomes: dict[str, ItemOutcome] = {}
    for item_id in scene.item_ids:
        item = items_by_id[item_id]
        outcome = entry_to_outcome(item, entries_by_item.get(item_id))
        outcomes[item_id] = ItemOutcome(
            item_id=item_id,
            status=outcome.status,
            reason=outcome.reason,
            skipped=outcome.skipped,
        )
    return outcomes


# ---------------------------------------------------------------------------
# Downstream propagation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EffectiveOutcome:
    item_id: str
    kind: str
    dimension: str
    entity_id: str
    status: str
    reason: str
    skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "kind": self.kind,
            "dimension": self.dimension,
            "entity_id": self.entity_id,
            "status": self.status,
            "reason": self.reason,
            "skipped": self.skipped,
        }


def _is_explicit_absent(outcome: ItemOutcome) -> bool:
    return outcome.status == NOT_SATISFIED and outcome.reason in _EXPLICIT_ABSENT_REASONS


def resolve_scene(
    scene: SceneIndex,
    items_by_id: Mapping[str, ChecklistItem],
    outcomes: Mapping[str, ItemOutcome],
) -> dict[str, EffectiveOutcome]:
    """Apply presence/relation propagation and return effective statuses."""
    own: dict[str, ItemOutcome] = {
        item_id: outcomes.get(item_id) or ItemOutcome(item_id, MISSING, "no_judgement")
        for item_id in scene.item_ids
    }
    presence: dict[str, ItemOutcome] = {}
    for entity, item_id in scene.presence_items.items():
        presence[entity] = own[item_id]

    resolved: dict[str, EffectiveOutcome] = {}
    for item_id in scene.item_ids:
        item = items_by_id[item_id]
        outcome = own[item_id]
        status = outcome.status
        reason = outcome.reason
        if item.kind == CFF:
            dependency_ids: list[str] = []
            presence_id = scene.presence_items.get(item.entity_id)
            if presence_id:
                dependency_ids.append(presence_id)
            for dep in item.depends_on:
                if dep in own and dep not in dependency_ids:
                    dependency_ids.append(dep)
            dep_outcomes = [own[dep] for dep in dependency_ids]
            absent = any(_is_explicit_absent(dep) for dep in dep_outcomes)
            if absent:
                status, reason = NOT_SATISFIED, "entity_absent"
            elif status != MISSING:
                if any(dep.status == UNRESOLVED for dep in dep_outcomes):
                    status, reason = UNRESOLVED, "dependency_unresolved"
                elif any(dep.status == MISSING for dep in dep_outcomes) and status not in (SATISFIED, NOT_SATISFIED):
                    status, reason = MISSING, "dependency_missing"
        elif item.kind == RELATION:
            participants = item.participants
            participant_outcomes = [presence[entity] for entity in participants if entity in presence]
            if any(_is_explicit_absent(dep) for dep in participant_outcomes):
                status, reason = NOT_SATISFIED, "participant_absent"
            elif status != MISSING:
                if any(dep.status == UNRESOLVED for dep in participant_outcomes):
                    status, reason = UNRESOLVED, "participant_unresolved"
                elif any(dep.status == MISSING for dep in participant_outcomes) and status not in (SATISFIED, NOT_SATISFIED):
                    status, reason = MISSING, "participant_missing"
        elif item.kind != PRESENCE:
            status, reason = UNRESOLVED, "unsupported_kind"
        resolved[item_id] = EffectiveOutcome(
            item_id=item_id,
            kind=item.kind,
            dimension=item.dimension,
            entity_id=item.entity_id,
            status=status,
            reason=reason,
            skipped=outcome.skipped,
        )
    return resolved


# ---------------------------------------------------------------------------
# Scene score
# ---------------------------------------------------------------------------


def _contribution(status: str, policy: str) -> tuple[float, float] | None:
    """(L contribution, U contribution) or None when excluded from denominator."""
    if status == SATISFIED:
        return 1.0, 1.0
    if status == NOT_SATISFIED:
        return 0.0, 0.0
    if status == UNRESOLVED:
        return 0.0, 1.0
    if status == MISSING:
        if policy == POLICY_ALL_SCENE:
            return 0.0, 1.0  # execution missing reported as unresolved in this view
        return None
    raise ValueError(f"unknown status {status!r}")


@dataclass
class EntityScore:
    entity_id: str
    f_ie: int
    n_eval: int = 0
    n_satisfied: int = 0
    n_not_satisfied: int = 0
    n_unresolved: int = 0
    n_missing: int = 0
    cff_l: float | None = None
    cff_u: float | None = None
    complete_l: bool | None = None
    complete_u: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "f_ie": self.f_ie,
            "n_eval": self.n_eval,
            "n_satisfied": self.n_satisfied,
            "n_not_satisfied": self.n_not_satisfied,
            "n_unresolved": self.n_unresolved,
            "n_missing": self.n_missing,
            "cff_l": _round(self.cff_l),
            "cff_u": _round(self.cff_u),
            "complete_l": self.complete_l,
            "complete_u": self.complete_u,
        }


@dataclass
class SceneScore:
    p_id: str
    scene_id: str
    policy: str = POLICY_COMPLETE_CASE
    n_slots: int = 0
    n_cff: int = 0
    n_srf: int = 0
    n_featured_entities: int = 0
    entities: list[EntityScore] = field(default_factory=list)
    cff_l: float | None = None
    cff_u: float | None = None
    srf_l: float | None = None
    srf_u: float | None = None
    complete_l: float | None = None
    complete_u: float | None = None
    n_executed: int = 0
    n_missing: int = 0
    n_unresolved: int = 0
    n_skipped: int = 0
    missing_by_kind: dict[str, int] = field(default_factory=dict)
    unresolved_by_kind: dict[str, int] = field(default_factory=dict)
    effective: dict[str, EffectiveOutcome] = field(default_factory=dict, repr=False)

    @property
    def unresolved_rate(self) -> float | None:
        denominator = self.n_slots - self.n_missing
        if denominator <= 0:
            return None
        return self.n_unresolved / denominator

    @property
    def missing_rate(self) -> float | None:
        if self.n_slots <= 0:
            return None
        return self.n_missing / self.n_slots

    @property
    def cff_point(self) -> float | None:
        """Point estimate only when the L/U bounds coincide."""
        if self.cff_l is not None and self.cff_u is not None and abs(self.cff_l - self.cff_u) < 1e-12:
            return self.cff_l
        return None

    def to_dict(self, include_effective: bool = False) -> dict[str, Any]:
        payload = {
            "p_id": self.p_id,
            "scene_id": self.scene_id,
            "policy": self.policy,
            "n_slots": self.n_slots,
            "n_cff": self.n_cff,
            "n_srf": self.n_srf,
            "n_featured_entities": self.n_featured_entities,
            "entities": [entity.to_dict() for entity in self.entities],
            "cff_l": _round(self.cff_l),
            "cff_u": _round(self.cff_u),
            "cff": _round(self.cff_point),
            "srf_l": _round(self.srf_l),
            "srf_u": _round(self.srf_u),
            "complete_l": _round(self.complete_l),
            "complete_u": _round(self.complete_u),
            "n_executed": self.n_executed,
            "n_missing": self.n_missing,
            "n_unresolved": self.n_unresolved,
            "n_skipped": self.n_skipped,
            "unresolved_rate": _round(self.unresolved_rate),
            "missing_rate": _round(self.missing_rate),
            "missing_by_kind": dict(self.missing_by_kind),
            "unresolved_by_kind": dict(self.unresolved_by_kind),
        }
        if include_effective:
            payload["effective"] = {item_id: out.to_dict() for item_id, out in sorted(self.effective.items())}
        return payload


def _round(value: float | None, digits: int = 8) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    if not values:
        return None
    return sum(values) / len(values)


def score_scene(
    scene: SceneIndex,
    items_by_id: Mapping[str, ChecklistItem],
    outcomes: Mapping[str, ItemOutcome],
    *,
    policy: str = POLICY_COMPLETE_CASE,
) -> SceneScore:
    if policy not in POLICIES:
        raise ValueError(f"unknown missing-data policy {policy!r}")
    effective = resolve_scene(scene, items_by_id, outcomes)
    score = SceneScore(p_id=scene.p_id, scene_id=scene.scene_id, policy=policy)
    score.effective = effective
    score.n_slots = len(scene.item_ids)
    score.n_cff = len(scene.feature_items) and sum(len(ids) for ids in scene.feature_items.values()) or 0
    score.n_srf = len(scene.presence_items) + len(scene.relation_items)
    score.n_missing = sum(1 for out in effective.values() if out.status == MISSING)
    score.n_unresolved = sum(1 for out in effective.values() if out.status == UNRESOLVED)
    score.n_skipped = sum(1 for out in effective.values() if out.skipped)
    score.n_executed = score.n_slots - score.n_missing
    missing_by_kind: Counter[str] = Counter()
    unresolved_by_kind: Counter[str] = Counter()
    for out in effective.values():
        if out.status == MISSING:
            missing_by_kind[out.kind] += 1
        elif out.status == UNRESOLVED:
            unresolved_by_kind[out.kind] += 1
    score.missing_by_kind = dict(sorted(missing_by_kind.items()))
    score.unresolved_by_kind = dict(sorted(unresolved_by_kind.items()))

    # -- CFF (entity-equal mean) ------------------------------------------
    entity_scores: list[EntityScore] = []
    for entity_id in scene.feature_entities:
        feature_ids = scene.feature_items[entity_id]
        entity = EntityScore(entity_id=entity_id, f_ie=len(feature_ids))
        numerators_l: list[float] = []
        numerators_u: list[float] = []
        for item_id in feature_ids:
            out = effective[item_id]
            if out.status == SATISFIED:
                entity.n_satisfied += 1
            elif out.status == NOT_SATISFIED:
                entity.n_not_satisfied += 1
            elif out.status == UNRESOLVED:
                entity.n_unresolved += 1
            elif out.status == MISSING:
                entity.n_missing += 1
            contribution = _contribution(out.status, policy)
            if contribution is None:
                continue
            numerators_l.append(contribution[0])
            numerators_u.append(contribution[1])
        entity.n_eval = len(numerators_l)
        if entity.n_eval:
            entity.cff_l = sum(numerators_l) / entity.n_eval
            entity.cff_u = sum(numerators_u) / entity.n_eval
            entity.complete_l = entity.cff_l >= 1.0 - 1e-12
            entity.complete_u = entity.cff_u >= 1.0 - 1e-12
        entity_scores.append(entity)
    score.entities = entity_scores
    score.n_featured_entities = len(entity_scores)
    score.cff_l = _mean(entity.cff_l for entity in entity_scores if entity.cff_l is not None)
    score.cff_u = _mean(entity.cff_u for entity in entity_scores if entity.cff_u is not None)

    # -- Complete Entity ---------------------------------------------------
    complete_l = [1.0 if entity.complete_l else 0.0 for entity in entity_scores if entity.complete_l is not None]
    complete_u = [1.0 if entity.complete_u else 0.0 for entity in entity_scores if entity.complete_u is not None]
    score.complete_l = _mean(complete_l)
    score.complete_u = _mean(complete_u)

    # -- SRF (scene-internal requirement mean) -----------------------------
    srf_ids = list(scene.presence_items.values()) + list(scene.relation_items)
    srf_l: list[float] = []
    srf_u: list[float] = []
    for item_id in srf_ids:
        contribution = _contribution(effective[item_id].status, policy)
        if contribution is None:
            continue
        srf_l.append(contribution[0])
        srf_u.append(contribution[1])
    score.srf_l = _mean(srf_l)
    score.srf_u = _mean(srf_u)
    return score


def score_from_entries(
    scene: SceneIndex,
    items_by_id: Mapping[str, ChecklistItem],
    entries_by_item: Mapping[str, Mapping[str, Any] | None],
    *,
    policy: str = POLICY_COMPLETE_CASE,
) -> SceneScore:
    outcomes = outcomes_from_entries(scene, items_by_id, entries_by_item)
    return score_scene(scene, items_by_id, outcomes, policy=policy)


# ---------------------------------------------------------------------------
# Mechanism helper: requirement-level transitions between two arms
# ---------------------------------------------------------------------------


@dataclass
class RequirementTransitions:
    n_items: int = 0
    full_satisfied_total: int = 0
    full_unsatisfied_total: int = 0
    retained: int = 0  # FULL satisfied -> selected satisfied
    degraded: int = 0  # FULL satisfied -> selected not satisfied
    degraded_unresolved: int = 0  # FULL satisfied -> selected unresolved
    recovered: int = 0  # FULL not satisfied -> selected satisfied
    still_unsatisfied: int = 0  # FULL not satisfied -> selected not satisfied
    recovered_unresolved: int = 0  # FULL not satisfied -> selected unresolved
    selected_satisfied_total: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_items": self.n_items,
            "full_satisfied_total": self.full_satisfied_total,
            "full_unsatisfied_total": self.full_unsatisfied_total,
            "retained": self.retained,
            "degraded": self.degraded,
            "degraded_unresolved": self.degraded_unresolved,
            "recovered": self.recovered,
            "still_unsatisfied": self.still_unsatisfied,
            "recovered_unresolved": self.recovered_unresolved,
            "selected_satisfied_total": self.selected_satisfied_total,
        }


def compare_requirements(
    scene: SceneIndex,
    full_effective: Mapping[str, EffectiveOutcome],
    selected_effective: Mapping[str, EffectiveOutcome],
    *,
    item_filter: Iterable[str] | None = None,
) -> RequirementTransitions:
    """Count item-level transitions between FULL and a selected GCAG image."""
    allowed = set(item_filter) if item_filter is not None else None
    transitions = RequirementTransitions()
    for item_id in scene.item_ids:
        if allowed is not None and item_id not in allowed:
            continue
        full_out = full_effective.get(item_id)
        sel_out = selected_effective.get(item_id)
        if full_out is None or sel_out is None:
            continue
        transitions.n_items += 1
        if sel_out.status == SATISFIED:
            transitions.selected_satisfied_total += 1
        if full_out.status == SATISFIED:
            transitions.full_satisfied_total += 1
            if sel_out.status == SATISFIED:
                transitions.retained += 1
            elif sel_out.status == NOT_SATISFIED:
                transitions.degraded += 1
            elif sel_out.status == UNRESOLVED:
                transitions.degraded_unresolved += 1
        elif full_out.status == NOT_SATISFIED:
            transitions.full_unsatisfied_total += 1
            if sel_out.status == SATISFIED:
                transitions.recovered += 1
            elif sel_out.status == NOT_SATISFIED:
                transitions.still_unsatisfied += 1
            elif sel_out.status == UNRESOLVED:
                transitions.recovered_unresolved += 1
    return transitions
