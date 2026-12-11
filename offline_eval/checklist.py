"""Frozen checklist loader for the GCAG offline evaluation.

The checklist is produced by another workstream and is frozen before judging
(plan §4.1.2).  This loader is deliberately defensive: it accepts the frozen
``{"meta": ..., "items": [...]}`` container (or a bare item list), coerces
light type variations, keeps unknown fields in ``raw`` and validates structural
invariants.  Fatal problems raise :class:`ChecklistError`; softer contract
issues are collected in :attr:`Checklist.warnings` so the pipeline can proceed
and the report can surface them.

The loader never imports ``lsda_gca`` and never needs the prompt images,
knowledge JSONs or scene JSONs: the checklist is the only scoring standard.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

CFF = "cultural_feature"
PRESENCE = "presence"
RELATION = "relation"
KINDS = (CFF, PRESENCE, RELATION)

_KIND_ALIASES = {
    "cultural_feature": CFF,
    "culturalfeature": CFF,
    "cultural": CFF,
    "cff": CFF,
    "feature": CFF,
    "presence": PRESENCE,
    "srf_presence": PRESENCE,
    "srf-presence": PRESENCE,
    "relation": RELATION,
    "srf_relation": RELATION,
    "srf-relation": RELATION,
    "relations": RELATION,
}

_VARIANT_MODES = {"any_of", "all_of"}


class ChecklistError(ValueError):
    """Raised when the checklist container is structurally unusable."""


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return " ".join(_as_text(v) for v in value if v is not None).strip()
    return str(value).strip()


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for entry in value:
            text = _as_text(entry)
            if text:
                out.append(text)
        return out
    text = _as_text(value)
    return [text] if text else []


@dataclass
class ChecklistItem:
    item_id: str
    p_id: str
    scene_id: str
    entity_id: str
    entity_ids: tuple[str, ...]
    kind: str
    dimension: str
    feature_id: str
    source_ids: tuple[str, ...]
    required_by_task: bool
    visual_requirement: str
    neutral_locator: str
    observation_questions: tuple[str, ...]
    depends_on: tuple[str, ...]
    accepted_visual_variants: tuple[str, ...]
    variant_mode: str
    scoring_rule: str
    visibility_policy: str
    status: str
    group: str
    ordinal: int
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "p_id": self.p_id,
            "scene_id": self.scene_id,
            "entity_id": self.entity_id,
            "entity_ids": list(self.entity_ids),
            "kind": self.kind,
            "dimension": self.dimension,
            "feature_id": self.feature_id,
            "source_ids": list(self.source_ids),
            "required_by_task": self.required_by_task,
            "visual_requirement": self.visual_requirement,
            "neutral_locator": self.neutral_locator,
            "observation_questions": list(self.observation_questions),
            "depends_on": list(self.depends_on),
            "accepted_visual_variants": list(self.accepted_visual_variants),
            "variant_mode": self.variant_mode,
            "scoring_rule": self.scoring_rule,
            "visibility_policy": self.visibility_policy,
            "status": self.status,
            "group": self.group,
        }

    @property
    def participants(self) -> tuple[str, ...]:
        """Entity ids relevant to relation/presence propagation."""
        if self.entity_ids:
            return self.entity_ids
        return (self.entity_id,) if self.entity_id else ()


def _parse_item(raw: Mapping[str, Any], ordinal: int) -> ChecklistItem:
    item_id = _as_text(raw.get("item_id") or raw.get("id") or raw.get("slot_id"))
    if not item_id:
        raise ChecklistError(f"item #{ordinal} has no item_id")
    p_id = _as_text(raw.get("p_id") or raw.get("P_id") or raw.get("pid"))
    if not p_id and "/" in item_id:
        candidate = item_id.split("/", 1)[0]
        if candidate.upper().startswith("P") and candidate[1:].isdigit():
            p_id = candidate.upper()
    if not p_id:
        raise ChecklistError(f"item {item_id!r} has no p_id")
    p_id = p_id.upper() if p_id.upper().startswith("P") else p_id

    kind_raw = _as_text(raw.get("kind") or raw.get("type"))
    kind = _KIND_ALIASES.get(kind_raw.strip().lower(), "")
    dimension = _as_text(raw.get("dimension") or raw.get("attribute"))
    if not kind:
        if dimension.lower() in {"presence", "relation"}:
            kind = dimension.lower()
        elif dimension:
            kind = CFF
        else:
            raise ChecklistError(f"item {item_id!r} has no kind/dimension")

    entity_id = _as_text(raw.get("entity_id"))
    entity_ids = _as_str_list(raw.get("entity_ids"))
    if kind == CFF and not entity_id and entity_ids:
        entity_id = entity_ids[0]
    if kind == RELATION and not entity_ids:
        if "," in entity_id:
            entity_ids = [part.strip() for part in entity_id.split(",") if part.strip()]
        elif entity_id:
            entity_ids = [entity_id]
    if kind in (CFF, PRESENCE) and not entity_id and entity_ids:
        entity_id = entity_ids[0]

    variant_mode = _as_text(raw.get("variant_mode") or "any_of").lower()
    if variant_mode not in _VARIANT_MODES:
        variant_mode = "any_of"

    required = raw.get("required_by_task", raw.get("required", True))
    if isinstance(required, str):
        required = required.strip().lower() not in {"false", "0", "no", ""}

    return ChecklistItem(
        item_id=item_id,
        p_id=p_id,
        scene_id=_as_text(raw.get("scene_id") or raw.get("scene")),
        entity_id=entity_id,
        entity_ids=tuple(entity_ids),
        kind=kind,
        dimension=dimension.lower(),
        feature_id=_as_text(raw.get("feature_id")),
        source_ids=tuple(_as_str_list(raw.get("source_ids"))),
        required_by_task=bool(required),
        visual_requirement=_as_text(raw.get("visual_requirement")),
        neutral_locator=_as_text(raw.get("neutral_locator")),
        observation_questions=tuple(_as_str_list(raw.get("observation_questions"))),
        depends_on=tuple(_as_str_list(raw.get("depends_on"))),
        accepted_visual_variants=tuple(_as_str_list(raw.get("accepted_visual_variants"))),
        variant_mode=variant_mode,
        scoring_rule=_as_text(raw.get("scoring_rule")),
        visibility_policy=_as_text(raw.get("visibility_policy")),
        status=_as_text(raw.get("status") or "frozen_v1"),
        group=_as_text(raw.get("group")),
        ordinal=ordinal,
        raw=dict(raw),
    )


@dataclass
class SceneIndex:
    """Scoring view of one prompt scene (p_id)."""

    p_id: str
    scene_id: str
    item_ids: tuple[str, ...]
    entity_ids: tuple[str, ...]
    feature_items: dict[str, tuple[str, ...]]
    presence_items: dict[str, str]
    relation_items: tuple[str, ...]
    group: str = ""

    @property
    def feature_entities(self) -> tuple[str, ...]:
        return tuple(entity for entity in self.entity_ids if self.feature_items.get(entity))

    def denominator(self, entity_id: str) -> int:
        return len(self.feature_items.get(entity_id, ()))

    @property
    def n_slots(self) -> int:
        return len(self.item_ids)

    @property
    def n_cff(self) -> int:
        return sum(len(ids) for ids in self.feature_items.values())

    @property
    def n_srf(self) -> int:
        return len(self.presence_items) + len(self.relation_items)


class Checklist:
    """Frozen checklist plus pre-computed scene/entity structure."""

    def __init__(
        self,
        items: Iterable[ChecklistItem],
        *,
        source_sha256: str = "",
        items_sha256: str = "",
        meta: Mapping[str, Any] | None = None,
        warnings: Iterable[str] | None = None,
        path: str | None = None,
    ) -> None:
        self.items: tuple[ChecklistItem, ...] = tuple(items)
        self.source_sha256 = source_sha256
        self.items_sha256 = items_sha256
        self.meta: dict[str, Any] = dict(meta or {})
        self.warnings: list[str] = list(warnings or [])
        self.path = path
        self.by_id: dict[str, ChecklistItem] = {}
        self.scenes: dict[str, SceneIndex] = {}
        self._build_indexes()

    # -- construction ------------------------------------------------------
    @classmethod
    def from_payload(
        cls,
        payload: Any,
        *,
        meta: Mapping[str, Any] | None = None,
        include_non_required: bool = False,
        path: str | None = None,
    ) -> "Checklist":
        if isinstance(payload, Mapping):
            container_meta = payload.get("meta")
            meta = {**dict(container_meta or {}), **dict(meta or {})}
            items_payload = None
            for key in ("items", "slots", "checklist", "entries"):
                candidate = payload.get(key)
                if isinstance(candidate, list):
                    items_payload = candidate
                    break
            if items_payload is None and isinstance(payload.get("scenes"), list):
                items_payload = []
                for scene in payload["scenes"]:
                    if isinstance(scene, Mapping):
                        for item in scene.get("items", scene.get("slots", [])):
                            enriched = dict(item)
                            enriched.setdefault("p_id", scene.get("p_id") or scene.get("P_id"))
                            enriched.setdefault("scene_id", scene.get("scene_id"))
                            items_payload.append(enriched)
            if items_payload is None:
                raise ChecklistError("checklist container has no items list")
        elif isinstance(payload, list):
            items_payload = payload
        else:
            raise ChecklistError("checklist must be a JSON object or list")

        warnings: list[str] = []
        items: list[ChecklistItem] = []
        seen: set[str] = set()
        duplicate_count = 0
        for ordinal, raw in enumerate(items_payload):
            if not isinstance(raw, Mapping):
                raise ChecklistError(f"checklist entry #{ordinal} is not an object")
            item = _parse_item(raw, ordinal)
            if item.item_id in seen:
                duplicate_count += 1
                continue
            seen.add(item.item_id)
            if not item.required_by_task and not include_non_required:
                continue
            items.append(item)
        if duplicate_count:
            warnings.append(f"{duplicate_count} duplicate item_id entries ignored")
        if not items:
            raise ChecklistError("checklist contains no usable items")
        checklist = cls(items, meta=meta, warnings=warnings, path=path)
        checklist.items_sha256 = canonical_sha256([item.to_dict() for item in items])
        return checklist

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        include_non_required: bool = False,
        strict: bool = False,
    ) -> "Checklist":
        file_path = Path(path)
        raw_bytes = file_path.read_bytes()
        try:
            payload = json.loads(raw_bytes.decode("utf-8-sig"))
        except json.JSONDecodeError as exc:  # pragma: no cover - surfaced clearly
            raise ChecklistError(f"checklist {file_path} is not valid JSON: {exc}") from exc
        checklist = cls.from_payload(
            payload,
            include_non_required=include_non_required,
            path=str(file_path),
        )
        checklist.source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        checklist.items_sha256 = canonical_sha256([item.to_dict() for item in checklist.items])
        checklist._validate(strict=strict)
        return checklist

    @classmethod
    def from_items(
        cls,
        items: Iterable[Mapping[str, Any] | ChecklistItem],
        *,
        meta: Mapping[str, Any] | None = None,
    ) -> "Checklist":
        parsed = [
            item if isinstance(item, ChecklistItem) else _parse_item(item, ordinal)
            for ordinal, item in enumerate(items)
        ]
        checklist = cls(parsed, meta=meta)
        checklist.items_sha256 = canonical_sha256([item.to_dict() for item in parsed])
        checklist._validate(strict=False)
        return checklist

    # -- indexes -----------------------------------------------------------
    def _build_indexes(self) -> None:
        for item in self.items:
            self.by_id[item.item_id] = item
        self._validate(refresh_only=True)
        scene_order: list[str] = []
        per_scene: dict[str, list[ChecklistItem]] = {}
        for item in self.items:
            if item.p_id not in per_scene:
                per_scene[item.p_id] = []
                scene_order.append(item.p_id)
            per_scene[item.p_id].append(item)

        for p_id in scene_order:
            scene_items = per_scene[p_id]
            entity_order: list[str] = []
            entity_set: set[str] = set()
            feature_items: dict[str, list[str]] = {}
            presence_items: dict[str, str] = {}
            relation_items: list[str] = []
            scene_id = ""
            group = ""
            for item in scene_items:
                if not scene_id and item.scene_id:
                    scene_id = item.scene_id
                if not group and item.group:
                    group = item.group
                for entity in item.participants:
                    if entity not in entity_set:
                        entity_set.add(entity)
                        entity_order.append(entity)
                if item.kind == CFF:
                    feature_items.setdefault(item.entity_id, []).append(item.item_id)
                elif item.kind == PRESENCE:
                    if item.entity_id and item.entity_id not in presence_items:
                        presence_items[item.entity_id] = item.item_id
                elif item.kind == RELATION:
                    relation_items.append(item.item_id)
            self.scenes[p_id] = SceneIndex(
                p_id=p_id,
                scene_id=scene_id,
                item_ids=tuple(item.item_id for item in scene_items),
                entity_ids=tuple(entity_order),
                feature_items={entity: tuple(ids) for entity, ids in feature_items.items()},
                presence_items=dict(presence_items),
                relation_items=tuple(relation_items),
                group=group,
            )

    # -- validation --------------------------------------------------------
    def _validate(self, strict: bool = False, refresh_only: bool = False) -> None:
        if refresh_only:
            return
        warnings = list(self.warnings)
        for item in self.items:
            if not item.observation_questions:
                if item.kind == PRESENCE:
                    warnings.append(f"{item.item_id}: no observation_questions (locator fallback)")
                else:
                    warnings.append(f"{item.item_id}: no observation_questions")
            if not item.neutral_locator:
                warnings.append(f"{item.item_id}: empty neutral_locator")
            if item.kind == CFF and not item.accepted_visual_variants and not item.visual_requirement:
                warnings.append(f"{item.item_id}: no accepted_visual_variants and no visual_requirement")
            for dependency in item.depends_on:
                if dependency not in self.by_id:
                    warnings.append(f"{item.item_id}: depends_on unknown item {dependency!r}")
            if item.kind == RELATION and not item.participants:
                warnings.append(f"{item.item_id}: relation item has no participant entities")
        # de-duplicate while preserving order
        seen: set[str] = set()
        self.warnings = [w for w in warnings if not (w in seen or seen.add(w))]
        if strict and self.warnings:
            raise ChecklistError("checklist strict validation failed: " + "; ".join(self.warnings[:5]))

    # -- helpers -----------------------------------------------------------
    def item(self, item_id: str) -> ChecklistItem:
        return self.by_id[item_id]

    @property
    def p_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.scenes))

    def scene(self, p_id: str) -> SceneIndex:
        return self.scenes[p_id]

    def items_for_scene(self, p_id: str) -> tuple[ChecklistItem, ...]:
        return tuple(self.by_id[item_id] for item_id in self.scenes[p_id].item_ids)

    def cff_items_for_entity(self, p_id: str, entity_id: str) -> tuple[ChecklistItem, ...]:
        return tuple(self.by_id[item_id] for item_id in self.scenes[p_id].feature_items.get(entity_id, ()))

    def stats(self) -> dict[str, Any]:
        kind_counts = Counter(item.kind for item in self.items)
        dimension_counts = Counter(item.dimension for item in self.items if item.kind == CFF)
        f_distribution = Counter(len(ids) for ids in (scene.feature_items.values() for scene in self.scenes.values()) for ids in ids)
        # f_distribution above counts each entity's F_ie
        n_entities_with_features = sum(len(scene.feature_entities) for scene in self.scenes.values())
        return {
            "n_items": len(self.items),
            "by_kind": dict(sorted(kind_counts.items())),
            "by_dimension": dict(sorted(dimension_counts.items())),
            "n_scenes": len(self.scenes),
            "n_entities": sum(len(scene.entity_ids) for scene in self.scenes.values()),
            "n_entities_with_features": n_entities_with_features,
            "f_ie_distribution": dict(sorted(f_distribution.items())),
            "items_per_scene": round(len(self.items) / len(self.scenes), 4) if self.scenes else 0.0,
            "source_sha256": self.source_sha256,
            "items_sha256": self.items_sha256,
        }


def canonical_sha256(values: Iterable[Any]) -> str:
    blob = json.dumps(list(values), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_checklist(path: str | Path, *, include_non_required: bool = False, strict: bool = False) -> Checklist:
    return Checklist.load(path, include_non_required=include_non_required, strict=strict)
