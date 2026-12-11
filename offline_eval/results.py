"""Loading judge outputs and turning them into per-scene scores.

``results.py`` is the read-side counterpart of ``observer.run_judge``.  It
loads the atomic cache entries (one JSON per observation slot), maps them back
to images via ``manifest_used.jsonl``, and exposes the small set of helpers the
``score``, ``filter`` and ``aggregate`` commands share.

Nothing here imports ``lsda_gca``: judge output, checklist and manifest files
are plain JSON/JSONL paths.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .cache import MISSING_FILENAME, JudgeCache, entries_by_image_item, load_entries_any
from .checklist import Checklist, ChecklistItem, SceneIndex
from .jsonio import read_json, read_jsonl
from .manifest import ManifestRow
from .score import (
    POLICY_COMPLETE_CASE,
    EffectiveOutcome,
    ItemOutcome,
    SceneScore,
    outcomes_from_entries,
    resolve_scene,
    score_from_entries,
    score_scene,
)
from .jsonio import ensure_dir


class ResultsError(RuntimeError):
    pass


@dataclass
class ImageUse:
    """One judged image for a (P_id, arm, role)."""

    p_id: str
    arm: str
    role: str
    variant: str
    image_sha: str
    path: str = ""
    group: str = ""
    host: str = "main"
    row: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "p_id": self.p_id,
            "arm": self.arm,
            "role": self.role,
            "variant": self.variant,
            "image_sha": self.image_sha,
            "path": self.path,
            "group": self.group,
            "host": self.host,
        }


@dataclass
class JudgeResults:
    judge_dir: Path
    entries: dict[str, dict[str, Any]]
    by_image_item: dict[tuple[str, str], dict[str, Any]]
    images: dict[tuple[str, str, str], ImageUse]
    missing: list[dict[str, Any]]
    skipped: list[dict[str, Any]]
    config: dict[str, Any]

    # -- loading -----------------------------------------------------------
    @classmethod
    def load(cls, judge_dir: str | Path) -> "JudgeResults":
        root = Path(judge_dir)
        if not root.exists():
            raise ResultsError(f"judge output dir not found: {root}")
        entries = load_entries_any(root)
        if not entries:
            raise ResultsError(f"no judge cache entries under {root} (run `python -m offline_eval judge` first)")
        by_image_item = entries_by_image_item(entries)
        manifest_path = root / "manifest_used.jsonl"
        rows: list[dict[str, Any]] = read_jsonl(manifest_path) if manifest_path.exists() else []
        images: dict[tuple[str, str, str], ImageUse] = {}
        for raw in rows:
            p_id = str(raw.get("p_id") or raw.get("P_id") or "").strip().upper()
            arm = str(raw.get("arm") or "").strip().lower()
            sha = str(raw.get("sha256") or raw.get("sha") or raw.get("image_sha") or "").strip().lower()
            if not (p_id and arm and sha):
                continue
            role = str(raw.get("role") or "").strip().lower() or "selected"
            key = (p_id, arm, role)
            if key in images and images[key].image_sha == sha:
                continue
            images[key] = ImageUse(
                p_id=p_id,
                arm=arm,
                role=role,
                variant=str(raw.get("variant") or ""),
                image_sha=sha,
                path=str(raw.get("path") or ""),
                group=str(raw.get("group") or ""),
                host=str(raw.get("host") or "main"),
                row=dict(raw),
            )
        if not images:
            # Fall back to inferring one image per (P_id, arm) from the entries.
            buckets: dict[tuple[str, str], dict[str, int]] = {}
            for entry in entries.values():
                p_id = str(entry.get("p_id") or "").strip().upper()
                arm = str(entry.get("arm") or "").strip().lower()
                sha = str(entry.get("image_sha") or "").strip().lower()
                if p_id and arm and sha:
                    counts = buckets.setdefault((p_id, arm), {})
                    counts[sha] = counts.get(sha, 0) + 1
            for (p_id, arm), counts in buckets.items():
                sha = max(counts.items(), key=lambda item: item[1])[0]
                images[(p_id, arm, "selected")] = ImageUse(
                    p_id=p_id, arm=arm, role="selected", variant="", image_sha=sha
                )
        missing = read_jsonl(root / MISSING_FILENAME) if (root / MISSING_FILENAME).exists() else []
        skipped = read_jsonl(root / "skipped.jsonl") if (root / "skipped.jsonl").exists() else []
        config = read_json(root / "judge_config.json", {}) or {}
        return cls(
            judge_dir=root,
            entries=entries,
            by_image_item=by_image_item,
            images=images,
            missing=missing,
            skipped=skipped,
            config=config,
        )

    # -- lookup ------------------------------------------------------------
    def image_sha(self, p_id: str, arm: str, role: str = "selected") -> str:
        key = (str(p_id).upper(), str(arm).lower(), role)
        image = self.images.get(key)
        return image.image_sha if image else ""

    def image(self, p_id: str, arm: str, role: str = "selected") -> ImageUse | None:
        return self.images.get((str(p_id).upper(), str(arm).lower(), role))

    def entries_for_image(self, image_sha: str) -> dict[str, dict[str, Any]]:
        """item_id -> cache entry for one image."""
        out: dict[str, dict[str, Any]] = {}
        if not image_sha:
            return out
        for entry in self.entries.values():
            if entry.get("image_sha") == image_sha:
                out[str(entry.get("item_id"))] = entry
        return out

    def scene_entries(
        self,
        p_id: str,
        arm: str,
        role: str = "selected",
    ) -> dict[str, dict[str, Any]] | None:
        sha = self.image_sha(p_id, arm, role)
        if not sha:
            return None
        return self.entries_for_image(sha)

    def available(self) -> dict[tuple[str, str], list[str]]:
        """(p_id, arm) -> roles that have a judged image."""
        out: dict[tuple[str, str], list[str]] = {}
        for (p_id, arm, role) in self.images:
            out.setdefault((p_id, arm), []).append(role)
        return out

    @property
    def p_ids(self) -> list[str]:
        return sorted({str(entry.get("p_id") or "").upper() for entry in self.entries.values()} - {""})

    @property
    def arms(self) -> list[str]:
        return sorted({str(entry.get("arm") or "").lower() for entry in self.entries.values()} - {""})

    def missing_slots(self) -> list[dict[str, Any]]:
        return list(self.missing)

    def summary(self) -> dict[str, Any]:
        statuses: dict[str, int] = {}
        for entry in self.entries.values():
            status = str(entry.get("status") or "missing")
            statuses[status] = statuses.get(status, 0) + 1
        return {
            "judge_dir": str(self.judge_dir),
            "n_entries": len(self.entries),
            "n_images": len({entry.get("image_sha") for entry in self.entries.values()}),
            "n_p_ids": len(self.p_ids),
            "arms": self.arms,
            "statuses": statuses,
            "n_missing_records": len(self.missing),
            "n_skipped_records": len(self.skipped),
            "observer_config_sha": self.config.get("observer_config_sha", ""),
            "checklist_items_sha256": self.config.get("checklist_items_sha256", ""),
        }


def load_id_map(path: str | Path | None = None) -> dict[str, str]:
    """P_id -> group map from ``dataset/prompt_541/_id_map.csv`` style CSV."""
    candidates: list[Path] = []
    if path:
        candidates.append(Path(path))
    else:
        here = Path.cwd()
        candidates.extend(
            [
                here / "dataset" / "prompt_541" / "_id_map.csv",
                here / ".." / "dataset" / "prompt_541" / "_id_map.csv",
                Path("D:/Genlsda/dataset/prompt_541/_id_map.csv"),
            ]
        )
    for candidate in candidates:
        if not candidate.exists():
            continue
        mapping: dict[str, str] = {}
        with candidate.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                p_id = str(row.get("id") or row.get("P_id") or row.get("p_id") or "").strip().upper()
                group = str(row.get("group") or "").strip()
                if p_id and group:
                    mapping[p_id] = group
        if mapping:
            return mapping
    return {}


def group_for(p_id: str, checklist: Checklist | None, id_map: Mapping[str, str] | None = None) -> str:
    if checklist is not None:
        try:
            group = checklist.scene(p_id).group
        except KeyError:
            group = ""
        if group:
            return group
    if id_map:
        return id_map.get(str(p_id).upper(), "")
    return ""


def score_image(
    results: JudgeResults,
    checklist: Checklist,
    p_id: str,
    image_sha: str,
    *,
    policy: str = POLICY_COMPLETE_CASE,
) -> tuple[SceneScore, dict[str, EffectiveOutcome]]:
    """Score one already-judged image and return effective item outcomes."""
    scene = checklist.scene(p_id)
    entries = results.entries_for_image(image_sha)
    if not entries:
        raise ResultsError(f"no entries for image {image_sha} ({p_id})")
    entries_by_item = {item_id: entries.get(item_id) for item_id in scene.item_ids}
    scene_score = score_from_entries(scene, checklist.by_id, entries_by_item, policy=policy)
    outcomes = outcomes_from_entries(scene, checklist.by_id, entries_by_item)
    effective = resolve_scene(scene, checklist.by_id, outcomes)
    return scene_score, effective


def score_scene_arm(
    results: JudgeResults,
    checklist: Checklist,
    p_id: str,
    arm: str,
    *,
    role: str = "selected",
    policy: str = POLICY_COMPLETE_CASE,
) -> tuple[SceneScore, dict[str, EffectiveOutcome]] | None:
    sha = results.image_sha(p_id, arm, role)
    if not sha:
        return None
    entries = results.entries_for_image(sha)
    if not entries:
        return None
    try:
        return score_image(results, checklist, p_id, sha, policy=policy)
    except (KeyError, ResultsError):
        return None


def scene_scores(
    results: JudgeResults,
    checklist: Checklist,
    arms: Sequence[str],
    *,
    scenes: Iterable[str] | None = None,
    role: str = "selected",
    policy: str = POLICY_COMPLETE_CASE,
) -> dict[tuple[str, str], SceneScore]:
    """(p_id, arm) -> SceneScore for every scene/arm with a judged image."""
    wanted = [str(p).upper() for p in scenes] if scenes is not None else results.p_ids
    out: dict[tuple[str, str], SceneScore] = {}
    for p_id in wanted:
        for arm in arms:
            scored = score_scene_arm(results, checklist, p_id, arm, role=role, policy=policy)
            if scored is not None:
                out[(p_id, arm)] = scored[0]
    return out


def paired_scenes(
    results: JudgeResults,
    arms: Sequence[str],
    scenes: Iterable[str] | None = None,
    *,
    role: str = "selected",
    required: Sequence[str] | None = None,
) -> list[str]:
    """Scenes where every required arm has a judged image."""
    required_arms = list(required or arms)
    wanted = [str(p).upper() for p in scenes] if scenes is not None else results.p_ids
    keep: list[str] = []
    for p_id in wanted:
        if all(results.image_sha(p_id, arm, role) for arm in required_arms):
            keep.append(p_id)
    return keep


def scene_mechanics(
    results: JudgeResults,
    checklist: Checklist,
    p_id: str,
    *,
    policy: str = POLICY_COMPLETE_CASE,
) -> dict[str, Any] | None:
    """FULL x0 / GCAG draft / repair / selected scores for the mechanism table."""
    roles = {"full": ("full", "selected"), "draft": ("lsda_gca", "draft"), "repair": ("lsda_gca", "repair"), "selected": ("lsda_gca", "selected")}
    out: dict[str, Any] = {"p_id": p_id}
    effective: dict[str, dict[str, EffectiveOutcome]] = {}
    for label, (arm, role) in roles.items():
        scored = score_scene_arm(results, checklist, p_id, arm, role=role, policy=policy)
        if scored is None and role == "selected" and arm == "full":
            scored = score_scene_arm(results, checklist, p_id, "full", role="single", policy=policy)
        if scored is None:
            out[label] = None
            continue
        scene_score, eff = scored
        out[label] = scene_score
        effective[label] = eff
    if not out.get("full") or not out.get("selected"):
        return None
    out["effective"] = effective
    return out
