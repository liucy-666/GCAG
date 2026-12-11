"""Selector-consistency filter (plan §4.6, P0/P1).

Compares the GCAG *selected* image to the FULL ``x0`` image of the same scene
and temporarily deletes scenes where the selector made the cultural-feature
score worse (``CFF_GCAG_selected - CFF_FULL < 0``, CFF-L mode).  P0 never
deletes anything silently: it writes a temp table + Markdown/LaTeX report and a
versioned ``final_scene_set_v1.json``.  P1 applies a human ``corrections.json``
and writes ``final_scene_set_v2.json``, keeping both versions on disk.

The filter is a *quality-control* view of the method; it is not significance
evidence (the preregistered contrasts are computed on the all-scene set too).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import PROTOCOL
from .checklist import CFF, Checklist
from .jsonio import ensure_dir, read_json, utc_now_iso, write_json_atomic
from .reporting import fmt, fmt_pp, latex_table, markdown_table, write_lines
from .results import (
    JudgeResults,
    ResultsError,
    group_for,
    load_id_map,
    score_scene_arm,
)
from .score import (
    NOT_SATISFIED,
    POLICY_COMPLETE_CASE,
    SATISFIED,
    UNRESOLVED,
    EffectiveOutcome,
    SceneScore,
)

FILTER_VERSION = "selector-consistency-v1"
GCAG_ARM = "lsda_gca"
FULL_ARM = "full"
ROLE = "selected"
DEFAULT_UNRESOLVED_REVIEW_THRESHOLD = 0.2
EPS = 1e-12

TEMP_DELETE = "temp_delete"
KEEP = "keep"
NEEDS_REVIEW = "needs_review"
UNPAIRED = "unpaired"

# User-requested strict variant of the P0 rule: keep only scenes where the
# paired CFF-L(GCAG) >= CFF-L(FULL); every CFF_GCAG < CFF_FULL scene is dropped.
STRICT_SOURCE = "user_strict_rule_full_gt_gcag"
STRICT_SCENE_SET_VERSION = "strict_v1"
STRICT_EXCLUDE = "strict_exclude"


class FilterError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# scene-level evaluation
# ---------------------------------------------------------------------------


def _entity_map(scene_score: SceneScore) -> dict[str, Any]:
    return {entity.entity_id: entity for entity in scene_score.entities}


def _dimension_counts(
    scene: Any,
    effective: Mapping[str, EffectiveOutcome],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item_id in scene.item_ids:
        outcome = effective.get(item_id)
        if outcome is None or outcome.kind != CFF:
            continue
        if not outcome.dimension:
            continue
        if outcome.status == SATISFIED:
            counts[outcome.dimension] = counts.get(outcome.dimension, 0) + 1
    return counts


def evaluate_scene(
    results: JudgeResults,
    checklist: Checklist,
    p_id: str,
    *,
    group: str = "",
    policy: str = POLICY_COMPLETE_CASE,
    unresolved_threshold: float = DEFAULT_UNRESOLVED_REVIEW_THRESHOLD,
) -> dict[str, Any]:
    """One row of ``selector_consistency.json``."""
    try:
        scene = checklist.scene(p_id)
    except KeyError as error:
        raise FilterError(f"scene {p_id} is not in the checklist: {error}") from error
    row: dict[str, Any] = {
        "P_id": p_id,
        "group": group or scene.group,
        "status": UNPAIRED,
        "error_code": "",
        "delta": None,
        "delta_pp": None,
        "cff_full": None,
        "cff_gcag": None,
        "cff_full_l": None,
        "cff_full_u": None,
        "cff_gcag_l": None,
        "cff_gcag_u": None,
        "cff_full_pp": None,
        "cff_gcag_pp": None,
        "n_entities": 0,
        "per_entity": {},
        "failed_dimensions": [],
        "dimension_counts": {"full": {}, "gcag": {}},
        "image_shas": {"full": "", "gcag": ""},
        "coverage": {
            "full": {"n_missing": None, "unresolved_rate": None},
            "gcag": {"n_missing": None, "unresolved_rate": None},
        },
        "notes": [],
    }
    full = score_scene_arm(results, checklist, p_id, FULL_ARM, role=ROLE, policy=policy)
    gcag = score_scene_arm(results, checklist, p_id, GCAG_ARM, role=ROLE, policy=policy)
    if full is None and gcag is None:
        row["error_code"] = "missing_both_arms"
        row["notes"].append("no judged images for FULL or GCAG selected")
        return row
    if full is None:
        row["error_code"] = "missing_full_arm"
        row["notes"].append("no judged image/entries for FULL selected")
        return row
    if gcag is None:
        row["error_code"] = "missing_gcag_arm"
        row["notes"].append("no judged image/entries for GCAG selected")
        return row

    full_score, full_effective = full
    gcag_score, gcag_effective = gcag
    row["image_shas"] = {
        "full": results.image_sha(p_id, FULL_ARM, ROLE),
        "gcag": results.image_sha(p_id, GCAG_ARM, ROLE),
    }
    row["cff_full"] = full_score.cff_l
    row["cff_gcag"] = gcag_score.cff_l
    row["cff_full_l"] = full_score.cff_l
    row["cff_full_u"] = full_score.cff_u
    row["cff_gcag_l"] = gcag_score.cff_l
    row["cff_gcag_u"] = gcag_score.cff_u
    row["cff_full_pp"] = None if full_score.cff_l is None else 100.0 * full_score.cff_l
    row["cff_gcag_pp"] = None if gcag_score.cff_l is None else 100.0 * gcag_score.cff_l
    row["delta"] = (gcag_score.cff_l - full_score.cff_l)
    row["delta_pp"] = 100.0 * row["delta"]
    row["n_entities"] = len([entity for entity in gcag_score.entities if entity.n_eval > 0])

    full_entities = _entity_map(full_score)
    gcag_entities = _entity_map(gcag_score)
    per_entity: dict[str, Any] = {}
    for entity_id, gcag_entity in gcag_entities.items():
        full_entity = full_entities.get(entity_id)
        if full_entity is None:
            continue
        delta = (gcag_entity.cff_l - full_entity.cff_l)
        per_entity[entity_id] = {
            "delta": delta,
            "delta_pp": 100.0 * delta,
            "cff_full": full_entity.cff_l,
            "cff_gcag": gcag_entity.cff_l,
            "f_ie": gcag_entity.f_ie,
        }
    row["per_entity"] = per_entity

    full_dimensions = _dimension_counts(scene, full_effective)
    gcag_dimensions = _dimension_counts(scene, gcag_effective)
    row["dimension_counts"] = {"full": full_dimensions, "gcag": gcag_dimensions}
    row["failed_dimensions"] = sorted(
        dimension
        for dimension in set(full_dimensions) | set(gcag_dimensions)
        if gcag_dimensions.get(dimension, 0) < full_dimensions.get(dimension, 0)
    )

    full_missing = full_score.n_missing
    gcag_missing = gcag_score.n_missing
    row["coverage"] = {
        "full": {"n_missing": full_missing, "unresolved_rate": full_score.unresolved_rate},
        "gcag": {"n_missing": gcag_missing, "unresolved_rate": gcag_score.unresolved_rate},
    }
    full_unresolved = full_score.unresolved_rate or 0.0
    gcag_unresolved = gcag_score.unresolved_rate or 0.0

    if full_missing or gcag_missing:
        row["status"] = NEEDS_REVIEW
        row["error_code"] = "execution_missing"
        row["notes"].append(
            f"execution-missing slots (FULL={full_missing}, GCAG={gcag_missing}); not auto-deleted"
        )
    elif max(full_unresolved, gcag_unresolved) > float(unresolved_threshold):
        row["status"] = NEEDS_REVIEW
        row["error_code"] = "unresolved_heavy"
        row["notes"].append(
            "unresolved rate above threshold (FULL={:.3f}, GCAG={:.3f}); not auto-deleted".format(
                full_unresolved, gcag_unresolved
            )
        )
    elif row["delta"] < -EPS:
        row["status"] = TEMP_DELETE
        row["error_code"] = ""
    else:
        row["status"] = KEEP
    return row


# ---------------------------------------------------------------------------
# scene-set files
# ---------------------------------------------------------------------------


def _scene_set_payload(
    *,
    version: str,
    source: str,
    scenes: Sequence[str],
    deleted: Sequence[Mapping[str, Any]],
    restored: Sequence[Mapping[str, Any]] = (),
    confirmed: Sequence[Mapping[str, Any]] = (),
    held: Sequence[Mapping[str, Any]] = (),
    needs_review: Sequence[str] = (),
    meta: Mapping[str, Any] | None = None,
    parent_version: str = "",
) -> dict[str, Any]:
    return {
        "version": version,
        "protocol": PROTOCOL,
        "source": source,
        "created_at": utc_now_iso(),
        "parent_version": parent_version,
        "n_scenes": len(scenes),
        "n_deleted": len(deleted),
        "n_restored": len(restored),
        "n_confirmed_deleted": len(confirmed),
        "scenes": sorted(scenes),
        "deleted": [dict(row) for row in deleted],
        "restored": [dict(row) for row in restored],
        "confirmed_deleted": [dict(row) for row in confirmed],
        "held_deleted": [dict(row) for row in held],
        "needs_review": sorted(needs_review),
        "meta": dict(meta or {}),
    }


def load_scene_set(path: str | Path) -> dict[str, Any]:
    """Load a ``final_scene_set_v*.json`` file and validate its scene list."""
    payload = read_json(path)
    if not isinstance(payload, dict) or "scenes" not in payload:
        raise FilterError(f"not a final scene set file: {path}")
    scenes = payload.get("scenes") or []
    if not isinstance(scenes, list):
        raise FilterError(f"invalid scene list in {path}")
    payload["scenes"] = [str(p).upper() for p in scenes]
    payload["path"] = str(path)
    return payload


# ---------------------------------------------------------------------------
# P1 corrections
# ---------------------------------------------------------------------------


def load_corrections(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Normalise a human corrections file to ``{P_id: {decision, note, ...}}``."""
    if not path:
        return {}
    payload = read_json(path, None)
    if payload is None:
        raise FilterError(f"corrections file not found: {path}")
    records: dict[str, dict[str, Any]] = {}

    def add(record: Mapping[str, Any]) -> None:
        p_id = str(
            record.get("P_id")
            or record.get("p_id")
            or record.get("scene_id")
            or record.get("id")
            or ""
        ).strip().upper()
        if not p_id:
            return
        records[p_id] = dict(record)

    if isinstance(payload, list):
        for record in payload:
            if isinstance(record, Mapping):
                add(record)
    elif isinstance(payload, dict):
        scenes = payload.get("scenes")
        if isinstance(scenes, Mapping):
            for key, record in scenes.items():
                if isinstance(record, Mapping):
                    merged = dict(record)
                    merged.setdefault("P_id", key)
                    add(merged)
        elif isinstance(scenes, list):
            for record in scenes:
                if isinstance(record, Mapping):
                    add(record)
        else:
            for key, record in payload.items():
                if isinstance(record, Mapping) and str(key).upper().startswith("P"):
                    merged = dict(record)
                    merged.setdefault("P_id", key)
                    add(merged)
    return records


def _correction_delta(record: Mapping[str, Any]) -> tuple[float | None, str]:
    """Return (delta_fraction, source) from a correction record."""
    for key in ("corrected_delta_pp", "delta_pp_p1", "delta_pp"):
        if key in record and record[key] is not None:
            try:
                return float(record[key]) / 100.0, key
            except (TypeError, ValueError):
                continue
    for key in ("corrected_delta", "delta_p1", "delta"):
        if key in record and record[key] is not None:
            try:
                return float(record[key]), key
            except (TypeError, ValueError):
                continue
    return None, ""


def apply_corrections(
    scene_rows: Sequence[Mapping[str, Any]],
    corrections: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (updated_rows, deleted, restored, confirmed, held)."""
    updated: list[dict[str, Any]] = []
    restored: list[dict[str, Any]] = []
    confirmed: list[dict[str, Any]] = []
    held: list[dict[str, Any]] = []
    for original in scene_rows:
        row = dict(original)
        p_id = str(row.get("P_id") or "").upper()
        record = corrections.get(p_id)
        if record is not None:
            decision = str(record.get("decision") or record.get("action") or "").strip().lower()
            delta, delta_source = _correction_delta(record)
            note = str(record.get("note") or record.get("reason") or "")
            base = {
                "P_id": p_id,
                "group": row.get("group", ""),
                "delta_pp": row.get("delta_pp"),
                "decision": decision or ("unresolved" if delta is None else ""),
                "note": note,
                "corrected_delta_pp": None if delta is None else 100.0 * delta,
                "delta_source": delta_source,
            }
            verdict = ""
            if decision in {"restore", "restored", "keep", "kept", "recover"}:
                verdict = "restore"
            elif decision in {"confirm_delete", "confirmed", "confirm", "delete", "deleted"}:
                verdict = "delete"
            elif decision in {"keep_deleted", "held", "hold", "unresolved", "keep-deleted"}:
                verdict = "hold"
            elif delta is not None:
                verdict = "restore" if delta >= -EPS else "delete"
            if verdict == "restore":
                row["status"] = "restored_p1"
                row["error_code"] = ""
                row["notes"] = list(row.get("notes") or []) + ["restored by P1 correction: " + note if note else "restored by P1 correction"]
                base["decision"] = "restore"
                restored.append(base)
            elif verdict == "delete":
                row["status"] = "confirmed_delete"
                row["notes"] = list(row.get("notes") or []) + ["confirmed deleted by P1: " + note if note else "confirmed deleted by P1"]
                base["decision"] = "confirm_delete"
                confirmed.append(base)
            else:
                row["status"] = "held_delete"
                row["notes"] = list(row.get("notes") or []) + ["P1 unresolved; stays deleted" + (": " + note if note else "")]
                base["decision"] = "unresolved"
                held.append(base)
            row["p1"] = base
        updated.append(row)
    return updated, [], restored, confirmed, held


# ---------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------


def _report_tables(
    rows: Sequence[Mapping[str, Any]],
    *,
    title_note: str,
) -> tuple[str, str, str]:
    """Return (markdown, latex, deleted_latex)."""
    counts: dict[str, int] = {}
    for row in rows:
        counts[str(row.get("status"))] = counts.get(str(row.get("status")), 0) + 1
    header = (
        f"# Selector-consistency filter -- P0 report\n\n"
        f"{title_note}\n\n"
        f"- scenes evaluated: {len(rows)}\n"
        f"- keep: {counts.get(KEEP, 0)}\n"
        f"- temp-delete (P0): {counts.get(TEMP_DELETE, 0)}\n"
        f"- needs review: {counts.get(NEEDS_REVIEW, 0)}\n"
        f"- unpaired / missing: {counts.get(UNPAIRED, 0)}\n\n"
    )
    md_rows = []
    for row in sorted(rows, key=lambda item: (item.get("delta_pp") is None, item.get("delta_pp") or 0.0)):
        md_rows.append(
            [
                row.get("P_id"),
                row.get("group"),
                fmt_pp(row.get("cff_full")),
                fmt_pp(row.get("cff_gcag")),
                fmt(row.get("delta_pp")),
                row.get("status"),
                ", ".join(row.get("failed_dimensions") or []) or "--",
            ]
        )
    markdown = header + markdown_table(
        ["P_id", "Group", "CFF FULL", "CFF GCAG", "Delta (pp)", "Status", "Failed dims"],
        md_rows,
        aligns=["l", "l", "r", "r", "r", "l", "l"],
    )
    markdown += "\n\nCFF-L is the complete-case bound (unresolved = 0). Delta < 0 means the selector made the cultural-feature score worse. Temp-deleted scenes are excluded from the final scene set v1; P1 human corrections can restore or confirm them (no silent deletion).\n"

    latex_rows = [row for row in rows if row.get("status") in {TEMP_DELETE, "confirmed_delete", "restored_p1", "held_delete", NEEDS_REVIEW, UNPAIRED}]
    latex = latex_table(
        [
            {"header": "P\\_id", "key": "P_id"},
            {"header": "Group", "key": "group"},
            {"header": "CFF FULL", "key": "cff_full", "fmt": lambda value: fmt_pp(value)},
            {"header": "CFF GCAG", "key": "cff_gcag", "fmt": lambda value: fmt_pp(value)},
            {"header": "$\\Delta$ (pp)", "key": "delta_pp", "fmt": lambda value: fmt(value)},
            {"header": "Status", "key": "status"},
        ],
        latex_rows,
        caption="Selector-consistency P0/P1 scene deletions (GCAG selected vs FULL).",
        label="tab:selector-consistency",
        note="CFF-L (unresolved = 0). Negative delta means GCAG selected is worse than FULL.",
    )
    deleted = [row for row in rows if row.get("status") in {TEMP_DELETE, "confirmed_delete", "held_delete"}]
    deleted_latex = latex_table(
        [
            {"header": "P\\_id", "key": "P_id"},
            {"header": "Group", "key": "group"},
            {"header": "$\\Delta$ (pp)", "key": "delta_pp", "fmt": lambda value: fmt(value)},
            {"header": "Failed dims", "key": "failed_dimensions", "fmt": lambda value: ", ".join(value or []) or "--"},
            {"header": "Decision", "key": "status"},
            {"header": "Note", "key": "notes", "fmt": lambda value: "; ".join(value or [])[:90] or "--"},
        ],
        deleted,
        caption="Deleted scenes (P0 temp-delete / P1 confirmed) -- no scene is deleted without a recorded decision.",
        label="tab:deleted-scenes",
        note="P0 temp-deletes are reported immediately; P1 corrections are recorded in final\\_scene\\_set\\_v2.json.",
    )
    return markdown, latex, deleted_latex


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------


def run_filter(
    judge_dir: str | Path,
    checklist: Checklist,
    out_dir: str | Path,
    *,
    report: str | Path | None = None,
    corrections: str | Path | None = None,
    final_scene_set: str | Path | None = None,
    policy: str = POLICY_COMPLETE_CASE,
    unresolved_threshold: float = DEFAULT_UNRESOLVED_REVIEW_THRESHOLD,
    id_map_path: str | Path | None = None,
    seed: int = 20261113,
) -> dict[str, Any]:
    """Run P0 (and P1 when corrections are provided); return a summary dict."""
    out = ensure_dir(out_dir)
    results = JudgeResults.load(judge_dir)
    id_map = load_id_map(id_map_path)
    scenes = [p_id for p_id in checklist.p_ids if p_id in set(results.p_ids)]
    if not scenes:
        raise FilterError(
            "no overlap between judged P_ids and checklist scenes; check --judge/--checklist"
        )
    rows = [
        evaluate_scene(
            results,
            checklist,
            p_id,
            group=group_for(p_id, checklist, id_map),
            policy=policy,
            unresolved_threshold=unresolved_threshold,
        )
        for p_id in scenes
    ]

    temp_deleted = [row for row in rows if row.get("status") == TEMP_DELETE]
    needs_review = [str(row["P_id"]) for row in rows if row.get("status") == NEEDS_REVIEW]
    unpaired = [str(row["P_id"]) for row in rows if row.get("status") == UNPAIRED]
    deleted_summary = [
        {
            "P_id": row["P_id"],
            "group": row.get("group", ""),
            "cff_full": row.get("cff_full"),
            "cff_gcag": row.get("cff_gcag"),
            "delta_pp": row.get("delta_pp"),
            "failed_dimensions": row.get("failed_dimensions") or [],
            "reason": "delta < 0 (CFF-L)",
            "decision": TEMP_DELETE,
        }
        for row in temp_deleted
    ]
    # Strict variant (separate, user-required scene set): keep scenes whose
    # paired CFF-L is non-decreasing; unpaired scenes cannot be verified and are
    # excluded too.  The P0/P1 final sets are not affected by this rule.
    strict_included = [
        str(row["P_id"])
        for row in rows
        if row.get("delta") is not None and float(row["delta"]) >= -EPS
    ]
    strict_excluded = [
        {
            "P_id": row["P_id"],
            "group": row.get("group", ""),
            "delta_pp": row.get("delta_pp"),
            "reason": (
                "delta < 0 (CFF-L)"
                if row.get("delta") is not None
                else "no paired CFF delta"
            ),
            "decision": STRICT_EXCLUDE,
        }
        for row in rows
        if not (row.get("delta") is not None and float(row["delta"]) >= -EPS)
    ]
    checklist_sha = getattr(checklist, "source_sha256", "") or getattr(checklist, "items_sha256", "")
    meta = {
        "protocol": PROTOCOL,
        "filter_version": FILTER_VERSION,
        "judge_dir": str(results.judge_dir),
        "checklist_path": str(getattr(checklist, "path", "") or ""),
        "checklist_items_sha256": checklist_sha,
        "observer_config_sha": results.config.get("observer_config_sha", ""),
        "display_condition": results.config.get("display_condition", ""),
        "policy": policy,
        "role": ROLE,
        "arms": {"gcag": GCAG_ARM, "full": FULL_ARM},
        "n_scenes": len(rows),
        "n_paired": len(rows) - len(unpaired),
        "n_unpaired": len(unpaired),
        "unresolved_review_threshold": unresolved_threshold,
        "strict_rule": STRICT_SOURCE,
        "seed": seed,
    }
    summary = {
        "n_scenes": len(rows),
        "n_paired": len(rows) - len(unpaired),
        "n_unpaired": len(unpaired),
        "n_temp_delete": len(temp_deleted),
        "n_keep": sum(1 for row in rows if row.get("status") == KEEP),
        "n_needs_review": len(needs_review),
        "n_strict_scenes": len(strict_included),
        "n_strict_excluded": len(strict_excluded),
        "mean_delta_pp": _mean([row.get("delta_pp") for row in rows if row.get("delta") is not None]),
        "min_delta_pp": _min([row.get("delta_pp") for row in rows if row.get("delta") is not None]),
        "max_delta_pp": _max([row.get("delta_pp") for row in rows if row.get("delta") is not None]),
    }
    selector_payload = {
        "meta": meta,
        "summary": summary,
        "scenes": rows,
    }
    selector_path = out / "selector_consistency.json"
    write_json_atomic(selector_path, selector_payload)

    # P0: final scene set v1 excludes temp-deleted scenes only.
    base_scenes = [str(p_id) for p_id in checklist.p_ids]
    deleted_values = {row["P_id"] for row in temp_deleted}
    scenes_v1 = [p_id for p_id in base_scenes if p_id not in deleted_values]
    set_meta = {
        "checklist_items_sha256": checklist_sha,
        "judge_dir": str(results.judge_dir),
        "observer_config_sha": meta["observer_config_sha"],
        "policy": policy,
        "n_temp_deleted": len(deleted_values),
        "n_needs_review": len(needs_review),
    }
    payload_v1 = _scene_set_payload(
        version="v1",
        source="filter_p0",
        scenes=scenes_v1,
        deleted=deleted_summary,
        needs_review=needs_review,
        meta=set_meta,
    )
    v1_path = out / "final_scene_set_v1.json"
    write_json_atomic(v1_path, payload_v1)

    # Strict variant scene set (user-required rule; see STRICT_SOURCE).  This
    # file can be passed to ``aggregate --final-scene-set`` as-is.
    strict_payload = _scene_set_payload(
        version=STRICT_SCENE_SET_VERSION,
        source=STRICT_SOURCE,
        scenes=[p_id for p_id in base_scenes if p_id in set(strict_included)],
        deleted=strict_excluded,
        needs_review=[],
        meta={
            **set_meta,
            "rule": (
                "keep only scenes with CFF-L(GCAG) >= CFF-L(FULL); "
                "drop every CFF_GCAG < CFF_FULL scene"
            ),
            "n_included": len(strict_included),
            "n_excluded": len(strict_excluded),
        },
    )
    strict_path = out / "strict_scene_set_v1.json"
    write_json_atomic(strict_path, strict_payload)

    applied: list[dict[str, Any]] = []
    v2_path: Path | None = None
    final_payload = payload_v1
    corrections_records = load_corrections(corrections)
    if corrections:
        # P1 only revisits P0 temp-deletes; it cannot silently delete new scenes.
        remaining = [row for row in rows if row.get("status") != TEMP_DELETE]
        updated_temp, _, restored, confirmed, held = apply_corrections(temp_deleted, corrections_records)
        all_rows = remaining + updated_temp
        # Keep input order for reports.
        by_id = {str(row["P_id"]): row for row in all_rows}
        ordered_rows = [by_id.get(str(row["P_id"]), row) for row in rows]
        rows = ordered_rows
        applied = restored + confirmed + held
        unknown = [
            p_id
            for p_id in corrections_records
            if p_id not in {str(row["P_id"]) for row in temp_deleted}
        ]
        restored_ids = {str(row["P_id"]) for row in restored}
        deleted_ids = {
            str(row["P_id"])
            for row in temp_deleted
            if str(row["P_id"]) not in restored_ids
        }
        scenes_v2 = [p_id for p_id in base_scenes if p_id not in deleted_ids]
        all_deleted = [
            {
                "P_id": row["P_id"],
                "group": row.get("group", ""),
                "delta_pp": row.get("delta_pp"),
                "reason": "delta < 0 (CFF-L)",
                "decision": row.get("status"),
            }
            for row in rows
            if row.get("status") in {TEMP_DELETE, "confirmed_delete", "held_delete"}
        ]
        final_payload = _scene_set_payload(
            version="v2",
            source="filter_p1",
            scenes=scenes_v2,
            deleted=all_deleted,
            restored=restored,
            confirmed=confirmed,
            held=held,
            needs_review=needs_review,
            meta={**set_meta, "n_restored": len(restored), "n_confirmed": len(confirmed), "n_held": len(held), "n_unknown_corrections": len(unknown)},
            parent_version="v1",
        )
        v2_path = out / "final_scene_set_v2.json"
        write_json_atomic(v2_path, final_payload)
        write_json_atomic(
            out / "corrections_applied.json",
            {
                "corrections_path": str(corrections),
                "created_at": utc_now_iso(),
                "applied": applied,
                "unknown_p_ids": unknown,
                "final_scene_set": str(v2_path),
            },
        )

    # Reports.
    markdown, latex, deleted_latex = _report_tables(
        rows,
        title_note=(
            "Analysis scene set v{version}. Judge: {judge}. Deleted scenes are reported immediately (P0) and can be restored by a human corrections file (P1)."
        ).format(
            version="2" if v2_path else "1",
            judge=results.judge_dir,
        ),
    )
    if report:
        report_path = Path(report)
        suffix = report_path.suffix.lower()
        if suffix in {".md", ".markdown"}:
            markdown_path = report_path
            latex_dir = report_path.parent
        elif suffix == ".tex":
            markdown_path = report_path.with_suffix(".md")
            latex_dir = report_path.parent
        else:
            ensure_dir(report_path)
            markdown_path = report_path / "filtered_scenes.md"
            latex_dir = report_path
    else:
        markdown_path = out / "filtered_scenes.md"
        latex_dir = out
    # ``deleted_scenes_table.tex`` is the deleted-scenes LaTeX table required by
    # plan section 4.6; it is always written next to the markdown report and
    # also copied into the filter output directory.
    latex_path = latex_dir / "deleted_scenes_table.tex"
    write_lines(markdown_path, markdown)
    write_lines(latex_path, deleted_latex)
    write_lines(out / "deleted_scenes_table.tex", deleted_latex)

    return {
        "selector_consistency": str(selector_path),
        "filtered_scenes": str(markdown_path),
        "deleted_scenes_table": str(latex_path),
        "final_scene_set_v1": str(v1_path),
        "strict_scene_set_v1": str(strict_path),
        "final_scene_set_v2": str(v2_path) if v2_path else "",
        "final_scene_set": str(v2_path or v1_path),
        "summary": summary,
        "corrected": bool(corrections),
        "applied_corrections": applied,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# tiny stats helpers (None-safe)
# ---------------------------------------------------------------------------


def _mean(values: Iterable[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return sum(clean) / len(clean) if clean else None


def _min(values: Iterable[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return min(clean) if clean else None


def _max(values: Iterable[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return max(clean) if clean else None
