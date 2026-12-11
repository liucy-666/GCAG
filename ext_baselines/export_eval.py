"""Export per-arm ``eval.jsonl`` from the frozen judge cache.

The paper aggregator (and ``ext_baselines.table_ext``) consumes the same file
layout as ``Data/Relax_Extra_Table/<arm>/eval.jsonl``::

    {"P_id", "scene_id", "arm", "image_sha256", "image_file", "prompt_sha256",
     "checklist_sha256", "observer_config_sha", "model", "k", "slots": [...]}

The judge itself never writes such a file (it writes one cache entry per image
x requirement).  This module rebuilds the per-arm view *from the cache only*:
no API call, no re-scoring, no dependence on which arm produced an image - the
cache is keyed by image sha, so identical images share entries exactly as in the
published export.

Usage
-----
    python -m ext_baselines.export_eval \
        --judge output/external_baselines/judge \
        --checklist /path/to/checklist_frozen_v1.json \
        --out-root output/external_baselines \
        --arms pag prompt_enhancer visual_prompter
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from .common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_OUT_ROOT,
    PUBLISHED_ARMS,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
    ensure_dir,
)


def _arm_dir(out_root: Path, arm: str) -> Path:
    return out_root / arm


def _load_judge_config(judge_dir: Path) -> dict:
    import json

    path = judge_dir / "judge_config.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run the judge first")
    return json.loads(path.read_text(encoding="utf-8"))


def export_arm(
    arm: str,
    *,
    out_root: Path,
    judge_dir: Path,
    checklist,
    entries: dict[tuple[str, str], dict],
    judge_config: dict,
    strict: bool = True,
) -> dict:
    """Rebuild ``<out_root>/<arm>/eval.jsonl`` and return coverage statistics."""
    arm_dir = _arm_dir(out_root, arm)
    manifest_path = arm_dir / "images_manifest.jsonl"
    prompt_path = arm_dir / "prompt.jsonl"
    if not manifest_path.is_file():
        raise SystemExit(f"missing {manifest_path}; run the arm first")
    manifest = {row["p_id"]: row for row in read_jsonl(manifest_path)}
    prompts = {row["P_id"]: row for row in read_jsonl(prompt_path)}

    checklist_sha = str(judge_config.get("checklist_sha256") or "")
    observer_sha = str(judge_config.get("observer_config_sha") or "")
    model = str(judge_config.get("model") or "")
    display_condition = str(judge_config.get("display_condition") or "")

    rows: list[dict] = []
    stats = Counter()
    missing_scenes: list[str] = []
    for p_id in sorted(prompts):
        prompt_row = prompts[p_id]
        manifest_row = manifest.get(p_id)
        if manifest_row is None:
            missing_scenes.append(p_id)
            stats["scene_without_image"] += 1
            continue
        image_sha = str(manifest_row.get("sha256") or "")
        image_path = Path(str(manifest_row.get("path") or ""))
        if not image_sha and image_path.is_file():
            image_sha = sha256_file(image_path)
        slots: list[dict] = []
        for item in checklist.items_for_scene(p_id):
            item_id = item.item_id
            entry = entries.get((image_sha, item_id))
            if entry is None:
                # The published export never contains "missing" slots: the judge skips
                # downstream requirements of an explicitly absent instance (sampler
                # config ``skip_absent_downstream: true``) and the exporter drops those
                # rows instead of scoring them 0.  Mirror that behaviour exactly.
                stats["slot_dropped"] += 1
                stats[f"dropped_{item.kind}"] += 1
                continue
            evaluation = entry.get("eval") or {}
            status = str(entry.get("status") or "")
            verdict = str(evaluation.get("verdict") or ("missing" if status == "missing" else "unresolved"))
            stats[f"status_{status or 'unknown'}"] += 1
            stats[f"verdict_{verdict}"] += 1
            slots.append(
                {
                    "item_id": item_id,
                    "kind": item.kind,
                    "dimension": getattr(item, "dimension", "") or "",
                    "entity_id": getattr(item, "entity_id", "") or "",
                    "status": status,
                    "verdict": verdict,
                    "reason": str(evaluation.get("reason") or ""),
                    "instance_state": str(evaluation.get("instance_state") or ""),
                    "visibility": str(evaluation.get("visibility") or ""),
                    "matched_variant": evaluation.get("matched_variant"),
                    "observation": evaluation.get("normalized") or {},
                }
            )
        if not slots:
            raise SystemExit(f"{arm}/{p_id}: every checklist item was dropped; judge cache incomplete")
        row = {
            "P_id": p_id,
            "scene_id": prompt_row.get("scene_id", ""),
            "arm": arm,
            "image_sha256": image_sha,
            "image_file": f"images/{p_id}.png",
            "prompt_sha256": prompt_row.get("prompt_sha256", ""),
            "checklist_sha256": checklist_sha,
            "observer_config_sha": observer_sha,
            "model": model,
            "display_condition": display_condition,
            "k": 1,
            "slots": slots,
        }
        rows.append(row)
        stats["scenes"] += 1
        stats["slots"] += len(slots)

    if strict and missing_scenes:
        raise SystemExit(
            f"{arm}: {len(missing_scenes)} scene(s) have no image in {manifest_path} "
            f"(first: {missing_scenes[:5]}). Rerun the arm or pass --allow-partial."
        )

    target = arm_dir / "eval.jsonl"
    write_jsonl(target, rows)
    summary = {
        "arm": arm,
        "eval_jsonl": str(target),
        "n_scenes": stats["scenes"],
        "n_slots": stats["slots"],
        "slot_missing": stats["slot_missing"],
        "slot_dropped": stats["slot_dropped"],
        "dropped_presence": stats["dropped_presence"],
        "dropped_cultural_feature": stats["dropped_cultural_feature"],
        "dropped_relation": stats["dropped_relation"],
        "status_ok": stats["status_ok"],
        "status_unresolved": stats["status_unresolved"],
        "status_missing": stats["status_missing"],
        "verdict_satisfied": stats["verdict_satisfied"],
        "verdict_not_satisfied": stats["verdict_not_satisfied"],
        "verdict_unresolved": stats["verdict_unresolved"],
        "judge_dir": str(judge_dir),
        "checklist_sha256": checklist_sha,
        "observer_config_sha": observer_sha,
    }
    write_json(arm_dir / "eval_stats.json", summary)
    print(
        f"[export_eval] {arm}: scenes={stats['scenes']} slots={stats['slots']} "
        f"dropped={stats['slot_dropped']} missing={stats['slot_missing']} -> {target}",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export per-arm eval.jsonl from judge cache")
    parser.add_argument("--judge", required=True, help="judge output dir (contains entries/)")
    parser.add_argument("--checklist", required=True, help="frozen checklist json")
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument(
        "--arms",
        nargs="*",
        default=["pag", "prompt_enhancer", "visual_prompter"],
        help="arms to export",
    )
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="unused, CLI parity")
    args = parser.parse_args(argv)

    _ensure_path()
    from offline_eval.cache import entries_by_image_item, load_entries_any
    from offline_eval.checklist import load_checklist

    judge_dir = Path(args.judge).resolve()
    out_root = Path(args.out_root).resolve()
    ensure_dir(out_root)
    entries = entries_by_image_item(load_entries_any(judge_dir))
    if not entries:
        raise SystemExit(f"no cache entries under {judge_dir / 'entries'}")
    checklist = load_checklist(args.checklist)
    judge_config = _load_judge_config(judge_dir)
    print(f"[export_eval] cache entries: {len(entries)}", flush=True)
    for arm in args.arms:
        if arm not in ("pag", "prompt_enhancer", "visual_prompter") and arm not in PUBLISHED_ARMS:
            raise SystemExit(f"unknown arm {arm}")
        export_arm(
            arm,
            out_root=out_root,
            judge_dir=judge_dir,
            checklist=checklist,
            entries=entries,
            judge_config=judge_config,
            strict=not args.allow_partial,
        )
    return 0


def _ensure_path() -> None:
    repo = Path(__file__).resolve().parents[1]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


if __name__ == "__main__":
    raise SystemExit(main())
