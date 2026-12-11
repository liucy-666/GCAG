"""Hermetic helpers that fabricate a judge output directory from a verdict spec.

Used by filter/aggregate tests so hand-computed expectations are possible
without any network call or mock-judge behaviour.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image

from offline_eval.cache import make_cache_key
from offline_eval.checklist import Checklist
from offline_eval.config import ObserverConfig
from offline_eval.jsonio import ensure_dir, write_json_atomic, write_jsonl_atomic
from fixtures import ARM_ORDER


def _png_bytes(colour: tuple[int, int, int], size: tuple[int, int] = (16, 16)) -> bytes:
    import io

    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="PNG")
    return buffer.getvalue()


def _colour_for(p_id: str, arm: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(f"{p_id}|{arm}".encode("utf-8")).digest()
    return (digest[0], digest[1], digest[2])


def build_fabricated_judge(
    root: str | Path,
    checklist: Checklist,
    verdict_spec: dict,
    *,
    roles: tuple[str, ...] = ("selected",),
    display_condition: str | None = None,
) -> Path:
    """Write a judge dir with one image per (p_id, arm, role) and fixed verdicts.

    ``verdict_spec`` = {p_id: {arm: {item_id: verdict | (verdict, reason),
    "__default__": verdict}}}; item verdicts are "satisfied", "not_satisfied"
    or "unresolved".  Missing arms are simply not written.
    """
    root = Path(root)
    judge = root / "judge"
    ensure_dir(judge / "entries")
    ensure_dir(judge / "images")
    config = ObserverConfig()
    display = display_condition or config.display_condition
    rows = []
    for p_id in checklist.p_ids:
        scene = checklist.scene(p_id)
        spec_by_arm = verdict_spec.get(p_id, {})
        for arm in ARM_ORDER:
            if arm not in spec_by_arm:
                continue
            spec = spec_by_arm[arm]
            data = _png_bytes(_colour_for(p_id, arm))
            sha = hashlib.sha256(data).hexdigest()
            image_rel = f"images/{p_id}_{arm}.png"
            (judge / image_rel).write_bytes(data)
            for role in roles:
                rows.append(
                    {
                        "P_id": p_id,
                        "p_id": p_id,
                        "scene_id": scene.scene_id,
                        "arm": arm,
                        "variant": "x0" if role == "selected" else role,
                        "role": role,
                        "path": str((judge / image_rel).resolve()),
                        "sha256": sha,
                        "size": len(data),
                        "group": scene.group,
                        "host": "main",
                        "status": "ok",
                        "seed": 0,
                    }
                )
            for item_id in scene.item_ids:
                verdict = spec.get(item_id, spec.get("__default__", "satisfied"))
                reason = "hand_fabricated"
                if isinstance(verdict, (tuple, list)) and len(verdict) == 2:
                    verdict, reason = verdict
                key = make_cache_key(sha, checklist.items_sha256, config.sha(), display, item_id)
                entry = {
                    "key": key,
                    "p_id": p_id,
                    "item_id": item_id,
                    "scene_id": scene.scene_id,
                    "arm": arm,
                    "image_sha": sha,
                    "display_condition": display,
                    "observer_config_sha": config.sha(),
                    "checklist_sha": checklist.items_sha256,
                    "prompt_sha256": "",
                    "raw": "{}",
                    "parsed": {"instance_state": "unique", "observation": {}, "visibility": "high"},
                    "status": "ok",
                    "model_returned": "fabricated",
                    "ts": "2026-01-01T00:00:00Z",
                    "attempts": 1,
                    "mock": False,
                    "eval": {
                        "verdict": verdict,
                        "reason": reason,
                        "normalized": {},
                        "matched_variant": None,
                        "instance_state": "unique",
                        "visibility": "high",
                        "skipped_call": False,
                    },
                }
                write_json_atomic(judge / "entries" / f"{key}.json", entry)
    write_jsonl_atomic(judge / "manifest_used.jsonl", rows)
    return judge
