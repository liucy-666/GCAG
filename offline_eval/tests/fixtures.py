"""Hermetic test fixtures for the offline_eval package.

Two tiny synthetic scenes (P0001, P0002) with a frozen-style checklist, a set of
PNG images and an ``images_manifest.jsonl`` in the interface agreed with the arm
pipeline.  Everything is generated under a ``tempfile.TemporaryDirectory``; the
tests never touch the network or the real experiment data.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

try:  # PIL is available in the experiment environment; keep a clear skip if not.
    from PIL import Image

    HAVE_PIL = True
except Exception:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    HAVE_PIL = False


SCENE_SPECS: list[dict[str, Any]] = [
    {
        "p_id": "P0001",
        "scene_id": "scene_p0001",
        "group": "pilot240",
        "entities": [
            {
                "id": "Baju",
                "name": "red Baju",
                "color": ["red"],
                "material": ["silk", "cotton"],
                "variant_mode": "any_of",
            },
            {
                "id": "Sarong",
                "name": "blue Sarong",
                "color": ["blue", "white"],
                "material": ["silk"],
                "variant_mode": "all_of",
            },
        ],
        "relation": ("Baju", "Sarong"),
    },
    {
        "p_id": "P0002",
        "scene_id": "scene_p0002",
        "group": "lsda301",
        "entities": [
            {
                "id": "Kebaya",
                "name": "green Kebaya",
                "color": ["green"],
                "material": ["batik", "cotton"],
                "variant_mode": "any_of",
            }
        ],
        "relation": None,
    },
]


def _png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (16, 16)) -> bytes:
    if not HAVE_PIL:  # pragma: no cover
        raise RuntimeError("Pillow is required to generate fixture PNGs")
    import io

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _write_image(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def build_checklist_payload(*, include_non_required: bool = False) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for scene in SCENE_SPECS:
        p_id = scene["p_id"]
        for entity in scene["entities"]:
            entity_id = entity["id"]
            presence_id = f"{p_id}/{entity_id}/presence/0"
            items.append(
                {
                    "item_id": presence_id,
                    "p_id": p_id,
                    "scene_id": scene["scene_id"],
                    "entity_id": entity_id,
                    "kind": "presence",
                    "dimension": "presence",
                    "feature_id": f"presence_{p_id}_{entity_id}",
                    "source_ids": [f"q_presence_{p_id}"],
                    "required_by_task": True,
                    "visual_requirement": f"The {entity['name']} is clearly visible in the image.",
                    "neutral_locator": f"the {entity['name']} worn by the person",
                    "observation_questions": [f"Is a {entity['name']} visible?"],
                    "depends_on": [],
                    "accepted_visual_variants": ["present"],
                    "variant_mode": "any_of",
                    "scoring_rule": "presence_rule",
                    "visibility_policy": "unresolved_if_low",
                    "status": "frozen_v1",
                    "group": scene["group"],
                }
            )
            for dimension, values in (
                ("color", entity["color"]),
                ("material", entity["material"]),
            ):
                feature_id = f"q_{dimension}_{p_id}_{entity_id}"
                items.append(
                    {
                        "item_id": f"{p_id}/{entity_id}/{dimension}/0",
                        "p_id": p_id,
                        "scene_id": scene["scene_id"],
                        "entity_id": entity_id,
                        "kind": "cultural_feature",
                        "dimension": dimension,
                        "feature_id": feature_id,
                        "source_ids": [feature_id],
                        "required_by_task": True,
                        "visual_requirement": f"The {entity['name']} has the expected {dimension}.",
                        "neutral_locator": f"the {entity['name']} worn by the person",
                        "observation_questions": [f"What {dimension} is the {entity['name']}?"],
                        "depends_on": [presence_id],
                        "accepted_visual_variants": list(values),
                        "variant_mode": entity["variant_mode"],
                        "scoring_rule": "variant_match",
                        "visibility_policy": "unresolved_if_low",
                        "status": "frozen_v1",
                        "group": scene["group"],
                    }
                )
        relation = scene["relation"]
        if relation:
            left, right = relation
            items.append(
                {
                    "item_id": f"{p_id}/{left}+{right}/relation/0",
                    "p_id": p_id,
                    "scene_id": scene["scene_id"],
                    "entity_id": "",
                    "entity_ids": [left, right],
                    "kind": "relation",
                    "dimension": "relation",
                    "feature_id": f"q_relation_{p_id}",
                    "source_ids": [f"q_relation_{p_id}"],
                    "required_by_task": True,
                    "visual_requirement": f"The {left} is worn together with the {right}.",
                    "neutral_locator": f"the person wearing the {left} and the {right}",
                    "observation_questions": [f"Are the {left} and the {right} worn together?"],
                    "depends_on": [f"{p_id}/{left}/presence/0", f"{p_id}/{right}/presence/0"],
                    "accepted_visual_variants": ["present"],
                    "variant_mode": "any_of",
                    "scoring_rule": "relation_rule",
                    "visibility_policy": "unresolved_if_low",
                    "status": "frozen_v1",
                    "group": scene["group"],
                }
            )
    if include_non_required:
        items.append(
            {
                "item_id": "P0001/Baju/optional/0",
                "p_id": "P0001",
                "scene_id": "scene_p0001",
                "entity_id": "Baju",
                "kind": "cultural_feature",
                "dimension": "color",
                "feature_id": "q_optional",
                "visual_requirement": "",
                "required_by_task": False,
                "status": "frozen_v1",
            }
        )
    return {
        "meta": {
            "protocol": "gcag-offline-v1-k1",
            "status": "frozen_v1",
            "n_items": len([item for item in items if item.get("required_by_task", True)]),
            "fixture": True,
        },
        "items": items,
    }


def _image_specs(scene: dict[str, Any]) -> list[tuple[str, str, tuple[int, int, int], str]]:
    """(variant, role, colour, shared?) rows for one scene.

    The five graded arms besides baseline share one image byte stream on purpose,
    so cache/key sharing across methods is exercised deterministically.
    """

    p_id = scene["p_id"]
    if p_id == "P0001":
        return [
            ("x0", "selected", (120, 120, 120), "baseline"),
            ("x0", "selected", (200, 40, 40), "full"),
            ("candidate_a", "selected", (200, 40, 40), "full_select"),
            ("rewritten", "selected", (200, 40, 40), "generic_rewrite"),
            ("x0", "selected", (200, 40, 40), "culture_trip"),
            ("selected", "selected", (30, 120, 220), "lsda_gca"),
            ("draft", "draft", (40, 160, 60), "lsda_gca_draft"),
            ("repair", "repair", (60, 60, 200), "lsda_gca_repair"),
            ("x0", "selected", (200, 40, 40), "sld_adapter"),
        ]
    return [
        ("x0", "selected", (130, 130, 130), "baseline"),
        ("x0", "selected", (40, 180, 90), "full"),
        ("candidate_b", "selected", (40, 180, 90), "full_select"),
        ("rewritten", "selected", (40, 180, 90), "generic_rewrite"),
        ("x0", "selected", (40, 180, 90), "culture_trip"),
        ("selected", "selected", (220, 180, 40), "lsda_gca"),
        ("draft", "draft", (30, 90, 200), "lsda_gca_draft"),
        ("repair", "repair", (200, 60, 200), "lsda_gca_repair"),
        ("x0", "selected", (40, 180, 90), "sld_adapter"),
    ]


ARM_ORDER = ("baseline", "full", "full_select", "generic_rewrite", "culture_trip", "lsda_gca", "sld_adapter")


def build_study(tmpdir: str | Path, *, checklist_name: str = "checklist.json") -> dict[str, Any]:
    """Create images, manifest and checklist under ``tmpdir``; return their paths."""
    root = Path(tmpdir)
    images_dir = root / "images"
    root.mkdir(parents=True, exist_ok=True)

    payload = build_checklist_payload()
    checklist_path = root / checklist_name
    checklist_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    for scene in SCENE_SPECS:
        p_id = scene["p_id"]
        seen: set[str] = set()
        for variant, role, colour, tag in _image_specs(scene):
            if tag in {"lsda_gca_draft", "lsda_gca_repair"}:
                arm = "lsda_gca"
            elif tag.startswith("lsda_gca"):
                arm = "lsda_gca"
            elif tag == "baseline":
                arm = "baseline"
            else:
                arm = tag
            filename = f"{p_id}_{tag}_{variant}.png"
            path = images_dir / filename
            sha = _write_image(path, _png_bytes(colour))
            if tag in {"full", "full_select", "generic_rewrite", "culture_trip", "sld_adapter"}:
                assert sha == hashlib.sha256(_png_bytes(colour)).hexdigest()
            seen.add(arm)
            row_arm = arm if arm != "lsda_gca" or tag == "lsda_gca" else "lsda_gca"
            rows.append(
                {
                    "P_id": p_id,
                    "p_id": p_id,
                    "scene_id": scene["scene_id"],
                    "group": scene["group"],
                    "arm": row_arm,
                    "variant": variant,
                    "role": role,
                    "path": str(path),
                    "sha256": sha,
                    "size": [16, 16],
                    "seed": 0,
                    "status": "ok",
                    "host": "main",
                }
            )
    manifest_path = root / "images_manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    return {
        "root": root,
        "checklist": checklist_path,
        "manifest": manifest_path,
        "images": images_dir,
        "rows": rows,
        "p_ids": [scene["p_id"] for scene in SCENE_SPECS],
        "groups": {scene["p_id"]: scene["group"] for scene in SCENE_SPECS},
    }


def scenario_manifest(tmpdir: str | Path, scenario: str) -> Path:
    """Write one of a few manifest variations used to test selection errors."""
    base = build_study(tmpdir)
    rows = base["rows"]
    if scenario == "missing_selected":
        # Remove the GCAG selected row for P0002 -> aggregate/filter must report it.
        rows = [
            row
            for row in rows
            if not (row["P_id"] == "P0002" and row["arm"] == "lsda_gca" and row["role"] == "selected")
        ]
    elif scenario == "manifest_host_shuyou":
        rows = [dict(row, host="shuyou") for row in rows]
    elif scenario == "status_failed":
        rows = [dict(row, status="failed") if row["arm"] == "baseline" else row for row in rows]
    manifest_path = base["root"] / f"images_manifest_{scenario}.jsonl"
    manifest_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return manifest_path
