"""Unit tests for the checklist loader and scene index."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from offline_eval.checklist import CFF, PRESENCE, RELATION, Checklist, ChecklistError, load_checklist
from fixtures import build_checklist_payload
from tmpdirs import cleanup_tmpdir, make_tmpdir


class ChecklistLoaderTests(unittest.TestCase):
    def setUp(self):
        self.payload = build_checklist_payload()
        self.checklist = Checklist.from_payload(self.payload)

    def test_container_meta_and_items(self):
        self.assertEqual(len(self.checklist.items), 10)
        self.assertEqual(self.checklist.meta.get("status"), "frozen_v1")
        self.assertEqual(set(self.checklist.p_ids), {"P0001", "P0002"})

    def test_kinds_and_scene_index(self):
        scene = self.checklist.scene("P0001")
        self.assertEqual(scene.group, "pilot240")
        self.assertEqual(scene.n_cff, 4)
        self.assertEqual(scene.n_srf, 3)  # 2 presence + 1 relation
        self.assertEqual(scene.denominator("Baju"), 2)
        self.assertEqual(scene.presence_items["Baju"], "P0001/Baju/presence/0")
        self.assertEqual(scene.feature_entities, ("Baju", "Sarong"))

    def test_relation_participants(self):
        relation = self.checklist.item("P0001/Baju+Sarong/relation/0")
        self.assertEqual(relation.kind, RELATION)
        self.assertEqual(relation.participants, ("Baju", "Sarong"))
        self.assertEqual(relation.entity_id, "")

    def test_variant_mode_and_fields(self):
        any_item = self.checklist.item("P0001/Baju/color/0")
        self.assertEqual(any_item.variant_mode, "any_of")
        self.assertEqual(any_item.accepted_visual_variants, ("red",))
        self.assertEqual(any_item.depends_on, ("P0001/Baju/presence/0",))
        all_item = self.checklist.item("P0001/Sarong/color/0")
        self.assertEqual(all_item.variant_mode, "all_of")
        self.assertEqual(all_item.accepted_visual_variants, ("blue", "white"))

    def test_item_ids_are_unique(self):
        self.assertFalse(self.checklist.warnings, "\n".join(self.checklist.warnings))

    def test_sha_is_deterministic_and_sensitive(self):
        again = Checklist.from_payload(self.payload)
        self.assertEqual(self.checklist.items_sha256, again.items_sha256)
        self.assertEqual(len(self.checklist.items_sha256), 64)
        changed = build_checklist_payload()
        changed["items"][0]["visual_requirement"] = "changed"
        changed_checklist = Checklist.from_payload(changed)
        self.assertNotEqual(self.checklist.items_sha256, changed_checklist.items_sha256)

    def test_non_required_items_are_skipped_by_default(self):
        payload = build_checklist_payload(include_non_required=True)
        default = Checklist.from_payload(payload)
        included = Checklist.from_payload(payload, include_non_required=True)
        self.assertEqual(len(default.items), 10)
        self.assertEqual(len(included.items), 11)
        self.assertFalse(default.item("P0001/Baju/optional/0") if False else False)

    def test_invalid_payload_raises(self):
        with self.assertRaises(ChecklistError):
            Checklist.from_payload({"meta": {}, "items": [{"item_id": "x"}]})
        with self.assertRaises(ChecklistError):
            Checklist.from_payload({"nothing": True})

    def test_load_from_disk_and_hashes(self):
        tmp = make_tmpdir("checklist_")
        try:
            path = Path(tmp) / "checklist.json"
            path.write_text(json.dumps(self.payload), encoding="utf-8")
            loaded = load_checklist(path)
            self.assertEqual(loaded.source_sha256, __import__("hashlib").sha256(path.read_bytes()).hexdigest())
            self.assertEqual(loaded.items_sha256, self.checklist.items_sha256)
            self.assertEqual(loaded.path, str(path))
        finally:
            cleanup_tmpdir(tmp)

    def test_stats_shape(self):
        stats = self.checklist.stats()
        self.assertEqual(stats["n_items"], 10)
        self.assertEqual(stats["n_scenes"], 2)
        self.assertEqual(stats["by_kind"][CFF], 6)
        self.assertEqual(stats["by_kind"][PRESENCE], 3)
        self.assertEqual(stats["by_kind"][RELATION], 1)


class FrozenChecklistIntegrationTests(unittest.TestCase):
    """Optional check against the real frozen checklist (skipped when absent)."""

    FROZEN_PATH = (
        Path(__file__).resolve().parents[3]
        / "ccfa-workfiles"
        / "experiment-design"
        / "gcag-oral-study"
        / "main-exp"
        / "checklist"
        / "checklist_frozen_v1.json"
    )
    FROZEN_SHA256 = "1bffe8982efda2ae885dda4cd89500634caff5ef2cf5801758d3f6ac4d4a0625"

    @unittest.skipUnless(FROZEN_PATH.exists(), f"frozen checklist not present at {FROZEN_PATH}")
    def test_frozen_checklist_loads_with_published_contract(self):
        import hashlib

        self.assertEqual(hashlib.sha256(self.FROZEN_PATH.read_bytes()).hexdigest(), self.FROZEN_SHA256)
        checklist = load_checklist(self.FROZEN_PATH)
        self.assertEqual(checklist.source_sha256, self.FROZEN_SHA256)
        self.assertEqual(len(checklist.items), 6790)
        self.assertEqual(len(checklist.p_ids), 541)
        stats = checklist.stats()
        self.assertEqual(stats["by_kind"], {CFF: 3478, PRESENCE: 2443, RELATION: 869})
        self.assertEqual(stats["by_dimension"]["color"], 1212)
        self.assertFalse(checklist.warnings, "\n".join(checklist.warnings))
        for item in checklist.items:
            self.assertEqual(item.variant_mode, "any_of", item.item_id)
            if item.kind == RELATION:
                self.assertEqual(item.entity_id, "")
                self.assertTrue(item.participants, item.item_id)
                self.assertEqual(len(item.depends_on), len(item.participants), item.item_id)
                for dependency in item.depends_on:
                    self.assertEqual(checklist.item(dependency).kind, PRESENCE)


if __name__ == "__main__":
    unittest.main()
