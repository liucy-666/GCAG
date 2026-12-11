"""Hand-computed selector-consistency filter tests (P0/P1, no network)."""

from __future__ import annotations

import unittest
from pathlib import Path

from offline_eval.checklist import Checklist
from offline_eval.filter import (
    KEEP,
    NEEDS_REVIEW,
    TEMP_DELETE,
    apply_corrections,
    evaluate_scene,
    load_corrections,
    run_filter,
)
from offline_eval.jsonio import read_json, write_json_atomic
from offline_eval.results import JudgeResults
from fabricated import build_fabricated_judge
from fixtures import build_checklist_payload
from tmpdirs import cleanup_tmpdir, make_tmpdir


def _spec_satisfied(checklist: Checklist, *, gcag_negative: set[str]) -> dict:
    """Every arm satisfied except GCAG on ``gcag_negative`` scenes."""
    spec: dict = {}
    for p_id in checklist.p_ids:
        items = list(checklist.scene(p_id).item_ids)
        spec[p_id] = {
            "full": {item_id: "satisfied" for item_id in items},
            "lsda_gca": {
                item_id: ("not_satisfied" if p_id in gcag_negative else "satisfied")
                for item_id in items
            },
        }
    return spec


class SelectorConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmpdir("filter_")
        self.checklist = Checklist.from_payload(build_checklist_payload())
        self.judge = build_fabricated_judge(
            self.tmp / "study",
            self.checklist,
            _spec_satisfied(self.checklist, gcag_negative={"P0001"}),
        )

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def test_negative_delta_is_temp_deleted_positive_delta_is_kept(self):
        out = self.tmp / "filter"
        summary = run_filter(self.judge, self.checklist, out)

        self.assertEqual(summary["summary"]["n_temp_delete"], 1)
        self.assertEqual(summary["summary"]["n_keep"], 1)
        self.assertEqual(summary["summary"]["n_needs_review"], 0)
        self.assertEqual(summary["summary"]["n_paired"], 2)
        rows = {row["P_id"]: row for row in summary["rows"]}
        self.assertEqual(rows["P0001"]["status"], TEMP_DELETE)
        self.assertAlmostEqual(rows["P0001"]["delta"], -1.0)
        self.assertAlmostEqual(rows["P0001"]["delta_pp"], -100.0)
        self.assertEqual(rows["P0001"]["failed_dimensions"], ["color", "material"])
        self.assertEqual(rows["P0002"]["status"], KEEP)
        self.assertAlmostEqual(rows["P0002"]["delta"], 0.0)

    def test_selector_consistency_and_v1_payloads(self):
        out = self.tmp / "filter"
        run_filter(self.judge, self.checklist, out)

        selector = read_json(out / "selector_consistency.json")
        self.assertEqual(selector["meta"]["policy"], "complete_case")
        self.assertEqual(selector["meta"]["arms"], {"gcag": "lsda_gca", "full": "full"})
        self.assertEqual(selector["summary"]["n_scenes"], 2)
        self.assertEqual({scene["P_id"] for scene in selector["scenes"]}, {"P0001", "P0002"})
        for scene in selector["scenes"]:
            self.assertIn("per_entity", scene)
            self.assertIn("image_shas", scene)
            self.assertTrue(scene["image_shas"]["full"])
            self.assertTrue(scene["image_shas"]["gcag"])

        v1 = read_json(out / "final_scene_set_v1.json")
        self.assertEqual(v1["version"], "v1")
        self.assertEqual(v1["source"], "filter_p0")
        self.assertEqual(v1["scenes"], ["P0002"])
        self.assertEqual(v1["deleted"][0]["P_id"], "P0001")

        for name in ("filtered_scenes.md", "deleted_scenes_table.tex"):
            self.assertTrue((out / name).is_file(), name)
        markdown = (out / "filtered_scenes.md").read_text(encoding="utf-8")
        self.assertIn("P0001", markdown)
        latex = (out / "deleted_scenes_table.tex").read_text(encoding="utf-8")
        self.assertIn("P0001", latex)

    def test_report_path_and_return_keys(self):
        out = self.tmp / "filter"
        report = self.tmp / "reports" / "custom.md"
        summary = run_filter(self.judge, self.checklist, out, report=report)
        self.assertEqual(summary["filtered_scenes"], str(report))
        self.assertTrue(report.is_file())
        self.assertEqual(
            Path(summary["deleted_scenes_table"]),
            report.parent / "deleted_scenes_table.tex",
        )
        self.assertTrue(Path(summary["deleted_scenes_table"]).is_file())
        self.assertTrue((out / "deleted_scenes_table.tex").is_file())
        self.assertEqual(summary["final_scene_set_v2"], "")
        for key in (
            "selector_consistency",
            "filtered_scenes",
            "deleted_scenes_table",
            "final_scene_set_v1",
            "final_scene_set",
            "summary",
            "rows",
        ):
            self.assertIn(key, summary)


class FilterP1Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmpdir("filter_p1_")
        self.checklist = Checklist.from_payload(build_checklist_payload())
        self.judge = build_fabricated_judge(
            self.tmp / "study",
            self.checklist,
            _spec_satisfied(self.checklist, gcag_negative={"P0001"}),
        )

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def _corrections(self, payload: dict):
        path = self.tmp / "corrections.json"
        write_json_atomic(path, payload)
        return path

    def test_restore_brings_scene_back_in_v2(self):
        out = self.tmp / "filter"
        corrections = self._corrections({"scenes": {"P0001": {"decision": "restore"}}})
        summary = run_filter(self.judge, self.checklist, out, corrections=corrections)

        self.assertTrue(summary["corrected"])
        v2 = read_json(out / "final_scene_set_v2.json")
        self.assertEqual(v2["version"], "v2")
        self.assertEqual(v2["parent_version"], "v1")
        self.assertEqual(v2["scenes"], ["P0001", "P0002"])
        self.assertEqual([row["P_id"] for row in v2["restored"]], ["P0001"])
        self.assertEqual(v2["n_restored"], 1)
        self.assertTrue((out / "corrections_applied.json").is_file())
        self.assertEqual(summary["final_scene_set"], str(out / "final_scene_set_v2.json"))

    def test_confirm_delete_keeps_scene_out_and_marks_decision(self):
        out = self.tmp / "filter"
        corrections = self._corrections(
            {"scenes": {"P0001": {"decision": "confirm_delete"}}}
        )
        run_filter(self.judge, self.checklist, out, corrections=corrections)
        v2 = read_json(out / "final_scene_set_v2.json")
        self.assertEqual(v2["scenes"], ["P0002"])
        self.assertEqual(v2["n_confirmed_deleted"], 1)
        self.assertEqual(v2["confirmed_deleted"][0]["P_id"], "P0001")

    def test_held_delete_keeps_scene_out_without_silent_resolution(self):
        out = self.tmp / "filter"
        corrections = self._corrections(
            {"scenes": {"P0001": {"decision": "keep_deleted"}}}
        )
        run_filter(self.judge, self.checklist, out, corrections=corrections)
        v2 = read_json(out / "final_scene_set_v2.json")
        self.assertEqual(v2["scenes"], ["P0002"])
        self.assertEqual(len(v2["held_deleted"]), 1)
        self.assertEqual(v2["meta"]["n_held"], 1)
        self.assertEqual(v2["held_deleted"][0]["P_id"], "P0001")

    def test_numeric_correction_sign_decides(self):
        out = self.tmp / "filter"
        corrections = self._corrections({"scenes": {"P0001": {"delta_pp": 3.5}}})
        summary = run_filter(self.judge, self.checklist, out, corrections=corrections)
        self.assertTrue(summary["corrected"])
        self.assertEqual(read_json(out / "final_scene_set_v2.json")["scenes"], ["P0001", "P0002"])

    def test_p1_only_revisits_temp_deletes(self):
        corrections = {"P0002": {"decision": "confirm_delete"}}
        rows = [
            {"P_id": "P0001", "status": KEEP, "delta": 0.1},
            {"P_id": "P0002", "status": TEMP_DELETE, "delta": -0.1},
        ]
        updated, _, restored, confirmed, held = apply_corrections(rows, corrections)
        by_id = {row["P_id"]: row for row in updated}
        # A correction for a kept scene is simply not applied (no silent deletion).
        self.assertEqual(by_id["P0001"]["status"], KEEP)
        self.assertEqual(by_id["P0002"]["status"], "confirmed_delete")
        self.assertEqual(len(restored), 0)
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(len(held), 0)


class ExecutionMissingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmpdir("filter_missing_")
        self.checklist = Checklist.from_payload(build_checklist_payload())
        spec = _spec_satisfied(self.checklist, gcag_negative={"P0001"})
        self.judge = build_fabricated_judge(self.tmp / "study", self.checklist, spec)
        # Remove one judged slot for P0002/GCAG: execution missing, not a score.
        items = list(self.checklist.scene("P0002").item_ids)
        results = JudgeResults.load(self.judge)
        sha = results.image_sha("P0002", "lsda_gca", "selected")
        from offline_eval.cache import make_cache_key
        from offline_eval.config import ObserverConfig

        key = make_cache_key(
            sha,
            self.checklist.items_sha256,
            ObserverConfig().sha(),
            ObserverConfig().display_condition,
            items[0],
        )
        entry_path = self.judge / "entries" / f"{key}.json"
        self.assertTrue(entry_path.is_file())
        entry_path.unlink()

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def test_execution_missing_is_needs_review_never_auto_deleted(self):
        results = JudgeResults.load(self.judge)
        row = evaluate_scene(results, self.checklist, "P0002")
        self.assertEqual(row["status"], NEEDS_REVIEW)
        self.assertEqual(row["error_code"], "execution_missing")
        self.assertGreater(row["coverage"]["gcag"]["n_missing"], 0)

        out = self.tmp / "filter"
        summary = run_filter(self.judge, self.checklist, out)
        self.assertEqual(summary["summary"]["n_needs_review"], 1)
        v1 = read_json(out / "final_scene_set_v1.json")
        # Not deleted from the analysis set by P0.
        self.assertIn("P0002", v1["scenes"])
        self.assertEqual(v1["needs_review"], ["P0002"])

    def test_missing_arm_is_unpaired(self):
        results = JudgeResults.load(self.judge)
        # A P_id absent from the judge dir is simply not evaluated at all.
        self.assertNotIn("P9999", results.p_ids)


class CorrectionsLoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmpdir("filter_load_")

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def test_load_corrections_accepts_scenes_list_and_pid_map(self):
        path = self.tmp / "a.json"
        write_json_atomic(path, {"scenes": {"p0001": {"decision": "restore"}}})
        records = load_corrections(path)
        self.assertIn("P0001", records)

        path2 = self.tmp / "b.json"
        write_json_atomic(
            path2, {"scenes": [{"P_id": "P0002", "decision": "confirm_delete"}]}
        )
        records2 = load_corrections(path2)
        self.assertIn("P0002", records2)

        path3 = self.tmp / "c.json"
        write_json_atomic(path3, {"P0002": {"decision": "restore"}})
        records3 = load_corrections(path3)
        self.assertIn("P0002", records3)

    def test_unknown_corrections_are_ignored_by_apply(self):
        rows = [{"P_id": "P0001", "status": TEMP_DELETE, "delta": -0.2}]
        updated, _, restored, confirmed, held = apply_corrections(
            rows, {"P0002": {"decision": "restore"}}
        )
        self.assertEqual(updated[0]["status"], TEMP_DELETE)
        self.assertEqual(restored + confirmed + held, [])


class StrictSceneSetTests(unittest.TestCase):
    """User-required strict variant: drop every scene with CFF_GCAG < CFF_FULL."""

    def setUp(self):
        self.tmp = make_tmpdir("filter_strict_")
        self.checklist = Checklist.from_payload(build_checklist_payload())

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def test_strict_scene_set_drops_all_gcag_below_full(self):
        judge = build_fabricated_judge(
            self.tmp / "study",
            self.checklist,
            _spec_satisfied(self.checklist, gcag_negative={"P0001"}),
        )
        out = self.tmp / "filter"
        summary = run_filter(judge, self.checklist, out)
        strict_path = out / "strict_scene_set_v1.json"
        self.assertEqual(summary["strict_scene_set_v1"], str(strict_path))
        strict = read_json(strict_path)
        self.assertEqual(strict["version"], "strict_v1")
        self.assertEqual(strict["source"], "user_strict_rule_full_gt_gcag")
        self.assertEqual(strict["scenes"], ["P0002"])
        self.assertEqual(strict["deleted"][0]["P_id"], "P0001")
        self.assertEqual(strict["deleted"][0]["decision"], "strict_exclude")
        self.assertEqual(summary["summary"]["n_strict_scenes"], 1)
        self.assertEqual(summary["summary"]["n_strict_excluded"], 1)

    def test_unpaired_scenes_are_excluded_from_strict_set(self):
        judge = build_fabricated_judge(
            self.tmp / "study",
            self.checklist,
            _spec_satisfied(self.checklist, gcag_negative=set()),
        )
        # Remove the GCAG image entries for P0002: the scene becomes unpaired.
        for entry_path in (judge / "entries").glob("*.json"):
            record = read_json(entry_path)
            if record.get("p_id") == "P0002" and record.get("arm") == "lsda_gca":
                entry_path.unlink()
        out = self.tmp / "filter"
        run_filter(judge, self.checklist, out)
        strict = read_json(out / "strict_scene_set_v1.json")
        self.assertEqual(strict["scenes"], ["P0001"])
        by_id = {row["P_id"]: row for row in strict["deleted"]}
        self.assertIn("P0002", by_id)
        self.assertEqual(by_id["P0002"]["reason"], "no paired CFF delta")


if __name__ == "__main__":
    unittest.main()
