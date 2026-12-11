"""Hand-computed aggregate tests (main table, contrasts, mechanism, stats)."""

from __future__ import annotations

import csv
import json
import random
import unittest

from offline_eval.aggregate import (
    bh_fdr,
    bootstrap_ci,
    permutation_test_p,
    run_aggregate,
)
from offline_eval.checklist import Checklist
from offline_eval.filter import run_filter
from offline_eval.jsonio import read_json, write_json_atomic
from fabricated import build_fabricated_judge
from fixtures import build_checklist_payload
from tmpdirs import cleanup_tmpdir, make_tmpdir

SCENES = ("P0001", "P0002")


def _all_satisfied(checklist: Checklist) -> dict[str, dict[str, str]]:
    return {
        p_id: {item_id: "satisfied" for item_id in checklist.scene(p_id).item_ids}
        for p_id in checklist.p_ids
    }


def _spec(checklist: Checklist) -> dict:
    """Hand-computable verdicts for all seven arms.

    baseline/generic_rewrite: nothing satisfied; full/full_select/culture_trip/
    sld_adapter: everything satisfied; GCAG: perfect on P0001, nothing on P0002.
    """
    spec: dict = {}
    for p_id in checklist.p_ids:
        items = list(checklist.scene(p_id).item_ids)
        spec[p_id] = {
            "baseline": {item: "not_satisfied" for item in items},
            "generic_rewrite": {item: "not_satisfied" for item in items},
            "full": {item: "satisfied" for item in items},
            "full_select": {item: "satisfied" for item in items},
            "culture_trip": {item: "satisfied" for item in items},
            "sld_adapter": {item: "satisfied" for item in items},
            "lsda_gca": {
                item: ("satisfied" if p_id == "P0001" else "not_satisfied")
                for item in items
            },
        }
    return spec


class MainTableTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmpdir("aggregate_")
        self.checklist = Checklist.from_payload(build_checklist_payload())
        self.judge = build_fabricated_judge(
            self.tmp / "study", self.checklist, _spec(self.checklist)
        )
        self.out = self.tmp / "aggregate"
        self.summary = run_aggregate(
            self.judge,
            self.checklist,
            self.out,
            bootstrap=200,
            permutations=500,
            seed=20261113,
        )
        self.main = {row["arm"]: row for row in self.summary["main"]}

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def test_main_table_hand_computed_values(self):
        self.assertEqual(set(self.main), {
            "baseline",
            "full",
            "full_select",
            "generic_rewrite",
            "culture_trip",
            "lsda_gca",
            "sld_adapter",
        })
        for arm in ("full", "full_select", "culture_trip", "sld_adapter"):
            row = self.main[arm]
            self.assertAlmostEqual(row["cff_l"], 1.0)
            self.assertAlmostEqual(row["cff_u"], 1.0)
            self.assertAlmostEqual(row["srf_l"], 1.0)
            self.assertAlmostEqual(row["complete_l"], 1.0)
            self.assertEqual(row["n_scenes"], 2)
            self.assertEqual(row["n_missing_items"], 0)
            self.assertAlmostEqual(row["unresolved_rate"], 0.0)

        for arm in ("baseline", "generic_rewrite"):
            row = self.main[arm]
            self.assertAlmostEqual(row["cff_l"], 0.0)
            self.assertAlmostEqual(row["cff_u"], 0.0)
            self.assertAlmostEqual(row["complete_l"], 0.0)

        gcag = self.main["lsda_gca"]
        self.assertAlmostEqual(gcag["cff_l"], 0.5)  # scene-equal mean of 1 and 0
        self.assertAlmostEqual(gcag["cff_u"], 0.5)
        self.assertAlmostEqual(gcag["srf_l"], 0.5)
        self.assertAlmostEqual(gcag["complete_l"], 0.5)
        self.assertEqual(gcag["n_scenes"], 2)

    def test_main_table_files(self):
        for name in (
            "main_table.csv",
            "main_table.tex",
            "main_table.json",
            "main_table_all_scenes.csv",
            "contrasts.csv",
            "contrasts.tex",
            "mechanism_scenes.csv",
            "mechanism_table.csv",
            "mechanism_table.tex",
            "group_tables.csv",
            "filter_table.csv",
            "scene_scores.csv",
            "stats.json",
            "aggregate_summary.md",
        ):
            self.assertTrue((self.out / name).is_file(), name)
        tex = (self.out / "main_table.tex").read_text(encoding="utf-8")
        self.assertIn("GCAG (ours)", tex)
        self.assertIn("CFF-L", tex)
        self.assertIn("95\\% CI", tex)
        csv_text = (self.out / "main_table.csv").read_text(encoding="utf-8")
        self.assertIn("FULL", csv_text)
        self.assertIn("GCAG (ours)", csv_text)
        stats = read_json(self.out / "stats.json")
        self.assertEqual(stats["scene_set_used"]["version"], "all")
        self.assertEqual(stats["n_analysis_scenes"], 2) if "n_analysis_scenes" in stats else None
        self.assertTrue(stats["warnings"])  # no final scene set -> explicit warning

    def test_group_tables_cover_both_groups(self):
        text = (self.out / "group_tables.csv").read_text(encoding="utf-8")
        self.assertIn("pilot240", text)
        self.assertIn("lsda301", text)

    def test_all_scenes_metrics_present(self):
        payload = read_json(self.out / "main_table_all_scenes.json")
        all_scenes = payload["arms"]
        self.assertEqual(len(all_scenes), 7)
        by_arm = {row["arm"]: row for row in all_scenes}
        self.assertAlmostEqual(by_arm["lsda_gca"]["cff_l"], 0.5)


class ContrastTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmpdir("aggregate_contrasts_")
        self.checklist = Checklist.from_payload(build_checklist_payload())
        self.judge = build_fabricated_judge(
            self.tmp / "study", self.checklist, _spec(self.checklist)
        )
        self.summary = run_aggregate(
            self.judge,
            self.checklist,
            self.tmp / "aggregate",
            bootstrap=200,
            permutations=500,
            seed=20261113,
        )
        self.contrasts = {row["contrast"]: row for row in self.summary["contrasts"]}

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def test_preregistered_five_contrasts(self):
        self.assertEqual(len(self.contrasts), 5)
        self.assertEqual(
            set(self.contrasts),
            {
                "FULL vs BASE",
                "GCAG vs FULL",
                "FULL+resample vs FULL",
                "Generic rewrite vs FULL",
                "Culture-TRIP vs FULL",
            },
        )
        for row in self.contrasts.values():
            self.assertIn("q_value", row)
            self.assertTrue(0.0 <= float(row["q_value"]) <= 1.0)
            self.assertTrue(0.0 <= float(row["p_value"]) <= 1.0)

    def test_gcag_minus_full_effect(self):
        row = self.contrasts["GCAG vs FULL"]
        self.assertEqual(row["n_pairs"], 2)
        self.assertAlmostEqual(row["effect"], -0.5, places=6)
        self.assertAlmostEqual(row["cff_bound"][0], -0.5, places=6)
        self.assertAlmostEqual(row["cff_bound"][1], -0.5, places=6)
        self.assertLessEqual(float(row["p_value"]), 1.0)

    def test_full_minus_base_effect(self):
        row = self.contrasts["FULL vs BASE"]
        self.assertAlmostEqual(row["effect"], 1.0, places=6)

    def test_zero_effect_contrast_has_p_one(self):
        row = self.contrasts["Culture-TRIP vs FULL"]
        self.assertAlmostEqual(row["effect"], 0.0, places=6)
        self.assertEqual(float(row["p_value"]), 1.0)

    def test_deterministic_with_seed(self):
        summary2 = run_aggregate(
            self.judge,
            self.checklist,
            self.tmp / "aggregate2",
            bootstrap=200,
            permutations=500,
            seed=20261113,
        )
        self.assertEqual(
            json.dumps(self.summary["main"], sort_keys=True),
            json.dumps(summary2["main"], sort_keys=True),
        )
        self.assertEqual(
            json.dumps(self.summary["contrasts"], sort_keys=True),
            json.dumps(summary2["contrasts"], sort_keys=True),
        )


class MechanismTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmpdir("aggregate_mech_")
        self.checklist = Checklist.from_payload(build_checklist_payload())
        self.judge = build_fabricated_judge(
            self.tmp / "study",
            self.checklist,
            _spec(self.checklist),
            roles=("selected", "draft", "repair"),
        )

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def test_mechanism_table_from_draft_repair_images(self):
        summary = run_aggregate(
            self.judge,
            self.checklist,
            self.tmp / "aggregate",
            bootstrap=100,
            permutations=100,
            seed=20261113,
        )
        mechanism = summary["mechanism"]
        self.assertEqual(mechanism["n_scenes"], 2)
        self.assertEqual(mechanism["n_repair_scenes"], 2)
        # Draft/repair/selected share the same fabricated image sha -> zero
        # gain; total gain still reflects GCAG-vs-FULL score difference (-50 pp
        # scene-equal for this spec).
        self.assertAlmostEqual(mechanism["mean_raw_repair_gain_pp"], 0.0)
        self.assertAlmostEqual(mechanism["mean_total_gain_pp"], -50.0)
        mechanism_csv = (self.tmp / "aggregate" / "mechanism_scenes.csv").read_text(
            encoding="utf-8"
        )
        self.assertEqual(len([line for line in mechanism_csv.splitlines() if line.strip()]), 3)
        self.assertTrue((self.tmp / "aggregate" / "mechanism_table.csv").is_file())

    def test_no_mechanism_images_produces_note_not_crash(self):
        judge = build_fabricated_judge(
            self.tmp / "study2", self.checklist, _spec(self.checklist)
        )
        summary = run_aggregate(
            judge,
            self.checklist,
            self.tmp / "aggregate2",
            bootstrap=100,
            permutations=100,
            seed=20261113,
        )
        self.assertEqual(summary["mechanism"]["n_scenes"], 0)
        self.assertTrue(summary["mechanism"]["note"])


class StatsHelperTests(unittest.TestCase):
    def test_bh_fdr_hand_computed(self):
        q = bh_fdr([0.01, 0.04, 0.03, 0.2, 0.5])
        self.assertAlmostEqual(q[0], 0.05, places=9)
        self.assertAlmostEqual(q[2], 0.05 * 4 / 3, places=9)  # p=0.03 rank 2 -> min step
        self.assertAlmostEqual(q[1], 0.05 * 4 / 3, places=9)
        self.assertAlmostEqual(q[3], 0.25, places=9)
        self.assertAlmostEqual(q[4], 0.5, places=9)

    def test_bh_fdr_preserves_input_order_and_none(self):
        q = bh_fdr([0.5, None, 0.01])
        self.assertIsNone(q[1])
        self.assertAlmostEqual(q[2], 0.02, places=9)  # 0.01 * 2 / 1
        self.assertAlmostEqual(q[0], 0.5, places=9)

    def test_bootstrap_ci_deterministic_and_brackets_mean(self):
        values = [0.2, 0.4, 0.9, 1.0]
        rng1 = random.Random(7)
        rng2 = random.Random(7)
        ci1 = bootstrap_ci(values, 500, rng1)
        ci2 = bootstrap_ci(values, 500, rng2)
        self.assertEqual(ci1, ci2)
        self.assertLessEqual(ci1[0], ci1[1])
        mean = sum(values) / len(values)
        self.assertLessEqual(ci1[0], mean + 1e-12)
        self.assertGreaterEqual(ci1[1], mean - 1e-12)
        self.assertEqual(bootstrap_ci([], 100, random.Random(1)), (None, None))

    def test_permutation_test_p_bounds(self):
        zero = permutation_test_p([0.0, 0.0, 0.0], 200, random.Random(3))
        self.assertEqual(zero, 1.0)
        p = permutation_test_p([1.0, 1.0, 1.0], 200, random.Random(3))
        self.assertTrue(0.0 < p <= 1.0)
        self.assertIsNone(permutation_test_p([], 200, random.Random(3)))


class SceneSetCombinationTests(unittest.TestCase):
    """aggregate --final-scene-set combinations (strict v1, P0 v1/v2, corrections)."""

    def setUp(self):
        self.tmp = make_tmpdir("aggregate_sets_")
        self.checklist = Checklist.from_payload(build_checklist_payload())
        self.judge = build_fabricated_judge(
            self.tmp / "study", self.checklist, _spec(self.checklist)
        )

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def _aggregate(self, name, **kwargs):
        return run_aggregate(
            self.judge,
            self.checklist,
            self.tmp / name,
            bootstrap=50,
            permutations=100,
            seed=20261113,
            **kwargs,
        )

    def test_strict_scene_set_is_consumable(self):
        filter_out = self.tmp / "filter"
        run_filter(self.judge, self.checklist, filter_out)
        strict = filter_out / "strict_scene_set_v1.json"
        self.assertTrue(strict.is_file())
        summary = self._aggregate("agg_strict", final_scene_set=strict)
        self.assertEqual(summary["n_analysis_scenes"], 1)
        self.assertEqual(summary["n_all_scenes"], 2)
        meta = read_json(self.tmp / "agg_strict" / "main_table.json")["meta"]
        self.assertEqual(meta["scene_set"]["version"], "strict_v1")
        self.assertEqual(meta["scene_set"]["source"], "user_strict_rule_full_gt_gcag")

    def test_p0_v1_v2_and_corrections(self):
        filter_out = self.tmp / "filter"
        corrections = self.tmp / "corrections.json"
        # P0 temp-deletes P0002 (GCAG < FULL there); P0001 stays in v1.
        write_json_atomic(corrections, {"scenes": {"P0002": {"decision": "restore"}}})
        p1 = run_filter(self.judge, self.checklist, filter_out, corrections=corrections)
        v1 = p1["final_scene_set_v1"]
        v2 = p1["final_scene_set_v2"]
        self.assertTrue(v2)
        self.assertEqual(read_json(v1)["scenes"], ["P0001"])
        self.assertEqual(read_json(v2)["scenes"], ["P0001", "P0002"])

        # P0 v1 (P0001 only under _spec: GCAG is negative on P0002).
        summary_v1 = self._aggregate("agg_v1", final_scene_set=v1)
        self.assertEqual(summary_v1["n_analysis_scenes"], 1)

        # P1 v2 restores P0002.
        summary_v2 = self._aggregate("agg_v2", final_scene_set=v2)
        self.assertEqual(summary_v2["n_analysis_scenes"], 2)

        # --corrections applied to a v1 scene set reproduces the restore too.
        summary_corr = self._aggregate("agg_corr", final_scene_set=v1, corrections=corrections)
        self.assertEqual(summary_corr["n_analysis_scenes"], 2)

    def test_report_script_compatibility_columns(self):
        summary = self._aggregate("agg_compat")
        with (self.tmp / "agg_compat" / "contrasts.csv").open(encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle))
        for column in ("delta_pp", "ci_low", "ci_high", "p_adj", "decision", "p_value"):
            self.assertIn(column, header)
        arms = read_json(self.tmp / "agg_compat" / "main_table.json")["arms"]
        for arm in arms:
            self.assertIn("complete_entity", arm)
            self.assertIn("unresolved", arm)
            self.assertEqual(arm["complete_entity"], arm["complete_l"])
            self.assertEqual(arm["unresolved"], arm["unresolved_rate"])
        all_arms = read_json(self.tmp / "agg_compat" / "main_table_all_scenes.json")["arms"]
        self.assertTrue(all("complete_entity" in arm for arm in all_arms))
        del summary  # only artifact contents are asserted above


if __name__ == "__main__":
    unittest.main()
