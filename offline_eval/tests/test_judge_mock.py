"""End-to-end mock judge workflow: cache sharing, dry run, absent skip, mechanism."""

from __future__ import annotations

import unittest
from pathlib import Path

from offline_eval.cache import JudgeCache
from offline_eval.checklist import load_checklist
from offline_eval.jsonio import read_json, read_jsonl
from offline_eval.manifest import load_manifest
from offline_eval.observer import ObserverError, run_judge
from fixtures import build_study
from tmpdirs import cleanup_tmpdir, make_tmpdir


class MockJudgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmpdir("judge_")
        self.root = Path(self.tmp)
        self.study = build_study(self.root)
        self.checklist = load_checklist(self.study["checklist"])
        self.manifest = load_manifest(self.study["manifest"])

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def _run(self, name="judge", **kwargs):
        out = self.root / name
        summary = run_judge(
            self.manifest,
            self.checklist,
            out,
            mock=True,
            mock_profile="satisfied",
            workers=2,
            api_keys=["dummy"],
            **kwargs,
        )
        return out, summary

    def test_mock_run_judges_each_slot_once_and_shares_images(self):
        out, summary = self._run()
        # 5 arms share one image per scene: 2 scenes x (baseline, shared, gcag) = 6 images.
        self.assertEqual(summary["n_rows"], 14)  # 7 arms x 2 scenes
        self.assertEqual(summary["n_images"], 6)
        self.assertEqual(summary["n_slots"], 70)  # 7 arms x 10 items x 2 scenes
        # Each image is judged only against its own scene's items (7 + 3):
        # 3 unique images per scene -> 3*7 + 3*3 = 30 unique slots.
        self.assertEqual(summary["n_unique_slots"], 30)
        self.assertEqual(summary["n_calls"], 30)
        self.assertEqual(summary["n_cache_hits"], 0)
        self.assertGreater(summary["n_ok"], 0)
        self.assertEqual(summary["n_skipped"], 0)
        self.assertEqual(summary["n_missing"], 0)
        self.assertEqual(summary["n_selection_errors"], 0)
        cache = JudgeCache(out)
        self.assertEqual(cache.count(), 30)
        self.assertTrue((out / "judge_config.json").exists())
        self.assertTrue((out / "manifest_used.jsonl").exists())
        rows = read_jsonl(out / "manifest_used.jsonl")
        self.assertEqual(len(rows), 14)
        self.assertTrue(all(row["role"] == "selected" for row in rows))

    def test_second_run_hits_the_cache(self):
        out, _ = self._run()
        _, summary2 = self._run()
        self.assertEqual(summary2["n_calls"], 0)
        self.assertEqual(summary2["n_cache_hits"], 30)

    def test_dry_run_does_not_call_or_write_entries(self):
        out = self.root / "dry"
        summary = run_judge(
            self.manifest,
            self.checklist,
            out,
            mock=True,
            dry_run=True,
            workers=1,
            api_keys=["dummy"],
        )
        self.assertTrue(summary["dry_run"])
        self.assertEqual(summary["n_unique_slots"], 30)
        self.assertTrue((out / "judge_plan.json").exists())
        self.assertFalse((out / "entries").exists())
        self.assertFalse((out / "images").exists())
        self.assertEqual(read_json(out / "judge_plan.json")["dry_run"], True)

    def test_absent_presence_skips_downstream_slots(self):
        out = self.root / "absent"
        summary = run_judge(
            self.manifest,
            self.checklist,
            out,
            mock=True,
            mock_profile="absent",
            workers=1,
            api_keys=["dummy"],
        )
        # 3 presence items per image x 6 images = 9 calls? No: P0001 has 2,
        # P0002 has 1 -> 3 per scene x 3 images = 9 calls. Skipped records are
        # arm-level slots for the absent entity (P0001: 7 arms x 5, P0002: 7 x 2).
        self.assertEqual(summary["n_calls"], 9)
        self.assertEqual(summary["n_skipped"], 49)
        skipped = read_jsonl(out / "skipped.jsonl")
        self.assertEqual(len(skipped), 49)
        self.assertNotIn("P0001", {row.get("p_id") for row in read_jsonl(out / "missing.jsonl")})

    def test_include_mechanism_prepares_draft_and_repair_images(self):
        out, summary = self._run("mechanism", include_mechanism=True)
        # 3 selected images + draft + repair per scene = 5 x 2 = 10 unique images.
        self.assertEqual(summary["n_images"], 10)
        self.assertEqual(summary["n_rows"], 18)  # 14 selected + 4 mechanism
        self.assertEqual(summary["n_unique_slots"], 50)  # 5*7 + 5*3
        self.assertEqual(summary["n_calls"], 50)
        rows = read_jsonl(out / "manifest_used.jsonl")
        roles = {row["role"] for row in rows}
        self.assertIn("selected", roles)
        self.assertIn("draft", roles)
        self.assertIn("repair", roles)

    def test_missing_selected_row_is_reported(self):
        from fixtures import scenario_manifest

        manifest_path = scenario_manifest(self.root, "missing_selected")
        manifest = load_manifest(manifest_path)
        out = self.root / "missing_selected"
        summary = run_judge(
            manifest,
            self.checklist,
            out,
            mock=True,
            workers=1,
            api_keys=["dummy"],
            p_ids=["P0002"],
        )
        self.assertGreaterEqual(summary["n_selection_errors"], 1)
        records = read_jsonl(out / "missing.jsonl")
        self.assertTrue(any(rec.get("error_code") == "missing_selected_row" for rec in records))

    def test_real_backend_without_keys_raises(self):
        with self.assertRaises(ObserverError):
            run_judge(
                self.manifest,
                self.checklist,
                self.root / "nokeys",
                mock=False,
                workers=1,
                api_keys=[],
                api_key_file=None,
            )

    def test_repeats_must_be_one(self):
        with self.assertRaises(ObserverError):
            run_judge(
                self.manifest,
                self.checklist,
                self.root / "repeats",
                mock=True,
                workers=1,
                api_keys=["dummy"],
                repeats=2,
            )


class CacheOnlyTests(unittest.TestCase):
    """Zero-API-cost mode used to validate a merged manifest against the cache."""

    def setUp(self):
        self.tmp = make_tmpdir("judge_cache_only_")
        self.root = Path(self.tmp)
        self.study = build_study(self.root)
        self.checklist = load_checklist(self.study["checklist"])
        self.manifest = load_manifest(self.study["manifest"])

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def test_cache_only_misses_are_reported_never_called_or_stored(self):
        out = self.root / "cache_only_empty"
        # No API keys are provided on purpose: cache-only must not require them.
        summary = run_judge(
            self.manifest,
            self.checklist,
            out,
            mock=False,
            cache_only=True,
            workers=2,
        )
        self.assertEqual(summary["n_calls"], 0)
        self.assertEqual(summary["n_cache_hits"], 0)
        self.assertEqual(summary["n_cache_only_misses"], 30)
        self.assertGreater(summary["n_missing"], 0)
        self.assertEqual(JudgeCache(out).count(), 0)
        records = read_jsonl(out / "missing.jsonl")
        self.assertEqual(
            sum(1 for rec in records if rec.get("error_code") == "CACHE_ONLY_MISS"), 30
        )
        config = read_json(out / "judge_config.json")
        self.assertTrue(config["cache_only"])

    def test_cache_only_uses_existing_cache_dir(self):
        populated, _ = self._mock_run("populated")
        out = self.root / "cache_only"
        summary = run_judge(
            self.manifest,
            self.checklist,
            out,
            mock=False,
            cache_only=True,
            cache_dir=populated,
            workers=2,
        )
        self.assertEqual(summary["n_calls"], 0)
        self.assertEqual(summary["n_cache_hits"], 30)
        self.assertEqual(summary["n_cache_only_misses"], 0)
        self.assertEqual(summary["n_ok"], 30)
        self.assertEqual(JudgeCache(populated).count(), 30)
        # Cache-only runs expose the returned hits through the output dir so
        # filter/aggregate can consume them; the production cache dir itself is
        # only read, never written.
        self.assertEqual(JudgeCache(out).count(), 30)
        self.assertTrue((out / "judge_summary.json").exists())

    def _mock_run(self, name):
        out = self.root / name
        summary = run_judge(
            self.manifest,
            self.checklist,
            out,
            mock=True,
            mock_profile="satisfied",
            workers=2,
            api_keys=["dummy"],
        )
        return out, summary


if __name__ == "__main__":
    unittest.main()
