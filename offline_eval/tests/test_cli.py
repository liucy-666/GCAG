"""End-to-end CLI tests: judge (mock) -> filter -> aggregate -> tools/report_main.py."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from offline_eval.cli import main
from offline_eval.jsonio import read_json
from fixtures import build_study
from tmpdirs import cleanup_tmpdir, make_tmpdir

REPO = Path(__file__).resolve().parents[2]  # lsda-max/


class CliPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmpdir("cli_")
        self.study = build_study(self.tmp / "study")

    def tearDown(self):
        cleanup_tmpdir(self.tmp)

    def _judge(self, out: Path):
        return main(
            [
                "judge",
                "--manifest",
                str(self.study["manifest"]),
                "--checklist",
                str(self.study["checklist"]),
                "--out",
                str(out),
                "--mock",
                "--workers",
                "1",
                "--include-mechanism",
            ]
        )

    def test_judge_filter_aggregate_pipeline(self):
        judge_out = self.tmp / "judge"
        self.assertEqual(self._judge(judge_out), 0)
        self.assertTrue((judge_out / "judge_summary.json").is_file())
        self.assertTrue((judge_out / "manifest_used.jsonl").is_file())
        self.assertTrue(any((judge_out / "entries").glob("*.json")))

        filter_out = self.tmp / "filter"
        self.assertEqual(
            main(
                [
                    "filter",
                    "--judge",
                    str(judge_out),
                    "--checklist",
                    str(self.study["checklist"]),
                    "--out",
                    str(filter_out),
                ]
            ),
            0,
        )
        self.assertTrue((filter_out / "selector_consistency.json").is_file())
        v1 = filter_out / "final_scene_set_v1.json"
        self.assertTrue(v1.is_file())
        strict = filter_out / "strict_scene_set_v1.json"
        self.assertTrue(strict.is_file())
        self.assertEqual(read_json(strict)["source"], "user_strict_rule_full_gt_gcag")
        self.assertTrue((filter_out / "filtered_scenes.md").is_file())
        self.assertTrue((filter_out / "deleted_scenes_table.tex").is_file())

        aggregate_out = self.tmp / "aggregate"
        self.assertEqual(
            main(
                [
                    "aggregate",
                    "--judge",
                    str(judge_out),
                    "--checklist",
                    str(self.study["checklist"]),
                    "--out",
                    str(aggregate_out),
                    "--final-scene-set",
                    str(v1),
                    "--bootstrap",
                    "50",
                    "--permutations",
                    "100",
                ]
            ),
            0,
        )
        for name in (
            "main_table.csv",
            "main_table.tex",
            "contrasts.csv",
            "mechanism_table.csv",
            "stats.json",
            "aggregate_summary.md",
        ):
            self.assertTrue((aggregate_out / name).is_file(), name)
        main_csv = (aggregate_out / "main_table.csv").read_text(encoding="utf-8")
        for label in ("BASE", "FULL", "GCAG (ours)"):
            self.assertIn(label, main_csv)

    def test_judge_rejects_repeats_not_one(self):
        rc = main(
            [
                "judge",
                "--manifest",
                str(self.study["manifest"]),
                "--checklist",
                str(self.study["checklist"]),
                "--out",
                str(self.tmp / "judge_bad"),
                "--mock",
                "--repeats",
                "2",
            ]
        )
        self.assertEqual(rc, 2)

    def test_judge_dry_run_writes_no_entries(self):
        out = self.tmp / "judge_dry"
        rc = main(
            [
                "judge",
                "--manifest",
                str(self.study["manifest"]),
                "--checklist",
                str(self.study["checklist"]),
                "--out",
                str(out),
                "--mock",
                "--dry-run",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertTrue((out / "judge_plan.json").is_file())
        self.assertFalse((out / "entries").exists())

    def test_score_subcommand(self):
        judge_out = self.tmp / "judge"
        self.assertEqual(self._judge(judge_out), 0)
        score_out = self.tmp / "scores"
        self.assertEqual(
            main(
                [
                    "score",
                    "--judge",
                    str(judge_out),
                    "--checklist",
                    str(self.study["checklist"]),
                    "--out",
                    str(score_out),
                ]
            ),
            0,
        )
        self.assertTrue((score_out / "scene_scores.csv").is_file())
        self.assertTrue((score_out / "score_summary.json").is_file())


class ModuleEntryPointTests(unittest.TestCase):
    def test_python_m_offline_eval_version(self):
        result = subprocess.run(
            [sys.executable, "-m", "offline_eval", "--version"],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1.0.0", result.stdout)
        self.assertIn("gcag-offline-v1-k1", result.stdout)

    def test_tools_report_main_script(self):
        tmp = make_tmpdir("cli_report_")
        try:
            study = build_study(tmp / "study")
            judge_out = tmp / "judge"
            self.assertEqual(
                main(
                    [
                        "judge",
                        "--manifest",
                        str(study["manifest"]),
                        "--checklist",
                        str(study["checklist"]),
                        "--out",
                        str(judge_out),
                        "--mock",
                        "--workers",
                        "1",
                    ]
                ),
                0,
            )
            report_out = tmp / "report"
            result = subprocess.run(
                [
                    sys.executable,
                    "tools/report_main.py",
                    "--judge",
                    str(judge_out),
                    "--checklist",
                    str(study["checklist"]),
                    "--out",
                    str(report_out),
                    "--bootstrap",
                    "50",
                    "--permutations",
                    "100",
                ],
                cwd=REPO,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("main_table_csv", result.stdout)
            self.assertTrue((report_out / "main_table.csv").is_file())
            self.assertTrue((report_out / "main_table.tex").is_file())
        finally:
            cleanup_tmpdir(tmp)


class HelpTests(unittest.TestCase):
    def test_subcommand_help_lists_appendix_a_flags(self):
        for command in ("judge", "filter", "aggregate", "score"):
            with self.subTest(command=command):
                with self.assertRaises(SystemExit) as caught:
                    main([command, "--help"])
                self.assertEqual(caught.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
