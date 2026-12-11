"""Command line interface: ``python -m offline_eval judge|score|filter|aggregate``.

The flags mirror Appendix A of the main experiment plan.  The judge defaults to
mock mode only when ``--mock`` is passed; a real run needs an API key file (or
``GENLSDA_VLM_KEY``) and network access.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from . import PROTOCOL, __version__
from .aggregate import AggregateError, compute_arm_metrics, run_aggregate
from .cache import load_entries_any, entries_by_image_item
from .checklist import ChecklistError, load_checklist
from .config import (
    ARMS,
    DEFAULT_BOOTSTRAP,
    DEFAULT_ENDPOINT,
    DEFAULT_GROUPS,
    DEFAULT_MODEL,
    DEFAULT_PERMUTATIONS,
    DEFAULT_RATE_LIMIT_PER_SEC,
    DEFAULT_SEED,
    DEFAULT_WORKERS,
    MAX_TOKENS,
    REASONING_EFFORT,
    ObserverConfig,
)
from .filter import FilterError, run_filter
from .jsonio import ensure_dir, write_json_atomic, write_text_atomic
from .manifest import ManifestError, load_manifest
from .observer import ObserverError, run_judge
from .reporting import fmt, write_lines
from .results import ResultsError, JudgeResults, group_for, load_id_map, paired_scenes, score_scene_arm
from .score import POLICY_COMPLETE_CASE, SceneScore

ERRORS = (
    AggregateError,
    ChecklistError,
    FilterError,
    ManifestError,
    ObserverError,
    ResultsError,
)


# ---------------------------------------------------------------------------
# score command (lightweight per-scene scores, no aggregation tables)
# ---------------------------------------------------------------------------


def run_score(
    judge_dir: str | Path,
    checklist: str | Path,
    out_dir: str | Path,
    *,
    arms: Sequence[str] | None = None,
    role: str = "selected",
    policy: str = POLICY_COMPLETE_CASE,
    scenes: Sequence[str] | None = None,
    id_map_path: str | Path | None = None,
) -> dict[str, Any]:
    from .results import scene_scores

    out = ensure_dir(out_dir)
    checklist_obj = load_checklist(checklist)
    results = JudgeResults.load(judge_dir)
    arm_list = list(arms or [arm for arm in ARMS if arm in set(results.arms)] or ARMS)
    wanted = [str(p).upper() for p in scenes] if scenes else [
        p_id for p_id in checklist_obj.p_ids if p_id in set(results.p_ids)
    ]
    scores = scene_scores(results, checklist_obj, arm_list, scenes=wanted, role=role, policy=policy)
    id_map = load_id_map(id_map_path)
    rows = []
    for (p_id, arm), score in sorted(scores.items()):
        rows.append(
            {
                "P_id": p_id,
                "arm": arm,
                "group": group_for(p_id, checklist_obj, id_map),
                "policy": policy,
                "n_slots": score.n_slots,
                "n_missing": score.n_missing,
                "n_unresolved": score.n_unresolved,
                "unresolved_rate": score.unresolved_rate,
                "cff_l": score.cff_l,
                "cff_u": score.cff_u,
                "srf_l": score.srf_l,
                "srf_u": score.srf_u,
                "complete_l": score.complete_l,
                "complete_u": score.complete_u,
            }
        )
    import csv

    csv_path = out / "scene_scores.csv"
    headers = [
        "P_id",
        "arm",
        "group",
        "policy",
        "n_slots",
        "n_missing",
        "n_unresolved",
        "unresolved_rate",
        "cff_l",
        "cff_u",
        "srf_l",
        "srf_u",
        "complete_l",
        "complete_u",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    stats = {}
    for arm in arm_list:
        arm_scores = {p_id: score for (p_id, a), score in scores.items() if a == arm}
        metrics = compute_arm_metrics(arm_scores, arm, n_bootstrap=0)
        stats[arm] = metrics.to_dict()
    payload = {
        "judge_dir": str(results.judge_dir),
        "checklist": str(checklist),
        "policy": policy,
        "role": role,
        "n_scenes": len(wanted),
        "arms": arm_list,
        "metrics": stats,
        "scene_scores": str(csv_path),
    }
    json_path = out / "score_summary.json"
    write_json_atomic(json_path, payload)
    return payload


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m offline_eval",
        description=(
            "GCAG main experiment offline VLM evaluation (k=1). "
            "Judge with GLM-5.3-flash on 1024-px PNGs, one call per observation slot."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"offline_eval {__version__} (protocol {PROTOCOL})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # -- judge -------------------------------------------------------------
    judge = sub.add_parser("judge", help="run the offline VLM judge over selected images")
    judge.add_argument("--manifest", required=True, help="images_manifest.jsonl from the arm pipeline")
    judge.add_argument("--checklist", required=True, help="frozen checklist JSON (main-exp/.../checklist.json)")
    judge.add_argument("--out", required=True, help="judge output directory (entries/, images/, missing.jsonl)")
    judge.add_argument("--repeats", type=int, default=1, help="must be 1 (k=1, deviation D15)")
    judge.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    judge.add_argument("--api-key-file", help="file with one API key per line (never logged)")
    judge.add_argument("--model", default=DEFAULT_MODEL)
    judge.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    judge.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    judge.add_argument("--reasoning-effort", default=REASONING_EFFORT, choices=["low", "high", "max"],
                       help="GLM-5.3-flash thinking budget (default low; thinking cannot be disabled)")
    judge.add_argument("--display-condition", default="png1024")
    judge.add_argument("--rate-limit", type=float, default=DEFAULT_RATE_LIMIT_PER_SEC)
    judge.add_argument("--mock", action="store_true", help="deterministic mock observer, no network/cost")
    judge.add_argument("--mock-profile", default="mixed", help="mixed|satisfied|unresolved|absent")
    judge.add_argument("--dry-run", action="store_true", help="plan only; no API calls, no cache writes")
    judge.add_argument("--arms", nargs="*", default=None, help=f"subset of {', '.join(ARMS)}")
    judge.add_argument("--p-ids", nargs="*", default=None, help="subset of P_ids (default: all)")
    judge.add_argument("--limit", type=int, default=None, help="only the first N P_ids")
    judge.add_argument(
        "--no-skip-absent",
        action="store_true",
        help="disallow skipping downstream visual slots when presence is explicitly absent",
    )
    judge.add_argument("--retry-missing", action="store_true", help="re-call cached missing slots")
    judge.add_argument(
        "--cache-only",
        action="store_true",
        help="never call the API; use only cached entries (misses reported as CACHE_ONLY_MISS)",
    )
    judge.add_argument(
        "--cache-dir",
        default=None,
        help="judge directory whose entries/ cache is read (default: same as --out)",
    )
    judge.add_argument(
        "--include-mechanism",
        action="store_true",
        help="also judge GCAG draft/repair images for the §4.3 mechanism table",
    )
    judge.add_argument("--seed", type=int, default=DEFAULT_SEED)

    # -- score -------------------------------------------------------------
    score = sub.add_parser("score", help="write per-scene scores only (no aggregate tables)")
    score.add_argument("--judge", required=True, help="judge output directory")
    score.add_argument("--checklist", required=True)
    score.add_argument("--out", required=True)
    score.add_argument("--arms", nargs="*", default=None)
    score.add_argument("--role", default="selected", choices=["selected", "draft", "repair", "single"])
    score.add_argument("--policy", default=POLICY_COMPLETE_CASE, choices=["complete_case", "all_scene"])
    score.add_argument("--id-map", dest="id_map", default=None)

    # -- filter ------------------------------------------------------------
    filt = sub.add_parser("filter", help="selector-consistency filter (P0 temp-delete list + P1 corrections)")
    filt.add_argument("--judge", required=True, help="judge output directory")
    filt.add_argument("--checklist", required=True)
    filt.add_argument("--out", required=True, help="filter output directory (results/)")
    filt.add_argument("--report", default=None, help="Markdown path/dir (default: <out>/filtered_scenes.md)")
    filt.add_argument("--corrections", default=None, help="P1 human corrections JSON (restore/confirm)")
    filt.add_argument("--final-scene-set", default=None, help="existing final_scene_set_v*.json (optional)")
    filt.add_argument("--policy", default=POLICY_COMPLETE_CASE, choices=["complete_case", "all_scene"])
    filt.add_argument("--unresolved-threshold", type=float, default=0.2)
    filt.add_argument("--id-map", dest="id_map", default=None)
    filt.add_argument("--seed", type=int, default=DEFAULT_SEED)

    # -- aggregate ---------------------------------------------------------
    agg = sub.add_parser("aggregate", help="main table, group tables, mechanism table and statistics")
    agg.add_argument("--judge", required=True, help="judge output directory")
    agg.add_argument("--checklist", required=True)
    agg.add_argument("--out", required=True, help="aggregate output directory")
    agg.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    agg.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    agg.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
    agg.add_argument("--final-scene-set", default=None, help="final_scene_set_v1/v2.json")
    agg.add_argument("--corrections", default=None, help="P1 corrections JSON to apply before aggregating")
    agg.add_argument("--seed", type=int, default=DEFAULT_SEED)
    agg.add_argument("--policy", default=POLICY_COMPLETE_CASE, choices=["complete_case", "all_scene"])
    agg.add_argument("--arms", nargs="*", default=None)
    agg.add_argument("--role", default="selected", choices=["selected", "draft", "repair", "single"])
    agg.add_argument("--id-map", dest="id_map", default=None)
    agg.add_argument("--report", default=None, help="Write aggregate summary markdown here")
    return parser


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------


def _print_lines(lines: Sequence[tuple[str, str]]) -> None:
    for label, value in lines:
        print(f"{label}: {value}", file=sys.stdout)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "judge":
            observer_config = ObserverConfig(
                model=args.model,
                endpoint=args.endpoint,
                temperature=0.0,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                display_condition=args.display_condition,
            )
            summary = run_judge(
                args.manifest,
                args.checklist,
                args.out,
                config=observer_config,
                api_key_file=args.api_key_file,
                mock=args.mock,
                mock_profile=args.mock_profile,
                dry_run=args.dry_run,
                workers=args.workers,
                repeats=args.repeats,
                rate_limit=args.rate_limit,
                arms=args.arms,
                p_ids=args.p_ids,
                limit=args.limit,
                skip_absent_downstream=not args.no_skip_absent,
                retry_missing=args.retry_missing,
                include_mechanism=args.include_mechanism,
                cache_only=args.cache_only,
                cache_dir=args.cache_dir,
                progress=lambda message: print(message, file=sys.stderr),
            )
            _print_lines(
                [
                    ("judge_out", args.out),
                    ("dry_run", str(bool(summary.get("dry_run")))),
                    ("n_slots", str(summary.get("n_slots"))),
                    ("n_unique_slots", str(summary.get("n_unique_slots"))),
                    ("n_calls", str(summary.get("n_calls"))),
                    ("n_cache_hits", str(summary.get("n_cache_hits"))),
                    ("n_cache_only_misses", str(summary.get("n_cache_only_misses", 0))),
                    ("n_missing", str(summary.get("n_missing"))),
                    ("n_selection_errors", str(summary.get("n_selection_errors"))),
                ]
            )
            return 0
        if args.command == "score":
            payload = run_score(
                args.judge,
                args.checklist,
                args.out,
                arms=args.arms,
                role=args.role,
                policy=args.policy,
                id_map_path=args.id_map,
            )
            _print_lines(
                [
                    ("score_out", args.out),
                    ("scene_scores", payload["scene_scores"]),
                    ("n_scenes", str(payload["n_scenes"])),
                ]
            )
            return 0
        if args.command == "filter":
            summary = run_filter(
                args.judge,
                load_checklist(args.checklist),
                args.out,
                report=args.report,
                corrections=args.corrections,
                final_scene_set=args.final_scene_set,
                policy=args.policy,
                unresolved_threshold=args.unresolved_threshold,
                id_map_path=args.id_map,
                seed=args.seed,
            )
            _print_lines(
                [
                    ("selector_consistency", summary["selector_consistency"]),
                    ("filtered_scenes", summary["filtered_scenes"]),
                    ("deleted_scenes_table", summary["deleted_scenes_table"]),
                    ("final_scene_set_v1", summary["final_scene_set_v1"]),
                    ("strict_scene_set_v1", summary["strict_scene_set_v1"]),
                    ("final_scene_set_v2", summary["final_scene_set_v2"] or "(none)"),
                    ("n_temp_delete", str(summary["summary"]["n_temp_delete"])),
                    ("n_strict_scenes", str(summary["summary"].get("n_strict_scenes", 0))),
                    ("n_needs_review", str(summary["summary"]["n_needs_review"])),
                ]
            )
            return 0
        if args.command == "aggregate":
            summary = run_aggregate(
                args.judge,
                load_checklist(args.checklist),
                args.out,
                final_scene_set=args.final_scene_set,
                corrections=args.corrections,
                bootstrap=args.bootstrap,
                permutations=args.permutations,
                groups=args.groups,
                seed=args.seed,
                id_map_path=args.id_map,
                policy=args.policy,
                arms=args.arms,
                role=args.role,
                report=args.report,
                progress=lambda message: print(message, file=sys.stderr),
            )
            _print_lines(
                [
                    ("aggregate_out", args.out),
                    ("main_table_csv", summary["main_table_csv"]),
                    ("main_table_tex", summary["main_table_tex"]),
                    ("contrasts_csv", summary["contrasts_csv"]),
                    ("mechanism_table_csv", summary["mechanism_table_csv"]),
                    ("summary_md", summary["summary"]),
                    ("n_analysis_scenes", str(summary["n_analysis_scenes"])),
                    ("n_all_scenes", str(summary["n_all_scenes"])),
                ]
            )
            for warning in summary.get("warnings") or []:
                print(f"warning: {warning}", file=sys.stderr)
            return 0
        parser.error(f"unknown command {args.command!r}")
    except ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
