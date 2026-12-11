"""Main-table report driver for the GCAG main experiment (offline evaluation, k=1).

Reads a judge output directory, runs the aggregation stage and prints the main
table plus the paths of the generated artefacts.  This is the one-command entry
point used after the judge has finished::

    cd lsda-max
    python tools/report_main.py \
        --judge main-exp/judge/out \
        --checklist main-exp/frozen/checklist.json \
        --out results/main \
        --final-scene-set results/selector_consistency/final_scene_set_v2.json

Equivalent to ``python -m offline_eval aggregate ...`` with the experiment's
defaults (bootstrap 5000, permutation 10000, groups pilot240/lsda301).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow ``python tools/report_main.py``
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from offline_eval.aggregate import AggregateError, run_aggregate  # noqa: E402
from offline_eval.checklist import ChecklistError, load_checklist  # noqa: E402
from offline_eval.config import (  # noqa: E402
    DEFAULT_BOOTSTRAP,
    DEFAULT_GROUPS,
    DEFAULT_PERMUTATIONS,
    DEFAULT_SEED,
)
from offline_eval.filter import FilterError  # noqa: E402
from offline_eval.observer import ObserverError  # noqa: E402
from offline_eval.reporting import markdown_table  # noqa: E402
from offline_eval.results import ResultsError  # noqa: E402
from offline_eval.score import POLICY_COMPLETE_CASE  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python tools/report_main.py",
        description="Aggregate judge output into the GCAG main table and statistics.",
    )
    parser.add_argument("--judge", required=True, help="judge output directory")
    parser.add_argument("--checklist", required=True, help="frozen checklist JSON")
    parser.add_argument("--out", required=True, help="aggregate output directory")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
    parser.add_argument("--final-scene-set", default=None, help="final_scene_set_v1/v2.json")
    parser.add_argument("--corrections", default=None, help="P1 corrections JSON")
    parser.add_argument("--policy", default=POLICY_COMPLETE_CASE, choices=["complete_case", "all_scene"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--report", default=None, help="write the aggregate summary markdown here")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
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
            policy=args.policy,
            report=args.report,
            progress=lambda message: print(message, file=sys.stderr),
        )
    except (AggregateError, ChecklistError, FilterError, ObserverError, ResultsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    main_rows = summary.get("main") or []
    if main_rows:
        headers = [
            "Condition",
            "CFF-L (95% CI)",
            "CFF-U",
            "SRF-L",
            "Complete Entity",
            "Unresolved",
            "N",
        ]
        rows = []
        for row in main_rows:
            def pp(key: str) -> str:
                value = row.get(key)
                return "--" if value is None else f"{100.0 * float(value):.2f}"

            ci = ""
            ci_values = row.get("cff_l_ci") or [None, None]
            if len(ci_values) == 2 and ci_values[0] is not None and ci_values[1] is not None:
                ci = f" [{100.0 * float(ci_values[0]):.1f}, {100.0 * float(ci_values[1]):.1f}]"
            rows.append(
                [
                    row.get("label", row.get("arm", "")),
                    f"{pp('cff_l')}{ci}",
                    pp("cff_u"),
                    pp("srf_l"),
                    pp("complete_l"),
                    pp("unresolved_rate"),
                    row.get("n_scenes", "--"),
                ]
            )
        print(markdown_table(headers, rows))
    print()
    print(f"aggregate_out: {args.out}")
    print(f"main_table_csv: {summary.get('main_table_csv')}")
    print(f"main_table_tex: {summary.get('main_table_tex')}")
    print(f"contrasts_csv: {summary.get('contrasts_csv')}")
    print(f"mechanism_table_csv: {summary.get('mechanism_table_csv')}")
    print(f"summary_md: {summary.get('summary')}")
    print(f"n_analysis_scenes: {summary.get('n_analysis_scenes')}")
    print(f"n_all_scenes: {summary.get('n_all_scenes')}")
    for warning in summary.get("warnings") or []:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
