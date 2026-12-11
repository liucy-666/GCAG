"""Run the whole external-baseline pipeline on the GPU node, in order.

Stages are resumable and idempotent: generation skips existing images, the
judge reuses its cache, ``export_eval`` and ``table_ext`` only read files.  A
failure stops the pipeline (``set -e`` semantics) so a broken PAG run cannot
silently produce a table.

    python -m ext_baselines.run_all --step generate
    python -m ext_baselines.run_all --step judge --checklist /path/checklist_frozen_v1.json
    python -m ext_baselines.run_all --step report
    python -m ext_baselines.run_all --step all --checklist ...

Judge cost: 3 arms x ~3,200 requirement slots = ~9,600 VLM calls; the cache is
shared by image sha, so identical images are judged once.  Run with
``--limit`` on a handful of scenes first and compare the numbers against the
published table as a smoke test.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from .common import DEFAULT_CONFIG, DEFAULT_DATA_ROOT, DEFAULT_OUT_ROOT, EXT_ARMS


def _run(command: list[str], *, dry_run: bool) -> None:
    printable = " ".join(shlex.quote(part) for part in command)
    print(f"[run_all] $ {printable}", flush=True)
    if dry_run:
        return
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise SystemExit(f"command failed ({result.returncode}): {printable}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="External baselines: full pipeline")
    parser.add_argument(
        "--step",
        choices=["generate", "judge", "report", "all"],
        default="all",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--checklist", default=None, help="frozen checklist json (judge step)")
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument("--judge-workers", type=int, default=64)
    parser.add_argument("--workers", type=int, default=None, help="generation worker count (unused, GPU-bound)")
    parser.add_argument("--limit", type=int, default=None, help="first N scenes only (smoke test)")
    parser.add_argument("--skip-plan", action="store_true")
    parser.add_argument("--skip-pag", action="store_true")
    parser.add_argument("--skip-prompt-enhancer", action="store_true")
    parser.add_argument("--skip-visual-prompter", action="store_true")
    parser.add_argument("--pe-repo", default=str(Path.home() / "PromptEnhancer"))
    parser.add_argument("--pe-model", default=str(Path.home() / "models" / "promptenhancer-7b"))
    parser.add_argument("--llm-model", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--vlm-model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    base = [sys.executable, "-m"]
    common_generation = [
        "--config",
        args.config,
        "--data-root",
        args.data_root,
        "--out-root",
        args.out_root,
    ]

    if args.step in ("generate", "all"):
        if not args.skip_plan:
            _run(base + ["ext_baselines.plan", "--config", args.config,
                         "--data-root", args.data_root, "--out-root", args.out_root], dry_run=args.dry_run)
        if not args.skip_pag:
            command = base + ["ext_baselines.run_pag", *common_generation]
            if args.limit:
                command += ["--limit", str(args.limit)]
            _run(command, dry_run=args.dry_run)
        if not args.skip_prompt_enhancer:
            command = base + [
                "ext_baselines.run_prompt_enhancer",
                "--stage",
                "all",
                *common_generation,
                "--pe-repo",
                args.pe_repo,
                "--pe-model",
                args.pe_model,
            ]
            if args.limit:
                command += ["--limit", str(args.limit)]
            _run(command, dry_run=args.dry_run)
        if not args.skip_visual_prompter:
            command = base + [
                "ext_baselines.run_visual_prompter",
                "--stage",
                "all",
                *common_generation,
                "--llm-model",
                args.llm_model,
                "--vlm-model",
                args.vlm_model,
            ]
            if args.limit:
                command += ["--limit", str(args.limit)]
            _run(command, dry_run=args.dry_run)

    if args.step in ("judge", "all"):
        if not args.checklist:
            raise SystemExit("--checklist is required for the judge step")
        manifests = [str(Path(args.out_root) / arm / "images_manifest.jsonl") for arm in EXT_ARMS]
        command = base + [
            "ext_baselines.judge_ext",
            "judge",
            "--manifest",
            *manifests,
            "--checklist",
            str(Path(args.checklist).resolve()),
            "--out",
            str(Path(args.out_root) / "judge"),
            "--workers",
            str(args.judge_workers),
            "--include-mechanism",
        ]
        if args.api_key_file:
            command += ["--api-key-file", args.api_key_file]
        _run(command, dry_run=args.dry_run)

    if args.step in ("report", "all"):
        if not args.checklist:
            raise SystemExit("--checklist is required for the report step")
        command = base + [
            "ext_baselines.export_eval",
            "--judge",
            str(Path(args.out_root) / "judge"),
            "--checklist",
            str(Path(args.checklist).resolve()),
            "--out-root",
            args.out_root,
        ]
        _run(command, dry_run=args.dry_run)
        _run(
            base
            + [
                "ext_baselines.table_ext",
                "--data-root",
                args.data_root,
                "--out-root",
                args.out_root,
            ],
            dry_run=args.dry_run,
        )
        print(f"[run_all] tables: {Path(args.out_root) / 'build'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
