"""Merge per-shard external-arm output roots into one root.

Generation is sharded over GPUs (``--shard i/n``), so each shard owns a
disjoint slice of P_ids and writes its own ``<arm>/images_manifest.jsonl``.
Judging and reporting expect the complete arm in one directory, so this
module concatenates the shard manifests, re-uses the (identical) prompt list
and folds the shard run metadata into one ``run_meta.json`` per arm.

The merged manifest keeps the *absolute* image paths of the shard that
produced each image, so the shard roots must stay in place until the judge
and ``export_eval`` have run.

Usage
-----
    python -m ext_baselines.merge_shards \\
        --shard-roots runs/ext268/s0 runs/ext268/s1 runs/ext268/s2 \\
        --merged runs/ext268/merged \\
        --arms pag prompt_enhancer visual_prompter
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import EXT_ARMS, EXT_LABELS, ensure_dir, read_jsonl, write_json, write_jsonl

META_VERSION = "ext-baselines-run-meta-v1"


def _shard_arm_dir(root: Path, arm: str) -> Path:
    return root / arm


def merge_arm(arm: str, shard_roots: list[Path], merged: Path) -> dict:
    rows: dict[str, dict] = {}
    duplicated: list[str] = []
    per_shard: dict[str, int] = {}
    prompt_rows: dict[str, dict] = {}
    deviations: list[str] = []
    protocol: dict = {}
    summaries: list[dict] = []
    records: list[dict] = []

    for root in shard_roots:
        arm_dir = _shard_arm_dir(root, arm)
        manifest = arm_dir / "images_manifest.jsonl"
        if not manifest.is_file():
            per_shard[str(root)] = 0
            continue
        shard_rows = read_jsonl(manifest)
        per_shard[str(root)] = len(shard_rows)
        for row in shard_rows:
            p_id = str(row.get("p_id") or "")
            if not p_id:
                continue
            if p_id in rows:
                duplicated.append(p_id)
                continue
            rows[p_id] = row
        for row in read_jsonl(arm_dir / "prompt.jsonl"):
            prompt_rows.setdefault(str(row.get("P_id") or ""), row)
        meta_path = arm_dir / "run_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not protocol and isinstance(meta.get("protocol"), dict):
                protocol = meta["protocol"]
            for text in meta.get("deviations") or []:
                if text not in deviations:
                    deviations.append(text)
            if isinstance(meta.get("summary"), dict):
                summaries.append(meta["summary"])
            for rec in meta.get("records") or []:
                records.append(rec)

    if not rows:
        raise SystemExit(f"[merge] no manifest rows for arm {arm!r} under {[str(r) for r in shard_roots]}")

    arm_out = merged / arm
    ensure_dir(arm_out)
    ordered = [rows[p_id] for p_id in sorted(rows)]
    write_jsonl(arm_out / "images_manifest.jsonl", ordered)
    write_jsonl(arm_out / "prompt.jsonl", [prompt_rows[k] for k in sorted(prompt_rows)])

    summary: dict = {}
    for part in summaries:
        for key, value in part.items():
            if isinstance(value, (int, float)):
                summary[key] = summary.get(key, 0) + value
    summary.setdefault("scenes", len(ordered))
    summary["shards"] = per_shard

    meta = {
        "version": META_VERSION,
        "arm": arm,
        "label": EXT_LABELS.get(arm, arm),
        "protocol": protocol,
        "deviations": deviations,
        "records": records,
        "summary": summary,
        "merged_from": [str(root) for root in shard_roots],
        "duplicates_dropped": duplicated,
    }
    write_json(arm_out / "run_meta.json", meta)
    return {"arm": arm, "scenes": len(ordered), "per_shard": per_shard, "duplicates": duplicated}


def run(*, shard_roots: list[Path], merged: Path, arms: list[str]) -> dict:
    ensure_dir(merged)
    report = {"merged": str(merged), "arms": {}}
    for arm in arms:
        report["arms"][arm] = merge_arm(arm, shard_roots, merged)
        print(
            f"[merge] {arm}: {report['arms'][arm]['scenes']} scenes "
            f"(per shard {report['arms'][arm]['per_shard']})",
            flush=True,
        )
    write_json(merged / "merge_report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-roots", nargs="+", required=True)
    parser.add_argument("--merged", required=True)
    parser.add_argument("--arms", nargs="+", default=list(EXT_ARMS))
    args = parser.parse_args(argv)
    run(
        shard_roots=[Path(p) for p in args.shard_roots],
        merged=Path(args.merged),
        arms=list(args.arms),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
