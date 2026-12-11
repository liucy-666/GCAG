"""Offline self-test for the reporting pipeline (no GPU, no API, ~5 s).

It does not run any model.  It builds a *synthetic* subset of the published
export in a temp dir:

* the 24 published scenes are copied verbatim from
  ``Data/Relax_Extra_Table`` (all six published arms);
* three fake external arms are derived from ``full`` by deterministically
  downgrading some verdicts, so every code path of ``export_eval`` /
  ``table_ext`` (status propagation, frozen inventory, bootstrap, contrasts,
  dimension denominators, LaTeX rendering) is exercised with realistic data.

Then ``table_ext.run`` is executed against that temp tree and the outputs are
asserted.  Run it after changing any metric code:

    python -m ext_baselines.selftest
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from .common import DEFAULT_DATA_ROOT, DEFAULT_OUT_ROOT, PUBLISHED_ARMS, read_jsonl, write_jsonl

SUBSET = 24
EXT_ARMS = ("pag", "prompt_enhancer", "visual_prompter")


def _downgrade(slots: list[dict], *, every: int, target: str) -> list[dict]:
    """Downgrade the first ``satisfied`` verdict of every ``every``-th slot."""
    out: list[dict] = []
    counter = 0
    for slot in slots:
        clone = dict(slot)
        if clone.get("verdict") == "satisfied":
            counter += 1
            if counter % every == 0:
                clone["verdict"] = target
                clone["reason"] = f"selftest_{target}"
        out.append(clone)
    return out


def build_synthetic_tree(data_root: Path, tmp: Path) -> tuple[Path, Path]:
    synthetic_data = tmp / "data"
    synthetic_data.mkdir(parents=True, exist_ok=True)
    full_rows = read_jsonl(data_root / "full" / "eval.jsonl")
    pids = sorted({row["P_id"] for row in full_rows})[:SUBSET]
    for arm in PUBLISHED_ARMS:
        arm_dir = data_root / arm
        if arm == "lsda_gca" and not arm_dir.is_dir():
            arm_dir = data_root / "GCAG"
        rows = [row for row in read_jsonl(arm_dir / "eval.jsonl") if row["P_id"] in pids]
        target = synthetic_data / arm
        target.mkdir(parents=True, exist_ok=True)
        write_jsonl(target / "eval.jsonl", rows)

    out_root = tmp / "out"
    permutations = {
        "pag": (7, "unresolved"),
        "prompt_enhancer": (5, "not_satisfied"),
        "visual_prompter": (11, "unresolved"),
    }
    for arm, (every, target) in permutations.items():
        arm_dir = out_root / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for row in read_jsonl(data_root / "full" / "eval.jsonl"):
            if row["P_id"] not in pids:
                continue
            clone = {
                **row,
                "arm": arm,
                "image_sha256": f"selftest-{arm}-{row['image_sha256'][:12]}",
                "slots": [slot for slot in _downgrade(row["slots"], every=every, target=target)],
            }
            rows.append(clone)
        write_jsonl(arm_dir / "eval.jsonl", rows)
        (arm_dir / "run_meta.json").write_text(
            json.dumps(
                {
                    "version": "ext-baselines-run-meta-v1",
                    "arm": arm,
                    "deviations": ["synthetic selftest data"],
                    "summary": {"generated": SUBSET, "seconds_total": 3600.0},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return synthetic_data, out_root


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Offline self-test of the reporting pipeline")
    parser.add_argument(
        "--tmp",
        default=str(Path(DEFAULT_OUT_ROOT) / "_selftest"),
        help="scratch dir inside the workspace (default output/external_baselines/_selftest)",
    )
    args = parser.parse_args(argv)

    repo = Path(__file__).resolve().parents[1]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from ext_baselines import table_ext

    data_root = Path(DEFAULT_DATA_ROOT)
    if not (data_root / "full" / "eval.jsonl").is_file():
        print(f"[selftest] SKIP: published export not found at {data_root}")
        return 0

    tmp = Path(args.tmp).resolve()
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        synthetic_data, synthetic_out = build_synthetic_tree(data_root, tmp)
        report = table_ext.run(
            data_root=synthetic_data,
            out_root=synthetic_out,
            out_dir=tmp / "build",
            arms=list(EXT_ARMS),
        )
        assert report["n_scenes"] == SUBSET, report["n_scenes"]
        assert report["n_slots_inventory"] > 0
        assert set(report["contrasts"]) == {f"{arm}_vs_{ref}" for arm in EXT_ARMS for ref in ("full", "lsda_gca")}
        assert all("q_bh" in contrast for contrast in report["contrasts"].values())
        for dimension in table_ext.DIMENSIONS:
            assert dimension in report["dimensions"], dimension
        for arm in EXT_ARMS:
            assert arm in report["arms"]
            assert 0.0 <= report["coverage"][arm]["share"] <= 1.0
        for name in ("external_summary.json", "external_summary.md", "external_baselines.tex",
                     "external_dimensions.tex", "external_cost.tex", "external_per_scene.csv"):
            path = tmp / "build" / name
            assert path.is_file() and path.stat().st_size > 0, name
        summary = json.loads((tmp / "build" / "external_summary.json").read_text(encoding="utf-8"))
        assert summary["n_scenes"] == SUBSET
        markdown = (tmp / "build" / "external_summary.md").read_text(encoding="utf-8")
        assert "VisualPrompter (ext.)" in markdown
        print(f"[selftest] PASS: {SUBSET} scenes, {len(report['arms'])} arms, "
              f"{len(report['contrasts'])} contrasts, tables rendered")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
