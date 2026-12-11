"""Arm ``pag``: Perturbed-Attention Guidance (Go et al., ECCV 2024) on SD 3.5 Large.

Why this arm
------------
PAG is the attention-intervention baseline: it is training-free, it perturbs
the self/cross attention maps of the MMDiT to synthesise a degraded guidance
branch, and it is shipped by the pinned ``diffusers`` release
(``StableDiffusion3PAGPipeline``).  Prompt and sampler stay frozen, so the arm
isolates "attention guidance" as the only difference against FULL.

Protocol notes
--------------
* prompt: identical to the ``full`` arm of the same P_id;
* sampling: fp16, 1024px, 28 steps, guidance 4.5, max_sequence_length 512,
  seed 201, one final image per scene;
* cost: the PAG branch roughly doubles the number of transformer forward
  passes per step (recorded in ``run_meta.json`` as ``nfe_multiplier``);
* the attention-capture machinery of GCAG is intentionally NOT instantiated.

Usage
-----
    python -m ext_baselines.run_pag --probe
    python -m ext_baselines.run_pag --limit 2           # smoke test
    python -m ext_baselines.run_pag                     # all 268 scenes
"""

from __future__ import annotations

import argparse
import inspect
import sys
import time
from pathlib import Path

from .common import (
    DEFAULT_CONFIG,
    DEFAULT_DATA_ROOT,
    DEFAULT_OUT_ROOT,
    ensure_dir,
    load_config,
    load_prompt_records,
    manifest_row,
    normalized_prompt,
    parse_shard,
    prepare_arm_dir,
    protocol_summary,
    read_jsonl,
    register_ext_arms,
    select_shard,
    write_jsonl,
    write_prompts,
    write_run_meta,
)

ARM = "pag"


def _pag_extra(args, pipe=None) -> dict[str, float]:
    """PAG kwargs, named for the installed diffusers version.

    diffusers <= 0.35 calls the adaptive scale ``pag_adaptive``; newer releases
    (tested: 0.36, 0.39) call it ``pag_adaptive_scale``.  Sending the wrong name
    would be silently dropped and the arm would degenerate to plain SD3.5, so the
    name is resolved from the pipeline signature and asserted by the caller.
    """
    extra: dict[str, float] = {"pag_scale": float(args.pag_scale)}
    names: set[str] = set()
    if pipe is not None:
        try:
            parms = inspect.signature(pipe.__call__).parameters
            names = set(parms)
        except (TypeError, ValueError):
            names = set()
    key = "pag_adaptive_scale" if (not names or "pag_adaptive_scale" in names) else "pag_adaptive"
    extra[key] = float(args.pag_adaptive)
    return extra


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PAG external baseline arm (SD 3.5 Large)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--pag-scale", type=float, default=3.0, help="PAG guidance scale (paper default 3.0 for SDXL U-Net)")
    parser.add_argument("--pag-adaptive", type=float, default=0.0, help="PAG adaptive scale (paper default 0.0)")
    parser.add_argument(
        "--pag-applied-layers",
        default="blocks.13",
        help="MMDiT blocks that receive PAG processors (diffusers SD3 reference: blocks.13; "
        "the pipeline default blocks.1 destroys SD3.5 content)",
    )
    parser.add_argument("--limit", type=int, default=None, help="first N scenes only (smoke test)")
    parser.add_argument("--shard", default=None, help="run one shard, e.g. 0/3 (disjoint P_id split)")
    parser.add_argument("--force", action="store_true", help="regenerate images that already exist")
    parser.add_argument("--probe", action="store_true", help="load the pipeline and print API facts, then exit")
    args = parser.parse_args(argv)

    register_ext_arms()
    config = load_config(args.config)
    records = load_prompt_records(args.data_root)
    if args.limit:
        records = records[: args.limit]
    records = select_shard(records, parse_shard(args.shard))
    print(f"[pag] shard={args.shard or 'all'} scenes={len(records)}", flush=True)

    from . import sd3gen

    applied = [part.strip() for part in str(args.pag_applied_layers).split(",") if part.strip()]
    if not applied:
        applied = ["blocks.13"]
    print(f"[pag] loading SD3.5 Large (PAG pipeline) from {config['model_dir']} layers={applied}", flush=True)
    pipe = sd3gen.load_pipeline(config, pag=True, pag_applied_layers=applied)

    if args.probe:
        import json

        facts = sd3gen.probe(pipe)
        facts.update(
            {
                "pag_scale": args.pag_scale,
                "pag_adaptive": args.pag_adaptive,
                "pag_applied_layers": applied,
                "protocol": protocol_summary(config),
            }
        )
        print(json.dumps(facts, ensure_ascii=False, indent=2), flush=True)
        return 0

    paths = prepare_arm_dir(args.out_root, ARM)
    write_prompts(paths, ARM, records)
    extra = _pag_extra(args, pipe)
    extra_brief = {
        "pag_scale": extra["pag_scale"],
        "pag_adaptive": float(args.pag_adaptive),
        "pag_applied_layers": applied,
    }
    seed = int(config["seeds"][0])
    started = time.time()
    manifest: list[dict] = []
    scene_records: list[dict] = []
    generated = skipped = 0

    for index, record in enumerate(records, start=1):
        p_id = record["P_id"]
        prompt = normalized_prompt(record["prompt"])
        image_path = paths["images"] / f"{p_id}.png"
        if image_path.is_file() and not args.force:
            skipped += 1
            image_sha = read_jsonl(paths["manifest"])
            sha_lookup = {row["p_id"]: row["sha256"] for row in image_sha}
            manifest.append(
                manifest_row(
                    p_id=p_id,
                    scene_id=record.get("scene_id", ""),
                    arm=ARM,
                    image_path=image_path,
                    image_sha256=sha_lookup.get(p_id, ""),
                    seed=seed,
                    resolution=int(config["resolution"]),
                    extra=extra_brief,
                )
            )
            scene_records.append({"p_id": p_id, "status": "skipped_existing"})
            continue

        begin = time.time()
        result = sd3gen.generate_image(
            pipe, prompt, config, seed=seed, image_path=image_path, extra=extra
        )
        elapsed = round(time.time() - begin, 2)
        generated += 1
        if result["dropped_kwargs"]:
            raise SystemExit(
                f"pipeline ignored PAG kwargs {result['dropped_kwargs']} - this run would "
                "silently be a plain SD3.5 run. Stop and run --probe."
            )
        manifest.append(
            manifest_row(
                p_id=p_id,
                scene_id=record.get("scene_id", ""),
                arm=ARM,
                image_path=image_path,
                image_sha256=result["image_sha256"],
                seed=seed,
                resolution=int(config["resolution"]),
                extra=extra_brief,
            )
        )
        scene_records.append(
            {"p_id": p_id, "status": "ok", "seconds": elapsed, "image_sha256": result["image_sha256"]}
        )
        write_jsonl(paths["manifest"], manifest)
        status = f"[pag] {index}/{len(records)} {p_id} {elapsed}s"
        print(status, flush=True)

    write_jsonl(paths["manifest"], manifest)
    processors = sd3gen.pag_processors(pipe)
    pag_loaded = any("pag" in name.lower() for name in processors)
    if generated and not pag_loaded:
        print(
            "[pag] note: PAG installs its attention processors inside __call__ "
            "and restores the original ones afterwards, so seeing stock processors "
            f"here is expected; processors={processors}.",
            file=sys.stderr,
            flush=True,
        )
    write_run_meta(
        paths,
        arm=ARM,
        protocol=protocol_summary(config),
        deviations=[
            "PAG applied through diffusers StableDiffusion3PAGPipeline "
            f"(pag_scale={extra['pag_scale']}, pag_adaptive={float(args.pag_adaptive)}, "
            f"pag_applied_layers={applied}); "
            "the scale/layer pair follows the diffusers SD3 reference example "
            "(blocks.13 + 0.7), a declared deviation from the PAG paper's SDXL U-Net "
            "default of 3.0 because the MMDiT port is implemented by diffusers rather "
            "than by the authors; no per-scene tuning on the evaluation set",
            "Cost: the perturbed branch adds transformer passes; NFE multiplier is not 1",
            "No attention capture / trajectory recording in this arm (guidance only)",
        ],
        records=scene_records,
        summary={
            "generated": generated,
            "skipped_existing": skipped,
            "seconds_total": round(time.time() - started, 1),
            "pag_processors_after_load": processors,
            "pag_processor_active": pag_loaded,
            "dropped_kwargs": [],
        },
    )
    print(f"[pag] done: generated={generated} skipped={skipped}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
