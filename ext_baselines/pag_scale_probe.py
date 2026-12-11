"""Probe PAG scales on SD3.5 Large for a handful of prompts and report image statistics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ext_baselines import sd3gen  # noqa: E402
from ext_baselines.common import load_config, normalized_prompt  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_sd3.json")
    ap.add_argument("--data-root", default="../Data_SD3X")
    ap.add_argument("--out", default="/tmp/pagprobe")
    ap.add_argument("--scales", nargs="*", type=float, default=[0.7, 1.0, 1.5, 2.0])
    ap.add_argument("--p-ids", nargs="*", default=["P0001", "P0008", "P0100"])
    ap.add_argument("--seed", type=int, default=201)
    args = ap.parse_args()

    config = load_config(args.config)
    prompts = {}
    with open(Path(args.data_root) / "full" / "prompt.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["P_id"] in args.p_ids:
                prompts[row["P_id"]] = normalized_prompt(row["prompt"])
    missing = [p for p in args.p_ids if p not in prompts]
    if missing:
        raise SystemExit(f"missing prompts {missing}")

    pipe = sd3gen.load_pipeline(config, pag=True)
    print("[probe]", sd3gen.probe(pipe), flush=True)

    for scale in args.scales:
        for p_id in args.p_ids:
            out = Path(args.out) / f"pag{scale:g}" / f"{p_id}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            res = sd3gen.generate_image(
                pipe,
                prompts[p_id],
                config,
                seed=args.seed,
                image_path=out,
                extra={"pag_scale": float(scale), "pag_adaptive_scale": 0.0},
            )
            arr = np.asarray(Image.open(out).convert("RGB")).astype(np.float32) / 255.0
            print(
                f"[probe] scale={scale:g} {p_id} mean={arr.mean():.3f} std={arr.std():.3f} "
                f"dropped={res['dropped_kwargs']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
