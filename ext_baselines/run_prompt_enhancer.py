"""Arm ``prompt_enhancer``: PromptEnhancer (CVPR 2026, Tencent Hunyuan) on SD 3.5 Large.

Why this arm
------------
PromptEnhancer is the *pure prompt-optimisation* baseline: an LLM rewrites the
user prompt (chain-of-thought structured rewriting that preserves intent) and
the frozen SD 3.5 Large sampler then renders the rewritten text.  It is
text-level, hence backbone agnostic, and the authors publish code + weights
(7B and 32B; GGUF for CPU/low-VRAM).

Two-stage, resumable design
---------------------------
Rewriting and diffusion are separated so the two big models never have to be
resident at the same time:

    python -m ext_baselines.run_prompt_enhancer --stage rewrite   # LLM only
    python -m ext_baselines.run_prompt_enhancer --stage generate  # SD3.5 only

``--stage all`` runs both.  Rewrites are cached in
``<out>/prompt_enhancer/work/rewrites.jsonl``; generated images are skipped on
rerun unless ``--force``.

Deviation (recorded in run_meta.json)
-------------------------------------
``temperature=0`` — the repository's own default — instead of the paper's 0.7, so
the measured arm is deterministic and identical for every scene;
``--temperature`` overrides it.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path

# see run_visual_prompter: without the Triton native-JIT disable, Qwen/Hunyuan
# generate on torch 2.13 dies compiling cuda_utils.c (missing Python.h).
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

from .common import (
    DEFAULT_CONFIG,
    DEFAULT_DATA_ROOT,
    DEFAULT_OUT_ROOT,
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
    sha256_text,
    write_jsonl,
    write_prompts,
    write_run_meta,
)

ARM = "prompt_enhancer"


def _load_enhancer(repo: str, model_dir: str, device_map: str):
    repo_path = Path(repo).resolve()
    module_path = repo_path / "inference" / "prompt_enhancer.py"
    if not module_path.is_file():
        raise SystemExit(
            f"PromptEnhancer repo not found at {repo_path} "
            "(expected inference/prompt_enhancer.py; clone "
            "https://github.com/Hunyuan-PromptEnhancer/PromptEnhancer there)"
        )
    sys.path.insert(0, str(repo_path))
    module = importlib.import_module("inference.prompt_enhancer")
    enhancer = module.HunyuanPromptEnhancer(
        models_root_path=str(Path(model_dir).resolve()), device_map=device_map
    )
    try:
        sys_prompt = inspect.signature(enhancer.predict).parameters["sys_prompt"].default
    except (KeyError, TypeError, ValueError):
        sys_prompt = ""
    return enhancer, sys_prompt


def _enhance(enhancer, text: str, *, temperature, top_p, max_new_tokens, sys_prompt: str) -> str:
    """Generate one rewritten prompt.

    The released ``predict`` moves ``apply_chat_template(..., return_tensors="pt")``
    straight into ``model.generate``, which breaks on transformers >= 5 where the
    template returns a ``BatchEncoding`` instead of a tensor; the repo swallows
    that exception and silently returns the *original* prompt, which would make
    this arm indistinguishable from FULL.  We reproduce the same chat template
    and answer parsing but unwrap ``input_ids`` ourselves and let real errors
    surface instead of degrading to a no-op.
    """
    import torch

    tokenizer = enhancer.tokenizer
    model = enhancer.model
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": text},
    ]
    kwargs = {"tokenize": True, "add_generation_prompt": True, "return_tensors": "pt"}
    try:
        encoded = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        encoded = tokenizer.apply_chat_template(messages, **kwargs)
    input_ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    if hasattr(input_ids, "keys"):
        input_ids = input_ids["input_ids"]
    try:
        device = next(model.parameters()).device
    except StopIteration:  # pragma: no cover - defensive
        device = "cuda"
    input_ids = input_ids.to(device)
    do_sample = float(temperature) > 0
    with torch.inference_mode():
        outputs = model.generate(
            input_ids,
            max_new_tokens=int(max_new_tokens),
            do_sample=do_sample,
            temperature=float(temperature) if do_sample else None,
            top_p=float(top_p) if do_sample else None,
        )
    new_tokens = outputs[0][input_ids.shape[-1] :]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    matches = re.findall(r"<answer>(.*?)</answer>", decoded, re.DOTALL)
    if matches:
        result = matches[0].strip()
    else:
        result = re.sub(r"<think>[\s\S]*?</think>", "", decoded).strip()
    if not result:
        raise ValueError("enhancer produced an empty prompt")
    if result == text:
        raise ValueError("enhancer returned the input unchanged")
    return result


def _as_prompt_text(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("prompt", "rewritten_prompt", "text", "response", "output"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        raise SystemExit(f"cannot find rewritten prompt in enhancer output: {value!r}")
    if isinstance(value, (list, tuple)) and value:
        return _as_prompt_text(value[0])
    raise SystemExit(f"unexpected enhancer output type: {type(value)!r}")


def stage_rewrite(args, records: list[dict]) -> list[dict]:
    paths = prepare_arm_dir(args.out_root, ARM)
    rewrites_path = paths["work"] / "rewrites.jsonl"
    cached = {row["P_id"]: row for row in read_jsonl(rewrites_path)}
    enhancer, sys_prompt = _load_enhancer(args.pe_repo, args.pe_model, args.device_map)
    rows: list[dict] = []
    started = time.time()
    for index, record in enumerate(records, start=1):
        p_id = record["P_id"]
        old = cached.get(p_id)
        if old and old.get("output") and not args.force:
            rows.append(old)
            continue
        prompt = normalized_prompt(record["prompt"])
        begin = time.time()
        try:
            raw = _enhance(
                enhancer,
                prompt,
                temperature=float(args.temperature),
                top_p=float(args.top_p),
                max_new_tokens=int(args.max_new_tokens),
                sys_prompt=sys_prompt,
            )
            output = _as_prompt_text(raw)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001 - one bad scene must not kill 268
            print(f"[prompt_enhancer] {p_id} rewrite failed: {exc}", file=sys.stderr, flush=True)
            rows.append({"P_id": p_id, "input": prompt, "output": "", "error": repr(exc)})
            write_jsonl(rewrites_path, rows)
            continue
        row = {
            "P_id": p_id,
            "input": prompt,
            "input_sha256": sha256_text(prompt),
            "output": output,
            "output_sha256": sha256_text(output),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "max_new_tokens": int(args.max_new_tokens),
            "seconds": round(time.time() - begin, 2),
        }
        rows.append(row)
        write_jsonl(rewrites_path, rows)
        print(
            f"[prompt_enhancer] rewrite {index}/{len(records)} {p_id} "
            f"{len(prompt.split())}w -> {len(output.split())}w",
            flush=True,
        )
    write_jsonl(rewrites_path, rows)
    print(f"[prompt_enhancer] rewrites done in {time.time() - started:.0f}s", flush=True)
    return rows


def stage_generate(args, records: list[dict], rewrites: list[dict] | None = None) -> int:
    from . import sd3gen

    config = load_config(args.config)
    paths = prepare_arm_dir(args.out_root, ARM)
    write_prompts(paths, ARM, records)
    rewrite_by_pid = {row["P_id"]: row for row in (rewrites or read_jsonl(paths["work"] / "rewrites.jsonl"))}
    seed = int(config["seeds"][0])
    pipe = sd3gen.load_pipeline(config)
    manifest: list[dict] = []
    scene_records: list[dict] = []
    generated = skipped = failed = 0
    started = time.time()
    for index, record in enumerate(records, start=1):
        p_id = record["P_id"]
        rewrite = rewrite_by_pid.get(p_id) or {}
        prompt = normalized_prompt(rewrite.get("output") or "")
        if not prompt:
            # fall back to the untouched prompt so the scene set stays complete,
            # but flag it: an empty rewrite means the arm was not applied here.
            prompt = normalized_prompt(record["prompt"])
            failed += 1
            print(f"[prompt_enhancer] WARNING {p_id}: empty rewrite, using original", file=sys.stderr, flush=True)
        image_path = paths["images"] / f"{p_id}.png"
        if image_path.is_file() and not args.force:
            skipped += 1
            previous = {row["p_id"]: row["sha256"] for row in read_jsonl(paths["manifest"])}
            manifest.append(
                manifest_row(
                    p_id=p_id,
                    scene_id=record.get("scene_id", ""),
                    arm=ARM,
                    image_path=image_path,
                    image_sha256=previous.get(p_id, ""),
                    seed=seed,
                    resolution=int(config["resolution"]),
                    extra={"rewrite_sha256": sha256_text(prompt)},
                )
            )
            scene_records.append({"p_id": p_id, "status": "skipped_existing"})
            continue
        begin = time.time()
        result = sd3gen.generate_image(pipe, prompt, config, seed=seed, image_path=image_path)
        elapsed = round(time.time() - begin, 2)
        generated += 1
        manifest.append(
            manifest_row(
                p_id=p_id,
                scene_id=record.get("scene_id", ""),
                arm=ARM,
                image_path=image_path,
                image_sha256=result["image_sha256"],
                seed=seed,
                resolution=int(config["resolution"]),
                extra={"rewrite_sha256": sha256_text(prompt)},
            )
        )
        scene_records.append({"p_id": p_id, "status": "ok", "seconds": elapsed})
        write_jsonl(paths["manifest"], manifest)
        print(f"[prompt_enhancer] gen {index}/{len(records)} {p_id} {elapsed}s", flush=True)

    write_jsonl(paths["manifest"], manifest)
    write_run_meta(
        paths,
        arm=ARM,
        protocol=protocol_summary(config),
        deviations=[
            "PromptEnhancer 7B (tencent/HunyuanImage-2.1/reprompt) rewrites the FULL prompt "
            "offline; the frozen SD3.5 sampler then renders the rewritten text",
            f"temperature={args.temperature} (repo default 0, paper reports 0.7) for deterministic "
            "per-scene comparison",
            f"top_p={args.top_p}, max_new_tokens={args.max_new_tokens}; pure text mode "
            "(no reference image, no img2img PromptEnhancer)",
            "Empty/failed rewrites fall back to the original prompt and are counted in "
            "run_meta.summary.empty_rewrites",
        ],
        records=scene_records,
        summary={
            "generated": generated,
            "skipped_existing": skipped,
            "empty_rewrites": failed,
            "seconds_total": round(time.time() - started, 1),
            "rewrites_used": sum(1 for row in rewrite_by_pid.values() if row.get("output")),
        },
    )
    print(
        f"[prompt_enhancer] done: generated={generated} skipped={skipped} empty={failed}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PromptEnhancer external baseline arm")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--stage", choices=["rewrite", "generate", "all"], default="all")
    parser.add_argument("--pe-repo", default=str(Path.home() / "tools" / "PromptEnhancer"))
    parser.add_argument("--pe-model", default=str(Path.home() / "models" / "promptenhancer-7b"))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard", default=None, help="run one shard, e.g. 0/3 (disjoint P_id split)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    register_ext_arms()
    records = load_prompt_records(args.data_root)
    if args.limit:
        records = records[: args.limit]
    records = select_shard(records, parse_shard(args.shard))
    print(f"[prompt_enhancer] shard={args.shard or 'all'} scenes={len(records)}", flush=True)
    rewrites = stage_rewrite(args, records) if args.stage in {"rewrite", "all"} else None
    if args.stage in {"generate", "all"}:
        return stage_generate(args, records, rewrites)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
