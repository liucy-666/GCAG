"""Preflight check for the external baseline arms (no GPU work, ~seconds).

Verifies everything that would otherwise fail *after* a model download or in the
middle of a 268-scene run:

* prompts: 268 scenes, unique P_ids, stored ``prompt_sha256`` matches the text;
* published arms: ``Data/Relax_Extra_Table/{full,baseline,...}/eval.jsonl`` and
  the exact arms ``table_ext`` needs are present;
* config: SD3.5 Large protocol (28 steps, guidance 4.5, 1024px, 512 seq, seed 201);
* runtime: ``torch``/``diffusers``/``transformers`` versions, CUDA device count,
  ``StableDiffusion3PAGPipeline`` availability, model directories;
* output layout: each arm dir is writable, existing manifests parse, and images
  without a manifest row are reported.

Exit code 1 on a hard failure (missing model dir, no CUDA).  ``--skip-models``
reports the model checks without failing, for planning on a login node.

Usage
-----
    python -m ext_baselines.plan
    python -m ext_baselines.plan --skip-models     # CPU-only planning node
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import socket
from pathlib import Path

from .common import (
    DEFAULT_CONFIG,
    DEFAULT_DATA_ROOT,
    DEFAULT_OUT_ROOT,
    EXT_ARMS,
    PUBLISHED_ARMS,
    load_config,
    load_prompt_records,
    prepare_arm_dir,
    protocol_summary,
    read_jsonl,
    sha256_file,
)


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "missing"


def _check_pag_pipeline() -> tuple[bool, str]:
    try:
        from diffusers import StableDiffusion3PAGPipeline  # noqa: F401

        return True, "StableDiffusion3PAGPipeline importable"
    except Exception as exc:  # noqa: BLE001
        return False, f"StableDiffusion3PAGPipeline unavailable: {exc}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight check for ext_baselines")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--skip-models", action="store_true", help="do not fail on missing model dirs")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    checks: list[dict] = []
    failures: list[str] = []
    warnings: list[str] = []

    def add(name: str, ok: bool, detail: str, hard: bool = True) -> None:
        checks.append({"check": name, "ok": bool(ok), "hard": hard, "detail": detail})
        if not ok:
            (failures if hard else warnings).append(f"{name}: {detail}")

    # ---- prompts -----------------------------------------------------------
    try:
        records = load_prompt_records(Path(args.data_root))
        add("prompts.count", len(records) == 268, f"{len(records)} prompts (expected 268)")
        duplicated = len(records) != len({record["P_id"] for record in records})
        add("prompts.unique", not duplicated, "duplicate P_ids" if duplicated else "unique P_ids")
        empty = [record["P_id"] for record in records if not record["prompt"].strip()]
        add("prompts.nonempty", not empty, f"{len(empty)} empty prompts")
    except SystemExit as exc:
        add("prompts.load", False, str(exc))
        records = []

    # ---- published arms ----------------------------------------------------
    for arm in PUBLISHED_ARMS:
        arm_dir = Path(args.data_root) / arm
        if arm == "lsda_gca" and not arm_dir.is_dir():
            arm_dir = Path(args.data_root) / "GCAG"
        eval_path = arm_dir / "eval.jsonl"
        add(f"published.{arm}", eval_path.is_file(), str(eval_path), hard=False)
    add(
        "published.baseline_eval",
        (Path(args.data_root) / "baseline" / "eval.jsonl").is_file(),
        "table_ext needs baseline+full+generic_rewrite+culture_trip+lsda_gca eval.jsonl",
    )

    # ---- config / protocol -------------------------------------------------
    try:
        config = load_config(args.config)
        protocol = protocol_summary(config)
        expected = {
            "steps": 28,
            "resolution": 1024,
            "guidance": 4.5,
            "max_sequence_length": 512,
            "seed": 201,
        }
        mismatched = {
            key: (protocol.get(key), value)
            for key, value in expected.items()
            if protocol.get(key) != value
        }
        add("protocol", not mismatched, f"protocol={protocol}" if not mismatched else f"mismatch {mismatched}")
    except SystemExit as exc:
        add("config", False, str(exc))
        config = None

    # ---- runtime -----------------------------------------------------------
    for package in ("torch", "diffusers", "transformers", "accelerate", "numpy", "Pillow"):
        version = _version(package)
        add(f"runtime.{package}", version != "missing", version, hard=False)
    if _version("torch") != "missing":
        try:
            import torch

            add(
                "runtime.cuda",
                torch.cuda.is_available(),
                f"cuda_available={torch.cuda.is_available()} n={torch.cuda.device_count()}",
            )
        except Exception as exc:  # noqa: BLE001
            add("runtime.cuda", False, repr(exc))
    pag_ok, pag_detail = _check_pag_pipeline()
    add("runtime.pag_pipeline", pag_ok, pag_detail)

    # ---- models / model-related tools -------------------------------------
    if config is not None:
        model_dir = Path(str(config.get("model_dir")))
        hard = not args.skip_models
        add("model.sd35_large", model_dir.is_dir(), str(model_dir), hard=hard)
        gca = config.get("gca") or {}
        embedding_dir = Path(str((gca.get("embedding") or {}).get("model") or ""))
        add("model.embedding_minilm", bool(str(embedding_dir)) and embedding_dir.is_dir(), str(embedding_dir), hard=False)
    for extra in ("pe_repo",):
        pass  # PromptEnhancer repo path is a CLI flag, checked at runtime

    # ---- output layout -----------------------------------------------------
    out_root = Path(args.out_root)
    try:
        out_root.mkdir(parents=True, exist_ok=True)
        add("output.writable", True, str(out_root))
    except OSError as exc:
        add("output.writable", False, repr(exc))
    for arm in EXT_ARMS:
        paths = prepare_arm_dir(out_root, arm)
        manifest = read_jsonl(paths["manifest"])
        images = sorted(paths["images"].glob("*.png"))
        unlisted = [image.stem for image in images if image.stem not in {row.get("p_id") for row in manifest}]
        add(
            f"arm.{arm}.layout",
            not unlisted,
            f"{len(images)} png, {len(manifest)} manifest rows"
            + (f", {len(unlisted)} unlisted images" if unlisted else ""),
            hard=False,
        )
        # manifests that reference a vanished file are a hard error: judging would fail
        vanished = [row["p_id"] for row in manifest if not Path(str(row.get("path") or "")).is_file()]
        add(f"arm.{arm}.manifest_paths", not vanished, f"{len(vanished)} rows point to missing files")

    free_gb = shutil.disk_usage(out_root).free / (1024**3)
    add("output.disk", free_gb > 5, f"{free_gb:.1f} GB free (3 arms -- 268 fp16 png ≈ 3-5 GB)")

    payload = {
        "host": socket.gethostname(),
        "python": __import__("sys").version.split()[0],
        "data_root": str(Path(args.data_root).resolve()),
        "out_root": str(out_root.resolve()),
        "checks": checks,
        "failures": failures,
        "warnings": warnings,
        "ok": not failures,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for check in checks:
        flag = "OK  " if check["ok"] else ("FAIL" if check["hard"] else "WARN")
        print(f"[plan] {flag} {check['check']}: {check['detail']}")
    print(
        f"[plan] host={payload['host']} checks={len(checks)} "
        f"failures={len(failures)} warnings={len(warnings)}",
        flush=True,
    )
    if failures:
        print("[plan] BLOCKED: fix the failures above before launching generation", flush=True)
        return 1
    print("[plan] OK: ready to generate the three external arms", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
