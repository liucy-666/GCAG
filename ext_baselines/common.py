"""Shared plumbing for the three external baseline arms.

Frozen protocol (identical to the published GCAG runs)
-----------------------------------------------------
* generator: SD 3.5 Large, fp16, 1024x1024, 28 steps, guidance 4.5,
  ``max_sequence_length`` 512, seed 201, one final image per scene;
* input prompt: the *same* text as the ``full`` arm of the same ``P_id``
  (complete entity knowledge).  Every external arm therefore starts from the
  same user prompt as FULL/GCAG: the comparison is system level, never a
  re-ablation of a single GCAG module;
* output layout mirrors ``Data/Relax_Extra_Table/<arm>/`` (``prompt.jsonl``,
  ``images/P####.png``, an ``images_manifest.jsonl``) so the frozen offline
  evaluator and the paper table scripts keep working unchanged.

Deviations from the original papers are recorded explicitly in
``run_meta.json`` (see each ``run_*.py`` module).
"""

from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path
from typing import Any, Iterable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO_ROOT / "Data" / "Relax_Extra_Table"
DEFAULT_OUT_ROOT = REPO_ROOT / "output" / "external_baselines"
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config_sd3.json"

EXT_ARMS: tuple[str, ...] = ("pag", "prompt_enhancer", "visual_prompter")
EXT_LABELS: dict[str, str] = {
    "pag": "PAG (ext.)",
    "prompt_enhancer": "PromptEnhancer (ext.)",
    "visual_prompter": "VisualPrompter (ext.)",
}
#: arms of the published six-arm export; also the frozen inventory source
PUBLISHED_ARMS: tuple[str, ...] = (
    "baseline",
    "full",
    "full_select",
    "generic_rewrite",
    "culture_trip",
    "lsda_gca",
)


# ---------------------------------------------------------------------------
# hashing / io
# ---------------------------------------------------------------------------
def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(str(text).encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def write_json(path: str | Path, payload: Any) -> None:
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# config / prompts
# ---------------------------------------------------------------------------
def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("model_type") != "sd3":
        raise SystemExit(f"config {path} is not an sd3 config: {config.get('model_type')!r}")
    for key in ("model_dir", "steps", "resolution", "guidance", "max_sequence_length", "seeds"):
        if key not in config:
            raise SystemExit(f"config {path} is missing required key {key!r}")
    return config


def protocol_summary(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "model_type": config["model_type"],
        "model_dir": config["model_dir"],
        "dtype": "float16",
        "resolution": int(config["resolution"]),
        "steps": int(config["steps"]),
        "guidance": float(config["guidance"]),
        "max_sequence_length": int(config["max_sequence_length"]),
        "seed": int(config["seeds"][0]),
        "final_images_per_scene": 1,
        "prompt_source_arm": "full",
    }


def load_prompt_records(
    data_root: str | Path = DEFAULT_DATA_ROOT, source_arm: str = "full"
) -> list[dict[str, Any]]:
    """Read the frozen per-scene prompts from one published arm.

    The record order is a pure ``P_id`` sort; duplicates or a missing prompt are
    fatal because a silently shifted scene index would poison every table.
    """
    path = Path(data_root) / source_arm / "prompt.jsonl"
    rows = read_jsonl(path)
    if not rows:
        raise SystemExit(f"no prompts found at {path}")
    records: dict[str, dict[str, Any]] = {}
    for row in rows:
        p_id = str(row.get("P_id") or row.get("p_id") or "").strip()
        prompt = str(row.get("prompt") or "")
        if not p_id or not prompt.strip():
            raise SystemExit(f"malformed prompt record in {path}: {row!r}")
        if p_id in records:
            raise SystemExit(f"duplicate P_id {p_id} in {path}")
        records[p_id] = {
            "P_id": p_id,
            "scene_id": str(row.get("scene_id") or ""),
            "prompt": prompt,
            "prompt_sha256": sha256_text(prompt),
        }
    ordered = [records[key] for key in sorted(records)]
    source_hashes = {str(row.get("prompt_sha256") or "") for row in rows}
    source_hashes.discard("")
    mismatched = [r["P_id"] for r in ordered if r["prompt_sha256"] not in source_hashes]
    if source_hashes and mismatched:
        raise SystemExit(
            f"{len(mismatched)} prompts in {path} do not match their stored prompt_sha256"
        )
    return ordered


def normalized_prompt(text: str) -> str:
    """Same normalization as ``batch_runner._normalize_prompt``."""
    return " ".join(str(text or "").split())


def parse_shard(spec: str | None) -> tuple[int, int] | None:
    """Parse ``"i/n"`` into ``(i, n)``; ``None``/empty means no sharding."""
    if not spec:
        return None
    left, sep, right = str(spec).partition("/")
    if not sep:
        raise SystemExit(f"--shard must look like 'i/n', got {spec!r}")
    try:
        index, total = int(left), int(right)
    except ValueError:
        raise SystemExit(f"--shard must look like 'i/n', got {spec!r}") from None
    if total < 1 or not (0 <= index < total):
        raise SystemExit(f"--shard out of range: {spec!r}")
    return index, total


def select_shard(records: list[dict], shard: tuple[int, int] | None) -> list[dict]:
    """Disjoint round-robin split over P_id order (shards re-join afterwards)."""
    if not shard:
        return list(records)
    index, total = shard
    return [record for position, record in enumerate(records) if position % total == index]


# ---------------------------------------------------------------------------
# arms / offline_eval registration
# ---------------------------------------------------------------------------
def register_ext_arms() -> None:
    """Teach the frozen evaluator the three external arm names.

    Only *labels* are added; the observer prompt, config sha, scoring and
    checkpointed statistics are untouched.  Without this the manifest loader
    rejects unknown arms (``normalize_arm`` raises).
    """
    from offline_eval import config as eval_config

    missing = [arm for arm in EXT_ARMS if arm not in eval_config.ARMS]
    if missing:
        eval_config.ARMS = tuple(eval_config.ARMS) + tuple(missing)
    eval_config.ARM_LABELS.update(EXT_LABELS)
    for arm in EXT_ARMS:
        eval_config.ARM_ALIASES.setdefault(arm, arm)


# ---------------------------------------------------------------------------
# arm output layout
# ---------------------------------------------------------------------------
def arm_dir(out_root: str | Path, arm: str) -> Path:
    return Path(out_root) / arm


def prepare_arm_dir(out_root: str | Path, arm: str) -> dict[str, Path]:
    root = arm_dir(out_root, arm)
    paths = {
        "root": root,
        "images": root / "images",
        "work": root / "work",
        "manifest": root / "images_manifest.jsonl",
        "prompt_jsonl": root / "prompt.jsonl",
        "meta": root / "run_meta.json",
    }
    ensure_dir(paths["root"])
    ensure_dir(paths["images"])
    ensure_dir(paths["work"])
    return paths


def write_prompts(paths: Mapping[str, Path], arm: str, records: Iterable[Mapping[str, Any]]) -> None:
    rows = []
    for record in records:
        prompt = str(record["prompt"])
        rows.append(
            {
                "P_id": record["P_id"],
                "scene_id": record.get("scene_id", ""),
                "arm": arm,
                "prompt": prompt,
                "prompt_sha256": sha256_text(prompt),
                "prompt_source": "full",
            }
        )
    write_jsonl(paths["prompt_jsonl"], rows)


def manifest_row(
    *,
    p_id: str,
    scene_id: str,
    arm: str,
    image_path: str | Path,
    image_sha256: str,
    seed: int,
    resolution: int,
    group: str = "relax268",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "p_id": p_id,
        "scene_id": scene_id,
        "group": group,
        "arm": arm,
        "variant": "selected",
        "role": "selected",
        "path": str(Path(image_path).resolve()),
        "sha256": image_sha256,
        "seed": int(seed),
        "size": [int(resolution), int(resolution)],
        "host": socket.gethostname(),
        "status": "ok",
    }
    if extra:
        row.update(dict(extra))
    return row


def write_run_meta(
    paths: Mapping[str, Path],
    *,
    arm: str,
    protocol: Mapping[str, Any],
    deviations: Iterable[str],
    records: Iterable[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> None:
    payload = {
        "version": "ext-baselines-run-meta-v1",
        "arm": arm,
        "protocol": dict(protocol),
        "deviations": list(deviations),
        "summary": dict(summary),
        "scenes": list(records),
    }
    write_json(paths["meta"], payload)


def count_existing(paths: Mapping[str, Path], records: Iterable[Mapping[str, Any]]) -> int:
    images = paths["images"]
    return sum(1 for record in records if (images / f"{record['P_id']}.png").is_file())
