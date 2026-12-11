#!/usr/bin/env python
"""Main-experiment driver for the 541-prompt GCAG study (S5/E4).

The study runs seven arms on the 541 frozen test prompts
(``lsda-max/data/Prompt.json`` + ``dataset/prompt_541/_id_map.csv``):
baseline, full, full_select, generic_rewrite, culture_trip, lsda_gca, sld_adapter.
This driver owns the deployment contract, not the arm implementations:

  manifest  build/verify the frozen prompt manifest (P_id -> scene + sha256)
  run       stage scenes, verify prompts, dispatch arms through
            ``lsda_gca.campaign.run_campaign`` one scene at a time so every
            scene leaves ``<out>/<P_id>/meta.json`` plus a ``progress.jsonl`` row
            immediately (resume never depends on a final summary)
  export    validate the output tree and emit ``manifests/images_manifest.jsonl``
            (one row per image plus one ``role=selected`` row per P_id/arm)

Workspace contract (local or remote, identical relative layout)::

  <workspace>/lsda-max/...            code (config_sd3.json, data/Prompt.json)
  <workspace>/dataset/prompt_541/...  P_id <-> scene mapping
  <workspace>/Data/pilot_scale/scenes_km240/<sid>.json
  <workspace>/Data/lsda400/scenes/<sid>.json

Output contract::

  <out>/<P_id>/scene.json, meta.json   staged scene + per-scene dispatch record
  <out>/<P_id>/<arm>/...               arm artifacts (campaign layout)
  <out>/progress.jsonl                 append-only per-scene progress
  <out>/run_meta.shard<N>.json         invocation metadata
  <out>/manifests/images_manifest.jsonl

Examples
--------
Manifest (freeze/verify)::

  python tools/run_main.py manifest --workspace /d/Genlsda \
      --prompts data/Prompt.json --id-map ../dataset/prompt_541/_id_map.csv \
      --out /d/Genlsda/runs/_manifest/prompt_manifest.json

Local stub dispatch check (no GPU, no API)::

  python tools/run_main.py run --workspace /d/Genlsda --config config_sd3.json \
      --manifest /d/Genlsda/runs/_manifest/prompt_manifest.json \
      --out /d/Genlsda/runs/_dryrun_run_main --host main --dry-run --limit 1

Remote shard (see run_shard.sh)::

  python tools/run_main.py run --workspace ../.. --config config_sd3.json \
      --out ../../runs/sd3 --manifest ../../main-exp/prereg/prompt_manifest.json \
      --arms baseline,full,full_select,generic_rewrite,culture_trip,lsda_gca,sld_adapter \
      --gpu 0 --shard 0 --shards 5 --seed 201
"""
import argparse
import csv
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lsda_gca.core import compose, initial_state                 # noqa: E402
from lsda_gca.batch_runner import _names_only_state, PIPELINE_REVISION  # noqa: E402
from lsda_gca.campaign import (ARMS as ARMS_ALL, RESULT_FILES as ARM_RESULT_FILES,
                               configured_seed, parse_arms)
from lsda_gca.io_utils import write_json, file_hash, digest, read_json as _read_json
from lsda_gca.schema import validate                             # noqa: E402

GROUP_DIRS = {"pilot240": "Data/pilot_scale/scenes_km240",
              "lsda301": "Data/lsda400/scenes"}
SLD_SUBSET_SIZE = 120


def _text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _input_path(value, workspace, *, base=None, required=True):
    """Resolve an input path against cwd, the workspace and the code root."""
    raw = Path(str(value))
    candidates = []
    if raw.is_absolute():
        candidates = [raw]
    else:
        if base is not None:
            candidates.append(Path(base) / raw)
        candidates += [Path.cwd() / raw, Path(workspace) / raw,
                       Path(workspace) / "lsda-max" / raw]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if required:
        raise SystemExit("input not found: %s (tried %s)"
                         % (value, [str(c) for c in candidates]))
    return None


def _out_base(args, workspace):
    """Resolve the run/output base; per-host directories avoid cross-host merges."""
    host = getattr(args, "host", None) or "main"
    out_root = getattr(args, "out_root", None)
    out = getattr(args, "out", None)
    if out_root:
        base = Path(out_root)
        if not base.is_absolute():
            base = Path.cwd() / base
        base = base / ("sd3_" + host)
    elif out:
        base = Path(out)
        if not base.is_absolute():
            base = Path.cwd() / base
        if host != "main":
            base = base.parent / (base.name + "_" + host)
    else:
        base = Path(workspace) / "runs" / ("sd3_" + host)
    return base.resolve()


def _auto_prereg_dir(workspace):
    root = Path(workspace)
    patterns = ("ccfa-workfiles/*/*/main-exp/prereg", "*/main-exp/prereg",
                "main-exp/prereg")
    for pattern in patterns:
        hits = sorted(root.glob(pattern))
        if hits:
            return hits[0]
    return None


def _load_manifest(path):
    data = _read_json(path)
    rows = data.get("prompts") if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise SystemExit("manifest has no prompts: %s" % path)
    for row in rows:
        for key in ("p_id", "sid", "group", "scene_path"):
            if key not in row:
                raise SystemExit("manifest row lacks %r: %s" % (key, row.get("p_id")))
    rows = sorted(rows, key=lambda r: r["p_id"])
    return data, rows


def _prompt_rows(path):
    data = _read_json(path)
    if isinstance(data, dict):
        data = data.get("prompts") or data.get("rows") or []
    rows = []
    for row in data:
        p_id = row.get("p_id") or row.get("id")
        prompt = row.get("prompt")
        if not p_id or not isinstance(prompt, str):
            raise SystemExit("prompt row lacks id/prompt: %r" % (row,))
        rows.append({"p_id": str(p_id), "prompt": prompt})
    if not rows:
        raise SystemExit("no prompts found in %s" % path)
    return rows


def _scene_rel(group, sid):
    prefix = GROUP_DIRS.get(group)
    if prefix is None:
        raise SystemExit("unknown prompt group %r" % (group,))
    return prefix + "/" + sid + ".json"


def _group_of_scene(scene):
    sid = str(scene.get("id") or "")
    return "lsda301" if sid.startswith("scene_p") else "pilot240"


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------
def build_prompt_manifest(workspace, prompts_path, id_map_path, out_path):
    workspace = Path(workspace).resolve()
    prompts = _prompt_rows(prompts_path)
    id_map = {}
    with open(id_map_path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            p_id = (row.get("id") or "").strip()
            if p_id:
                id_map[p_id] = {"sid": (row.get("sid") or "").strip(),
                                "group": (row.get("group") or "").strip()}
    p301 = {}
    p301_path = workspace / "_analysis/prompts/prompts_301.json"
    if p301_path.is_file():
        for row in _read_json(p301_path):
            base_text = row.get("base_prompt")
            if isinstance(base_text, str):
                p301[row.get("sid")] = base_text
    rows, missing, full_mismatch = [], [], []
    base301_mismatch, p240_full_mismatch = [], []
    for prompt in prompts:
        p_id = prompt["p_id"]
        mapped = id_map.get(p_id)
        if mapped is None:
            missing.append(p_id)
            continue
        group, sid = mapped["group"], mapped["sid"]
        scene_rel = _scene_rel(group, sid)
        scene_path = workspace / scene_rel
        if not scene_path.is_file():
            raise SystemExit("scene missing for %s: %s" % (p_id, scene_path))
        scene = _read_json(scene_path)
        validate(scene)
        full, _ = compose(scene, initial_state(scene))
        base, _ = compose(scene, _names_only_state(scene))
        if full != prompt["prompt"]:
            full_mismatch.append(p_id)
        if group == "pilot240" and full != prompt["prompt"]:
            p240_full_mismatch.append(p_id)
        if group == "lsda301" and p301 and base != p301.get(sid):
            base301_mismatch.append(p_id)
        rows.append({
            "p_id": p_id, "group": group, "sid": sid,
            "scene_path": scene_rel,
            "scene_sha256": file_hash(scene_path),
            "prompt_sha256": _text_sha(full),
            "base_prompt_sha256": _text_sha(base),
            "base_source": ("prompts_301.json" if group == "lsda301"
                            else "names_only_compose"),
        })
    rows.sort(key=lambda r: r["p_id"])
    group_counts = {}
    for row in rows:
        group_counts[row["group"]] = group_counts.get(row["group"], 0) + 1
    manifest = {
        "meta": {
            "schema_version": "gcag-prompt-manifest-v1",
            "n_prompts": len(rows),
            "group_counts": dict(sorted(group_counts.items())),
            "prompt_json_sha256": file_hash(prompts_path),
            "id_map_sha256": file_hash(id_map_path),
            "mismatch_counts": {"full": len(full_mismatch),
                                "base301": len(base301_mismatch),
                                "p240_full": len(p240_full_mismatch)},
            "missing_id_map": missing,
            "source": {"prompts": str(Path(prompts_path).resolve()),
                       "id_map": str(Path(id_map_path).resolve())},
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "prompts": rows,
    }
    write_json(out_path, manifest)
    print(json.dumps({"manifest": str(Path(out_path).resolve()),
                      "rows": len(rows), "group_counts": group_counts,
                      "full_mismatch": len(full_mismatch),
                      "base301_mismatch": len(base301_mismatch),
                      "missing_id_map": len(missing)}, ensure_ascii=False), flush=True)
    return manifest


def verify_against_expected_prompts(manifest, expected_path, allow_subset=False):
    expected = _read_json(expected_path)
    exp_rows = expected.get("prompts") if isinstance(expected, dict) else expected
    by_pid = {row["p_id"]: row for row in exp_rows}
    mismatches, missing = [], []
    for row in manifest["prompts"]:
        exp = by_pid.get(row["p_id"])
        if exp is None:
            missing.append(row["p_id"])
            continue
        full_sha = exp.get("full_sha256") or (exp.get("FULL") or {}).get("sha256")
        base_sha = exp.get("base_sha256") or (exp.get("BASE") or {}).get("sha256")
        want = {"group": exp.get("group"), "sid": exp.get("sid"),
                "prompt_sha256": full_sha, "base_prompt_sha256": base_sha}
        for key, value in want.items():
            if value is not None and row.get(key) != value:
                mismatches.append({"p_id": row["p_id"], "field": key,
                                   "got": row.get(key), "want": value})
    report = {"version": "gcag-expected-prompts-verify-v1",
              "source": str(Path(expected_path).resolve()),
              "checked": len(manifest["prompts"]),
              "expected_count": len(by_pid),
              "mismatches": mismatches[:50],
              "mismatch_count": len(mismatches),
              "missing_expected": missing[:50],
              "missing_count": len(missing),
              "allow_subset": bool(allow_subset),
              "ok": not mismatches and not missing
              and (allow_subset or len(manifest["prompts"]) == len(by_pid))}
    return report


def verify_against_expected_manifest(manifest, expected_path, allow_subset=False):
    expected = _read_json(expected_path)
    exp_rows = expected.get("prompts") if isinstance(expected, dict) else expected
    by_pid = {row["p_id"]: row for row in exp_rows}
    fields = ("group", "sid", "scene_path", "scene_sha256", "prompt_sha256",
              "base_prompt_sha256", "base_source")
    mismatches, missing = [], []
    for row in manifest["prompts"]:
        exp = by_pid.get(row["p_id"])
        if exp is None:
            missing.append(row["p_id"])
            continue
        for key in fields:
            if key in exp and row.get(key) != exp.get(key):
                mismatches.append({"p_id": row["p_id"], "field": key,
                                   "got": row.get(key), "want": exp.get(key)})
    report = {"version": "gcag-manifest-verify-v1",
              "source": str(Path(expected_path).resolve()),
              "checked": len(manifest["prompts"]),
              "expected_count": len(by_pid),
              "mismatches": mismatches[:50],
              "mismatch_count": len(mismatches),
              "missing_expected": missing[:50],
              "missing_count": len(missing),
              "allow_subset": bool(allow_subset),
              "ok": not mismatches and not missing
              and (allow_subset or len(manifest["prompts"]) == len(by_pid))}
    return report


def cmd_manifest(args):
    workspace = Path(args.workspace).resolve()
    prompts_path = _input_path(args.prompts, workspace, base=REPO)
    id_map_path = _input_path(args.id_map, workspace, base=REPO)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    prereg = _auto_prereg_dir(workspace)
    expected = (_input_path(args.expected, workspace, required=False)
                if args.expected else None)
    if expected is None and prereg is not None:
        candidate = prereg / "expected_prompts.json"
        expected = candidate if candidate.is_file() else None
    expected_manifest = (_input_path(args.expected_manifest, workspace, required=False)
                         if args.expected_manifest else None)
    if expected_manifest is None and prereg is not None:
        candidate = prereg / "prompt_manifest.json"
        expected_manifest = candidate if candidate.is_file() else None
    manifest = build_prompt_manifest(workspace, prompts_path, id_map_path, out_path)
    verification = {}
    exit_code = 0 if not manifest["meta"]["mismatch_counts"]["full"] else 1
    if expected is not None:
        report = verify_against_expected_prompts(manifest, expected)
        verification["expected_prompts"] = report
        print(json.dumps({"verify_expected_prompts":
                          {"ok": report["ok"], "checked": report["checked"],
                           "mismatches": report["mismatch_count"],
                           "missing": report["missing_count"]}}, ensure_ascii=False),
              flush=True)
        exit_code = exit_code or (0 if report["ok"] else 1)
    else:
        print(json.dumps({"verify_expected_prompts": "skipped (no prereg file)"}),
              flush=True)
    if expected_manifest is not None:
        report = verify_against_expected_manifest(manifest, expected_manifest)
        verification["expected_manifest"] = report
        print(json.dumps({"verify_expected_manifest":
                          {"ok": report["ok"], "checked": report["checked"],
                           "mismatches": report["mismatch_count"],
                           "missing": report["missing_count"]}}, ensure_ascii=False),
              flush=True)
        exit_code = exit_code or (0 if report["ok"] else 1)
    if verification:
        write_json(Path(str(out_path) + ".verify.json"), verification)
    return exit_code


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def _verify_scene_row(row, workspace):
    """Abort if the on-disk scene or its composed prefix drifts from the manifest."""
    scene_path = Path(workspace) / row["scene_path"]
    if not scene_path.is_file():
        raise SystemExit("scene missing: %s" % scene_path)
    if row.get("scene_sha256") and file_hash(scene_path) != row["scene_sha256"]:
        raise SystemExit("scene sha256 mismatch for %s: %s"
                         % (row["p_id"], scene_path))
    scene = _read_json(scene_path)
    validate(scene)
    full, _ = compose(scene, initial_state(scene))
    base, _ = compose(scene, _names_only_state(scene))
    if row.get("prompt_sha256") and _text_sha(full) != row["prompt_sha256"]:
        raise SystemExit("FULL prompt sha256 mismatch for %s" % row["p_id"])
    if row.get("base_prompt_sha256") and _text_sha(base) != row["base_prompt_sha256"]:
        raise SystemExit("BASE prompt sha256 mismatch for %s" % row["p_id"])
    return scene


def _build_dry_pipeline():
    """Stub pipeline for --dry-run: no GPU, no network, no model load."""
    from lsda_gca.batch_runner import (_StubBackend, _StubReviewer,
                                      _StubSegmenter, _StubLLM)
    from lsda_gca.llm_policy import LLMCompressionPolicy
    from lsda_gca.semantic import SemanticEditor

    class _DryPolicy(LLMCompressionPolicy):
        def __init__(self):
            self.kind = "llm_semantic"
            self.budget = 4
            self.use_attention = True
            self.skill = ""
            self.last_plan = None
            self.last_constraints = []

        def __call__(self, scene, state, evaluation, artifact):
            self.last_plan = {"kind": self.kind, "model_called": False,
                              "status": "dry_run_skipped", "actions": []}
            return []

    class _DryEditor(SemanticEditor):
        def __init__(self):
            self.model = "stub"
            self.revision = None
            self.local_files_only = True
            self.max_length = 256
            self.compressor = None

        def __call__(self, scene, state, action):
            raise RuntimeError("dry-run editor must not be called")

    return (_StubBackend, _StubReviewer, _StubSegmenter, _StubLLM,
            _DryPolicy(), _DryEditor())


def cmd_run(args):
    workspace = Path(args.workspace).resolve()
    config_path = _input_path(args.config, workspace, base=REPO)
    config = _read_json(config_path)
    if args.gpu is not None:
        config["gpu"] = args.gpu
        config["device"] = "cuda:%d" % args.gpu
    if not args.dry_run and not config.get("generation_enabled"):
        raise SystemExit("generation_enabled is false in %s" % config_path)
    arms = parse_arms(args.arms)
    seed = configured_seed(config, args.seed)
    # Include the backend kind in the campaign's resume identity.
    config["_dry_run"] = args.dry_run
    manifest_path = _input_path(args.manifest, workspace)
    _, rows = _load_manifest(manifest_path)
    # SLD 120-scene pre-registered subset: deterministic over the scene ids in
    # the frozen manifest (sorted scene_id strings, first 120).  Campaign works
    # in prompt-id space, so map the selected scene ids back to their P ids.
    subset_sids = sorted({row["sid"] for row in rows})[:SLD_SUBSET_SIZE]
    sld_subset = sorted({str(row["p_id"]) for row in rows
                         if row["sid"] in set(subset_sids)})
    selected = rows[args.shard::args.shards]
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        raise SystemExit("no manifest rows selected for shard %d/%d"
                         % (args.shard, args.shards))
    base = _out_base(args, workspace)
    if not args.dry_run and (base / "run_meta.dry_run.json").exists():
        raise SystemExit("Output contains a dry run; choose a fresh output root")
    base.mkdir(parents=True, exist_ok=True)
    expected = (_input_path(args.expected, workspace, required=False)
                if args.expected else None)
    if expected is None:
        prereg = _auto_prereg_dir(workspace)
        candidate = prereg / "expected_prompts.json" if prereg else None
        expected = candidate if candidate is not None and candidate.is_file() else None
    if expected is not None and not args.skip_verify:
        verify = verify_against_expected_prompts({"prompts": rows}, expected,
                                                 allow_subset=args.allow_subset_verify)
        write_json(base / "verify_prompts.json", verify)
        print(json.dumps({"verify_prompts":
                          {"ok": verify["ok"], "checked": verify["checked"],
                           "mismatches": verify["mismatch_count"]}}, ensure_ascii=False),
              flush=True)
        if not verify["ok"]:
            raise SystemExit("prompt sha256 verification failed; see %s"
                             % (base / "verify_prompts.json"))
    elif not args.skip_verify:
        print(json.dumps({"verify_prompts": "skipped (no prereg file)"}), flush=True)

    if args.dry_run:
        (_StubBackend, _StubReviewer, _StubSegmenter, _StubLLM,
         policy, editor) = _build_dry_pipeline()
        reviewer = _StubReviewer()
        segmenter = _StubSegmenter()
        llm_client = _StubLLM()
        backend_factory = lambda scene, arm, arm_dir: _StubBackend()  # noqa: E731
        planner_client = None
    else:
        from lsda_gca.backend import make_backend
        from lsda_gca.clients import configured_client, ConfiguredPlannerClient
        from lsda_gca.review import VLMReviewer, ParallelReviewer
        planner_client = configured_client(config, backoff_path=base / "api-backoff.json")
        if args.review_mode == "parallel":
            def _make_client():
                return configured_client(config, backoff_path=base / "api-backoff.json")
            reviewer = ParallelReviewer(_make_client)
        else:
            reviewer = VLMReviewer(planner_client)
        backend = make_backend(config, allow_generation=True)
        backend_factory = lambda scene, arm, arm_dir: backend  # noqa: E731
        segmenter = None
        policy = None
        editor = None
        llm_client = ConfiguredPlannerClient(config, planner_client)

    from lsda_gca.campaign import run_campaign

    run_meta = {
        "version": "gcag-main-run-v1", "argv": sys.argv,
        "host": args.host, "workspace": str(workspace),
        "config": str(config_path), "pipeline_revision": PIPELINE_REVISION,
        "manifest": str(manifest_path), "arms": list(arms),
        "gpu": config.get("gpu"), "seed": seed,
        "shard": args.shard, "shards": args.shards,
        "review_mode": args.review_mode, "dry_run": bool(args.dry_run),
        "sld_subset": sld_subset,
        "scenes": len(selected), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(base / ("run_meta.shard%d.json" % args.shard), run_meta)
    if args.dry_run:
        write_json(base / "run_meta.dry_run.json", run_meta)
    progress_path = base / "progress.jsonl"
    counts, rows_out = {}, []
    for index, row in enumerate(selected, 1):
        p_id, scene_id, group = row["p_id"], row["sid"], row["group"]
        if not args.skip_verify:
            scene = _verify_scene_row(row, workspace)
        else:
            scene = _read_json(Path(workspace) / row["scene_path"])
            validate(scene)
        scene_dir = base / p_id
        scene_dir.mkdir(parents=True, exist_ok=True)
        write_json(scene_dir / "scene.json", scene)
        started = time.time()
        campaign_rows = run_campaign(
            [p_id], base, arms=arms, backend_factory=backend_factory,
            reviewer=reviewer, seed=seed, branch_step=args.branch_step,
            review_mode=args.review_mode, resume=args.resume,
            segmenter=segmenter, config=config, planner_client=planner_client,
            llm_client=llm_client, sld_subset=sld_subset,
            policy=policy, editor=editor)
        seconds = round(time.time() - started, 1)
        for record in campaign_rows:
            counts[record["status"]] = counts.get(record["status"], 0) + 1
            rows_out.append({"p_id": p_id, "scene_id": scene_id,
                             **record, "seconds": seconds})
        scene_meta = {
            "version": "gcag-main-scene-v1", "p_id": p_id,
            "scene_id": scene_id, "group": group, "host": args.host,
            "prompt_sha256": row.get("prompt_sha256"),
            "arms": [{"arm": record["arm"], "status": record["status"]}
                     for record in campaign_rows],
            "seconds": seconds,
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        write_json(scene_dir / "meta.json", scene_meta)
        with open(progress_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                                     "host": args.host, "p_id": p_id,
                                     "scene_id": scene_id, "rows": campaign_rows},
                                    ensure_ascii=False) + "\n")
        print(json.dumps({"progress": [index, len(selected)], "p_id": p_id,
                          "scene_id": scene_id, "host": args.host,
                          "rows": campaign_rows, "seconds": seconds},
                         ensure_ascii=False), flush=True)
    run_meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    run_meta["counts"] = counts
    write_json(base / ("run_meta.shard%d.json" % args.shard), run_meta)
    write_json(base / ("run_progress.shard%d.json" % args.shard),
               {"version": "gcag-main-run-v1", "host": args.host,
                "shard": args.shard, "shards": args.shards,
                "arms": list(arms), "scenes": len(selected),
                "counts": counts, "rows": rows_out,
                "sld_subset": sld_subset, "manifest": str(manifest_path),
                "config": str(config_path), "ts": run_meta["finished"]})
    print(json.dumps({"done": True, "host": args.host,
                      "scenes": len(selected), "counts": counts,
                      "out": str(base)}, ensure_ascii=False), flush=True)
    return 1 if counts.get("error") else 0


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------
def _png_dimensions(path):
    """Return [width, height] from a PNG IHDR chunk (no Pillow dependency)."""
    try:
        with open(path, "rb") as handle:
            header = handle.read(24)
    except OSError:
        return None
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    if header[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", header[16:24])
    return [width, height]


def _image_row(p_id, arm, variant, image, *, host, group, scene_id, seed,
               base, role="variant", recorded_sha=None, image_size=None,
               selected_variant=None):
    path = Path(str(image or ""))
    if not path.is_absolute():
        path = (base / p_id / arm / path).resolve()
    row = {"P_id": p_id, "arm": arm, "variant": variant, "role": role,
           "host": host, "group": group, "scene_id": scene_id,
           "path": path.as_posix(), "seed": seed, "status": "missing",
           "sha256": None, "size": image_size, "bytes": None}
    if selected_variant is not None:
        row["selected_variant"] = selected_variant
    if image_size is not None:
        row["image_size"] = image_size
    if path.is_file():
        row["sha256"] = file_hash(path)
        row["bytes"] = path.stat().st_size
        if row["size"] is None:
            row["size"] = _png_dimensions(path)
        row["status"] = "ok"
        try:
            row["relpath"] = path.relative_to(base).as_posix()
        except ValueError:
            pass
        if recorded_sha and recorded_sha != row["sha256"]:
            row["status"] = "sha_mismatch"
            row["recorded_sha256"] = recorded_sha
    return row


def _export_arm_rows(base, p_id, arm, *, host, group, scene_id, seed):
    arm_dir = base / p_id / arm
    rows = []
    meta_path = arm_dir / "meta.json"
    if meta_path.is_file():
        meta = _read_json(meta_path)
        variants = meta.get("variants") or {}
        for variant, record in variants.items():
            rows.append(_image_row(
                p_id, arm, variant, record.get("image"), host=host, group=group,
                scene_id=scene_id, seed=record.get("seed", seed), base=base,
                recorded_sha=record.get("image_sha256"),
                image_size=record.get("size")))
        if meta.get("selected_image"):
            selected = meta.get("selected_variant")
            selected_seed = variants.get(selected, {}).get("seed", meta.get("seed", seed))
            rows.append(_image_row(
                p_id, arm, "selected", meta.get("selected_image"), host=host,
                group=group, scene_id=scene_id, seed=selected_seed, base=base,
                role="selected", recorded_sha=meta.get("selected_image_sha256"),
                selected_variant=selected))
        return rows
    if arm in ("baseline", "full"):
        result_path = arm_dir / ARM_RESULT_FILES[arm]
        if not result_path.is_file():
            return rows
        record = _read_json(result_path)
        seed = record.get("seed", seed)
        image = record.get("image")
        rows.append(_image_row(p_id, arm, "x0", image, host=host, group=group,
                               scene_id=scene_id, seed=seed, base=base))
        rows.append(_image_row(p_id, arm, "selected", image, host=host,
                               group=group, scene_id=scene_id, seed=seed,
                               base=base, role="selected",
                               selected_variant="x0"))
        return rows
    if arm == "lsda_gca":
        result_path = arm_dir / ARM_RESULT_FILES[arm]
        if not result_path.is_file():
            return rows
        summary = _read_json(result_path)
        seed = summary.get("seed", seed)
        variant_by_image = {}
        for record in summary.get("rounds") or []:
            round_index = record.get("round", 0)
            variant = {0: "draft", 1: "repair"}.get(round_index,
                                                    "round%d" % round_index)
            variant_by_image[str(record.get("image"))] = variant
            rows.append(_image_row(p_id, arm, variant, record.get("image"),
                                   host=host, group=group, scene_id=scene_id,
                                   seed=seed, base=base))
        selected_image = summary.get("selected_image")
        selected_variant = variant_by_image.get(str(selected_image))
        if selected_image:
            rows.append(_image_row(p_id, arm, "selected", selected_image,
                                   host=host, group=group, scene_id=scene_id,
                                   seed=seed, base=base, role="selected",
                                   selected_variant=selected_variant))
        return rows
    return rows


def cmd_export(args):
    workspace = Path(args.workspace).resolve()
    base = _out_base(args, workspace)
    if not base.is_dir():
        raise SystemExit("output root not found: %s" % base)
    rows = None
    if args.manifest:
        _, rows = _load_manifest(_input_path(args.manifest, workspace))
    arms = parse_arms(args.arms)
    if rows is not None:
        p_ids = [row["p_id"] for row in rows]
        by_pid = {row["p_id"]: row for row in rows}
    else:
        p_ids = sorted(path.parent.name for path in base.glob("*/scene.json"))
        by_pid = {}
    out_rows, errors, missing, unusable = [], [], [], []
    for p_id in p_ids:
        prompt_row = by_pid.get(p_id, {})
        group, scene_id = prompt_row.get("group"), prompt_row.get("sid")
        scene_path = base / p_id / "scene.json"
        if scene_path.is_file():
            scene = _read_json(scene_path)
            scene_id = scene_id or scene.get("id")
            group = group or _group_of_scene(scene)
        for arm in arms:
            arm_dir = base / p_id / arm
            if not arm_dir.is_dir():
                missing.append({"P_id": p_id, "arm": arm})
                continue
            try:
                arm_rows = _export_arm_rows(
                    base, p_id, arm, host=args.host, group=group,
                    scene_id=scene_id, seed=args.seed)
            except Exception as exc:  # noqa: BLE001 - surfaced in the report
                errors.append({"P_id": p_id, "arm": arm,
                               "error": "%s: %s" % (type(exc).__name__, exc)})
                continue
            unusable_rows = [row for row in arm_rows
                             if row.get("status") != "ok"]
            unusable.extend(unusable_rows)
            out_rows.extend(row for row in arm_rows if row.get("status") == "ok")
            error_path = arm_dir / "error.json"
            if error_path.is_file():
                error = _read_json(error_path)
                errors.append({"P_id": p_id, "arm": arm,
                               "error_code": error.get("code"),
                               "stage": error.get("stage"),
                               "detail": str(error.get("detail"))[:200]})
    out_rows.sort(key=lambda row: (row["P_id"], row["arm"],
                                   row["role"] != "variant", row["variant"]))
    out_path = Path(args.out_file) if args.out_file else base / "manifests" / "images_manifest.jsonl"
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        for row in out_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    by_arm, by_status = {}, {}
    for row in out_rows:
        by_arm[row["arm"]] = by_arm.get(row["arm"], 0) + 1
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1
    report = {
        "version": "gcag-images-manifest-v1", "host": args.host,
        "workspace": str(workspace), "out": str(base),
        "manifest": str(out_path), "rows": len(out_rows),
        "selected_rows": sum(1 for row in out_rows if row["role"] == "selected"),
        "by_arm": dict(sorted(by_arm.items())),
        "by_status": dict(sorted(by_status.items())),
        "errors": errors[:50], "error_count": len(errors),
        "missing": missing[:50], "missing_count": len(missing),
        "unusable": unusable[:50], "unusable_count": len(unusable),
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(out_path.with_name("export_report.json"), report)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    return 1 if errors else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _add_output_args(parser):
    parser.add_argument("--workspace", default=str(REPO.parent))
    parser.add_argument("--out", default=None,
                        help="run/output root (relative paths use cwd, as in the plan)")
    parser.add_argument("--out-root", default=None,
                        help="parent holding per-host roots <out-root>/sd3_<host>")
    parser.add_argument("--host", choices=["main", "shuyou"], default="main")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="GCAG main experiment driver (S5/E4): manifest / run / export.")
    sub = parser.add_subparsers(dest="command", required=True)

    manifest = sub.add_parser("manifest", help="build/verify the 541 prompt manifest")
    manifest.add_argument("--workspace", default=str(REPO.parent))
    manifest.add_argument("--prompts", default="data/Prompt.json")
    manifest.add_argument("--id-map", default="../dataset/prompt_541/_id_map.csv")
    manifest.add_argument("--out", required=True)
    manifest.add_argument("--expected", default=None,
                          help="prereg/expected_prompts.json for sha256 verification")
    manifest.add_argument("--expected-manifest", default=None,
                          help="prereg/prompt_manifest.json for row-level verification")

    run = sub.add_parser("run", help="stage + verify + dispatch the seven arms")
    _add_output_args(run)
    run.add_argument("--config", default="config_sd3.json")
    run.add_argument("--manifest", required=True)
    run.add_argument("--arms", default=",".join(ARMS_ALL))
    run.add_argument("--gpu", type=int, default=None)
    run.add_argument("--shard", type=int, default=0)
    run.add_argument("--shards", type=int, default=1)
    run.add_argument("--seed", type=int, help="override the single seed in the config")
    run.add_argument("--branch-step", type=int, default=None)
    run.add_argument("--review-mode", choices=["single", "parallel"], default="single")
    run.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--dry-run", action="store_true",
                     help="stub backend/reviewer/segmenter/LLM: no GPU, no network")
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--skip-verify", action="store_true")
    run.add_argument("--allow-subset-verify", action="store_true",
                     help="allow a subset manifest (pilot/smoke) to pass prompt-sha "
                          "verification: checked rows must match, count need not be 541")
    run.add_argument("--expected", default=None)

    export = sub.add_parser("export", help="validate outputs and emit images_manifest.jsonl")
    _add_output_args(export)
    export.add_argument("--manifest", default=None)
    export.add_argument("--arms", default=",".join(ARMS_ALL))
    export.add_argument("--seed", type=int, default=201)
    export.add_argument("--out-file", default=None,
                        help="manifest path (default <out>/manifests/images_manifest.jsonl)")

    args = parser.parse_args(argv)
    if args.command == "manifest":
        return cmd_manifest(args)
    if args.command == "run":
        if args.shards < 1 or not 0 <= args.shard < args.shards:
            parser.error("require shards >= 1 and 0 <= shard < shards")
        try:
            return cmd_run(args)
        except ValueError as error:
            run.error(str(error))
    try:
        return cmd_export(args)
    except ValueError as error:
        export.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
