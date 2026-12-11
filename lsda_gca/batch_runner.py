"""Batch-mode runners for the LSDA-GCA campaign.

Arms per scene (generation cap for the LSDA-GCA arm locked at 2):
  baseline    : entity names + placements only (no knowledge segments)
  full        : +CultureTRIP knowledge (all segments)  [the "CultureTRIP direct" arm]
  lsda_gca    : draft(full) -> VLM judge + attention -> compress-only batch edits
                -> regional repair (trajectory reuse, cached groups skip forwards)
Selection: all required + structure pass first, then required mean; ties retain draft.
Independent judging uses evaluation.py through tools/vqa_eval.py.
"""
import hashlib
import json
import os
import time
from copy import deepcopy
from pathlib import Path

from .io_utils import digest, write_json, image_sha256

from .core import initial_state, compose, grade, group_repair_gate, update_groups, apply_edit, failed_kinds
from .schema import validate
from .runtime import memory_snapshot
from .observations import question_attention
from .text import multiset_retained, relation_statement, tokens


def _persist(out_dir, name, row):
    write_json(Path(out_dir) / name, row)


def _release_memory():
    """Collect garbage and hand cached blocks back before the repair pass."""
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_ARMS = ("baseline", "full", "lsda_gca",
         # S4/E3 addition: prompt-level and selection arms.  Keeping them in the
         # same tuple makes the shared reviewer cache detect the campaign layout
         # for every arm directory.
         "full_select", "generic_rewrite", "culture_trip", "sld_adapter")
REVIEW_CACHE_VERSION = "reviewer-v3-rubric"
PIPELINE_REVISION = "llm-semantic-sam-v4-group75"


def _review_cache_root(out_dir):
    """Campaign-level review cache.

    Arm directories are ``<campaign root>/<scene id>/<arm>``; every arm of a
    campaign shares the same cache so a resumed or repeated run reuses verdicts.
    ``GENLSDA_REVIEW_CACHE`` overrides the location for cross-campaign reuse.
    """
    override = os.environ.get("GENLSDA_REVIEW_CACHE")
    if override:
        return Path(override)
    out = Path(out_dir)
    # Campaign layout is <out_root>/<scene id>/<arm> with scene.json beside the
    # arm directory; only then is the parent of the scene dir the campaign root
    # (a bare <dir>/<arm> must not spill a cache into a shared parent).
    if out.name in _ARMS and (out.parent / "scene.json").exists():
        return out.parents[1] / "_review_cache"
    return out / "_review_cache"


def _reviewer_model(reviewer):
    client = getattr(reviewer, "client", None)
    for obj in (reviewer, client):
        for attr in ("model", "model_name"):
            value = getattr(obj, attr, None)
            if value:
                return str(value)
    return "unknown"


def review_key(image_sha256, prompt_hash, model):
    """Content address: same image + prompt + reviewer => one verdict."""
    material = "|".join([image_sha256, prompt_hash, model, REVIEW_CACHE_VERSION])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _review(scene, artifact, reviewer, cache_root, *, prompt_hash, stats=None):
    """Review one image through a content-addressed cache.

    The endpoint is not deterministic even at temperature=0, but the image
    bytes and the prompt are; the cache makes one (image, prompt, reviewer)
    triple yield one verdict in every rerun.
    """
    root = Path(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    client = getattr(reviewer, 'client', None)
    identity = digest({'model': _reviewer_model(reviewer),
                       'endpoint': getattr(client, 'url', None),
                       'reviewer': type(reviewer).__name__})
    key = review_key(image_sha256(artifact), digest({'prompt': prompt_hash, 'rubric': scene}), identity)
    path = root / (key + ".json")
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cached = None
    if isinstance(cached, dict) and "answers" in cached:
        if stats is not None:
            stats["hits"] = stats.get("hits", 0) + 1
        cached.pop("regions", None)
        provenance = {**(cached.get("provenance") or {}), "cache": "hit"}
        return {**cached, "provenance": provenance}
    reviewed = dict(reviewer(scene, artifact))
    reviewed.pop("regions", None)
    payload = deepcopy(reviewed)
    payload["provenance"] = {**(payload.get("provenance") or {}), "cache": "miss"}
    if not (payload.get('provenance') or {}).get('failures'):
        write_json(path, payload)
    if stats is not None:
        stats["misses"] = stats.get("misses", 0) + 1
    return payload


def _run_review(scene, artifact, reviewer, cache_root, *, prompt_hash, stats,
                review_mode):
    """Route one review through the single-call cache or a ParallelReviewer.

    ``review_mode='parallel'`` delegates the cache to :mod:`lsda_gca.review`
    (per-question content addressing) and folds its hit/miss counts into the
    arm's ``review_cache`` record.  ``single``/``None`` keep the historical
    one-call reviewer+cache path.
    """
    if review_mode == "parallel":
        if not hasattr(reviewer, "cache_root"):
            raise ValueError(
                "review_mode='parallel' requires a ParallelReviewer from "
                "lsda_gca.review; got %r" % (type(reviewer).__name__,))
        reviewer.cache_root = Path(cache_root)
        result = reviewer(scene, artifact)
        review_provenance = result.get("provenance") or {}
        cache = review_provenance.get("cache") or {}
        stats["hits"] = stats.get("hits", 0) + int(cache.get("hits", 0))
        stats["misses"] = stats.get("misses", 0) + int(cache.get("misses", 0))
        return _checked_review(result)
    if review_mode in (None, "single"):
        return _checked_review(_review(scene, artifact, reviewer, cache_root,
                       prompt_hash=prompt_hash, stats=stats))
    raise ValueError("unknown review_mode %r" % (review_mode,))


def _checked_review(result):
    if (result.get('provenance') or {}).get('failures'):
        error = RuntimeError('Review has unresolved request failures; no score is produced')
        error.error_code, error.review = 'review_failed', result
        raise error
    return result


def attention_provenance(artifact, observations):
    """Recording-only audit of the attention channel (never changes a decision).

    The policy consumes observations[qid]["incoming_attention"]; this block
    records what it saw so an auditor can verify the channel was live and
    non-degenerate."""
    block = {"attention_path": artifact.get("attention_path"),
             "image_sha256": artifact.get("image_sha256"),
             "n_failed_questions": len(observations or {}),
             "per_question": []}
    path = artifact.get("attention_path")
    if path:
        try:
            record = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = {}
        block["grid"] = record.get("grid")
        block["capture_steps"] = record.get("steps")
        block["samples"] = record.get("samples")
        block["segment_maps"] = len(record.get("segment_maps") or {})
        block["prompt_hash"] = record.get("prompt_hash")
        block["seed"] = record.get("seed")
    for qid, row in (observations or {}).items():
        incoming = row.get("incoming_attention") or []
        block["per_question"].append({
            "question_id": qid,
            "target_entity_ids": row.get("target_entity_ids"),
            "region_sources": row.get("region_sources"),
            "measurement": row.get("measurement"),
            "top_incoming": [{"segment_id": r.get("segment_id"),
                              "entity_id": r.get("entity_id"),
                              "source_group_id": r.get("source_group_id"),
                              "score": r.get("score")} for r in incoming[:5]],
        })
    return block


def action_signals(applied):
    """Count whether LLM-selected actions actually received attention observations."""
    counts = {'attention_conditioned_llm': 0, 'llm_without_attention': 0}
    for row in applied:
        sig = row.get("signal")
        if sig in counts:
            counts[sig] += 1
    return counts


def _names_only_state(scene):
    state = initial_state(scene)
    state["active"] = []  # baseline: no knowledge segments
    return state


def run_baseline(scene, backend, reviewer, out_dir, *, seed=201, review_mode=None):
    validate(scene)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("fresh dir required")
    out.mkdir(parents=True, exist_ok=True)
    state = _names_only_state(scene)
    prompt, spans = compose(scene, state)
    artifact = backend.generate_fast(prompt, spans, seed, str(out / "baseline"), capture=False)
    cache_root = _review_cache_root(out)
    review_stats = {"hits": 0, "misses": 0, "root": str(cache_root)}
    reviewed = _run_review(scene, artifact, reviewer, cache_root,
                           prompt_hash=digest(prompt), stats=review_stats,
                           review_mode=review_mode)
    score = grade(scene, reviewed["answers"])
    rec = {"arm": "baseline", "scene_id": scene["id"], "seed": seed, "image": artifact["image_path"],
           "answers": reviewed["answers"],
           "score": {k: v for k, v in score.items() if k != "items"},
           "review_cache": review_stats,
           "ts": time.strftime("%m-%d %H:%M:%S")}
    _persist(out, "baseline.json", rec)
    print(json.dumps({"baseline": {"scene": scene["id"], "rate": round(score["rate"], 3)}},
                     ensure_ascii=False), flush=True)
    return rec


def run_full(scene, backend, reviewer, out_dir, *, seed=201, review_mode=None):
    """+CultureTRIP knowledge direct generation (all segments, one shot)."""
    validate(scene)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("fresh dir required")
    out.mkdir(parents=True, exist_ok=True)
    state = initial_state(scene)
    prompt, spans = compose(scene, state)
    artifact = backend.generate_fast(prompt, spans, seed, str(out / "full"), capture=False)
    cache_root = _review_cache_root(out)
    review_stats = {"hits": 0, "misses": 0, "root": str(cache_root)}
    reviewed = _run_review(scene, artifact, reviewer, cache_root,
                           prompt_hash=digest(prompt), stats=review_stats,
                           review_mode=review_mode)
    score = grade(scene, reviewed["answers"])
    rec = {"arm": "full", "scene_id": scene["id"], "seed": seed, "image": artifact["image_path"],
           "answers": reviewed["answers"],
           "score": {k: v for k, v in score.items() if k != "items"},
           "review_cache": review_stats,
           "ts": time.strftime("%m-%d %H:%M:%S")}
    _persist(out, "full.json", rec)
    print(json.dumps({"full": {"scene": scene["id"], "rate": round(score["rate"], 3)}},
                     ensure_ascii=False), flush=True)
    return rec


def latent_grid(backend):
    """Transformer token grid used for ownership arbitration (H==W).

    FLUX packs 2x2 latent patches per token, so its backend exposes the grid
    directly (64x64 for 1024px); SD3's patch grid equals the transformer patch
    size.  Reading the backend attribute keeps callers free of model branches.
    """
    explicit = getattr(backend, "latent_grid_hw", None)
    if explicit is not None:
        return tuple(explicit)
    size = backend.config["resolution"]
    scale = backend.pipe.vae_scale_factor
    patch = backend.pipe.transformer.config.patch_size
    side = size // scale // patch
    return side, side


def selection_key(rec):
    """Eq.(gca_selection): lexicographic (c(x), S(x)); the smaller key wins.

    c(x) = every required question passes AND the whole-scene structure check
    passes; S(x) = required-question pass rate. Ties retain x0 (the draft)."""
    return (0 if (rec["all_pass"] and rec["structure_ok"]) else 1, -rec["rate"])


def _ownership_error_code(error):
    """Map an ownership-arbitration message to the campaign's recorded code."""
    text = str(error or "")
    if "no entity could be prompted" in text:
        return "sam_no_candidate"
    if "mask_empty_group" in text or "Empty group mask" in text:
        return "mask_empty_group"
    if "ownership_overlap" in text:
        return "ownership_overlap"
    if "partition the canvas exactly once" in text:
        return "mask_partition_violation"
    return "localization_failed"


def decide_execution_scope(scene, state, reviewed, backend, *, draft_image=None):
    """Validate regional execution after the LLM's accepted actions activate groups."""
    active = [g for g, v in state['groups'].items() if v == 'active']
    decision = {'structure_ok': bool(reviewed.get('structure_ok')),
                'structure_gate': 'recorded', 'active_groups': active,
                'reasons': [], 'ownership': None,
                }
    if not active:
        decision.update(scope='no_repair', no_repair_reason='no_accepted_action')
        decision['reasons'].append('no accepted edit activated a group')
        return 'no_repair', None, decision
    try:
        owners, provenance = group_owner_masks_local(
            scene, reviewed.get('entity_masks') or {}, latent_grid(backend),
            backend.device, image=draft_image, active_groups=active)
        if not all(g in owners and int(owners[g].sum()) > 0 for g in active):
            raise ValueError('mask_empty_group: active group has no latent cell')
    except ValueError as error:
        decision.update(scope='execution_blocked')
        code = _ownership_error_code(error)
        decision['ownership'] = {'valid': False, 'error': str(error), 'error_code': code}
        decision['reasons'].append(str(error))
        exc = RuntimeError('SAM ownership cannot execute regional repair: ' + str(error))
        exc.error_code, exc.scope_decision = code, decision
        raise exc from error
    decision['ownership'] = {
        'valid': True, 'mask_source': provenance.get('mask_source', 'sam'),
        'entity_mask_sha256': provenance.get('entity_mask_sha256', {}),
        'unrepresented_cached_groups': provenance.get('unrepresented_cached_groups', []),
        'overlap': provenance.get('overlap'),
        'mask_coverage': {g: round(float(m.float().mean()), 5) for g, m in owners.items()},
        'group_masks': sorted(set(owners) - {'background'}),
        'active_masks_nonempty': True, 'error_code': None}
    decision.update(scope='regional_reuse')
    decision['reasons'].append('accepted LLM edits; valid SAM ownership partition')
    return 'regional_reuse', owners, decision


def _run_repair(scene, backend, reviewer, policy, editor, out_dir, *, seed=201,
                 branch_step=None,
                 review_mode=None, segmenter=None):
    """Two-stage LSDA-GCA arm (method.tex L4/L51: one draft, at most one repair).

    draft  : full scene knowledge, attention + denoising trajectory recorded.
    repair : explicit execution-scope decision ->
             regional_reuse   Eq.(gca_replay) trajectory handoff (active groups
                              predict under edited group conditions, cached groups
                              read the parent trajectory)
             no_repair        nothing to repair (recorded, no generation consumed)
    select : lexicographic max (c(x), S(x)) over {x0, x1}; ties retain the draft.
    """
    from .llm_policy import LLMCompressionPolicy
    from .semantic import SemanticEditor, SemanticCompressionRejected
    if not isinstance(policy, LLMCompressionPolicy) or not isinstance(editor, SemanticEditor):
        raise ValueError('Repair requires the LLM planner and semantic editor')
    validate(scene)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("fresh dir required")
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    def stage(name):
        _persist(out, 'stage.json', {'stage': name, 'pipeline_revision': PIPELINE_REVISION})
    n_steps = int(backend.config["steps"])
    bs = n_steps // 2 if branch_step is None else branch_step
    if type(bs) is not int or not 0 <= bs < n_steps:
        raise TypeError("branch_step must be an int in [0,%d), got %r" % (n_steps, bs))
    state = initial_state(scene)
    rounds = []
    provenance = {"requested_branch": None, "executed_mode": None, "branch_step": None,
                  "active_groups": [], "cached_groups": [], "mask_coverage": None,
                  "audit": [], "cached_max_error_max": None, "frozen_delta_max": None,
                  "n_steps_skipped": 0, "scope_decision": None,
                  "applied_actions": [],
                  "attention": None, "atten_signal_counts": None,
                  "visual_feedback": {}, "masks": None,
                  "prompt_sha256": {}, "x0_sha256": None, "x1_sha256": None,
                  "review_mode": None, "arm": None, "memory": {},
                  "review_cache": None, "candidate_constraints": []}
    timings = {"draft_secs": None, "repair_secs": None, "review_secs": None,
               "total_secs": None}
    memory = provenance["memory"]

    def checkpoint(name):
        alloc, peak = memory_snapshot()
        memory[name + "_alloc"] = alloc
        memory[name + "_peak"] = peak
        # Logged immediately: an exception later in the arm must not hide the
        # memory evidence (summary.json is only written on success).
        print(json.dumps({"memory_checkpoint": name, "alloc_mb": alloc,
                          "peak_mb": peak}), flush=True)
    # ---------------- generation 1: draft over ALL scene knowledge -------------
    prompt, spans = compose(scene, state)
    t0 = time.time()
    stage('draft_generation')
    artifact = backend.generate_with_trajectory(prompt, spans, seed, str(out / "draft"))
    timings["draft_secs"] = round(time.time() - t0, 1)
    if not artifact.get("ok"):
        raise RuntimeError("draft generation failed: %s" % artifact.get("status"))
    if artifact.get("trajectory") is None:
        raise RuntimeError("draft must record its denoising trajectory (method.tex L12)")
    checkpoint("draft")
    cache_root = _review_cache_root(out)
    review_stats = {"hits": 0, "misses": 0, "root": str(cache_root)}
    provenance["review_cache"] = review_stats
    t0 = time.time()
    stage('draft_review')
    reviewed = _run_review(scene, artifact, reviewer, cache_root,
                           prompt_hash=digest(prompt), stats=review_stats,
                           review_mode=review_mode)
    timings["review_secs"] = round(time.time() - t0, 1)
    score = grade(scene, reviewed["answers"])
    gate = group_repair_gate(scene, score)
    state['groups'] = {g: 'active' if g in gate['repair_groups'] else 'cached'
                       for g in state['groups']}
    provenance['group_gate'] = gate
    _persist(out, 'group_gate.json', gate)
    _persist(out, 'draft_review.json', {'review': reviewed, 'score': score, 'group_gate': gate})
    # Coordinates from a reviewer are never part of localization.
    reviewed.pop('regions', None)
    if gate['repair_groups']:
        from .segmentation import segment_draft
        sam_started = time.time()
        stage('sam_segmentation')
        try:
            if segmenter is None:
                raise ValueError('SAM segmenter is required by the campaign')
            masks, segmentation = segment_draft(scene, artifact, segmenter, out / 'sam')
        except Exception as exc:
            _persist(out, 'segmentation_error.json', {'error': str(exc), 'source': 'sam'})
            err = RuntimeError('SAM localization failed: ' + str(exc))
            err.error_code = 'localization_failed'
            raise err from exc
        reviewed['entity_masks'] = masks
        provenance['segmentation'] = segmentation
        timings['segmentation_secs'] = round(time.time() - sam_started, 3)
    else:
        reviewed['entity_masks'] = {}
    artifact = {**artifact, "question_attention": question_attention(
        scene, state, artifact, reviewed, score, prompt)}
    artifact['visual_feedback'] = {k: reviewed.get(k) for k in
                                   ('answers', 'evidence', 'entity_masks', 'structure_ok')}
    provenance["x0_sha256"] = artifact.get("image_sha256")
    provenance["prompt_sha256"]["global"] = digest(prompt)
    provenance["attention"] = attention_provenance(artifact,
                                                   artifact["question_attention"])
    prov0 = reviewed.get("provenance") or {}
    provenance["visual_feedback"]["draft"] = {
        "image_sha256": artifact.get("image_sha256"),
        "prompt_hash": digest(prompt),
        "cache": prov0.get("cache"),
        "mode": prov0.get("mode"), "failures": prov0.get("failures") or {},
        "wall_ms": prov0.get("wall_ms"),
        "structure_timeout": bool(prov0.get("structure_timeout")),
        "structure_secs": prov0.get("structure_secs"),
        "n_timeouts": prov0.get("n_timeouts"),
        "model": prov0.get("model"), "endpoint": prov0.get("endpoint"),
        "source": prov0.get("source"), "returned_model": prov0.get("returned_model"),
        "usage": prov0.get("usage"), "secs": timings["review_secs"]}
    # question_attention() persisted attention.json; its records are plain CPU
    # lists, so nothing tensor-shaped leaks out of the review. Release whatever
    # the draft pass left in the allocator cache before branching (the backend
    # has already parked the text encoders) and record the post-review state.
    _release_memory()
    checkpoint("review")
    rounds.append({"round": 0, "image": artifact["image_path"], "mode": "native_draft",
                   "branch_step": None,
                   "score": {k: v for k, v in score.items() if k != "items"}})
    best = {"round": 0, "image": artifact["image_path"], "rate": score["rate"],
            "all_pass": score["all_pass"], "structure_ok": bool(reviewed["structure_ok"])}
    final_reviewed = reviewed
    status = "single_generation"
    # ---------------- controller batch + editor, then one repair generation ---
    if gate['repair_groups']:
        segments_by_id = {s["id"]: s for s in scene["segments"]}
        stage('llm_planning')
        try:
            actions = policy(scene, deepcopy(state), score, artifact)
        except ValueError as exc:
            # Preregistered §4.11 robustness: when the planner cannot produce a
            # valid action batch within its retry budget the repair is
            # non-executable. Keep the draft (x0), record the planning failure
            # and let the normal no-repair path finalize the arm instead of
            # turning the whole scene into a campaign error.
            actions = []
            provenance['planning_failed'] = {
                'code': 'planning_failed', 'error_code': 'planning_failed',
                'stage': 'llm_planning',
                'error': str(exc)[:400], 'draft_kept': True}
            print(json.dumps({'planning_failed': str(exc)[:400]},
                             ensure_ascii=False), flush=True)
        finally:
            plan = getattr(policy, 'last_plan', None)
            if plan is not None:
                _persist(out, 'planner.json', plan)
                provenance['planner'] = plan
        # Candidate constraints remain visible; failure categories do not skip LLM calls.
        candidate_constraints = list(getattr(policy, "last_constraints", []) or [])
        provenance["candidate_constraints"] = candidate_constraints
        provenance["protection"] = {
            "spec": dict(getattr(policy, "protection", {}) or {}),
            "planner": dict((getattr(policy, "last_plan", None) or {}).get("protection_summary") or {}),
        }
        print(json.dumps({"batch": [{"kind": a["kind"], "segment": a.get("segment_id"),
                                     "share": a.get("attention_share"),
                                     "rank_src": a.get("ranking_source")} for a in actions]},
                         ensure_ascii=False), flush=True)
        edited_groups = []
        applied = provenance["applied_actions"]
        stage('semantic_compression')
        if actions:
            for action in actions:
                missing = set(action['target_entity_ids']) - set(reviewed['entity_masks'])
                if missing:
                    provenance.setdefault('execution_blocks', []).append({
                        'action': action, 'reason': 'target_sam_mask_missing',
                        'missing_entity_ids': sorted(missing)})
                    continue
                sid = action.get("segment_id")
                seg = segments_by_id.get(sid) if sid else None
                before = None
                if sid:
                    cur = state["values"].get(sid, (seg or {}).get("text", ""))
                    before = cur
                _persist(out, 'compression.json', {
                    'current_action': action, 'applied_actions': list(applied),
                    'execution_blocks': provenance.get('execution_blocks', []),
                    'edit_rejections': provenance.get('edit_rejections', [])})
                try:
                    editor_out = editor(scene, deepcopy(state), action)
                except SemanticCompressionRejected as exc:
                    provenance.setdefault('edit_rejections', []).append(
                        {'action': action, 'reason': str(exc)})
                    continue
                try:
                    state = apply_edit(scene, state, editor_out)
                except ValueError as exc:
                    provenance.setdefault('edit_rejections', []).append(
                        {'action': action, 'reason': str(exc)})
                else:
                    edited_groups.append(action["group_id"])
                    text = editor_out.get("text") or ""
                    ratio = None
                    if before is not None and before.split():
                        ratio = round(multiset_retained(before, text), 4)
                    applied.append({
                        "kind": action.get("kind"),
                        "question_id": action.get("question_id"),
                        "segment_id": sid,
                        "entity_id": (seg or {}).get("entity_id"),
                        "group_id": action.get("group_id"),
                        "min_keep": action.get("min_keep"),
                        "source_group_id": action.get('source_group_id'),
                        "target_entity_ids": action.get('target_entity_ids'),
                        "reason": action.get('reason'),
                        "attention_score": action.get('attention_score'),
                        "attention_rank": action.get('attention_rank'),
                        "attention_share": action.get("attention_share"),
                        "ranking_source": action.get("ranking_source"),
                        "signal": ('attention_conditioned_llm'
                                   if action.get('attention_score') is not None else 'llm_without_attention'),
                        "editor_text_sha256": digest(text),
                        "text_before": before,
                        "text_after": text,
                        "compression": editor_out.get('provenance'),
                        "word_ratio": ratio})
        provenance["atten_signal_counts"] = action_signals(applied)
        _persist(out, 'compression.json', {
            'applied_actions': list(applied),
            'execution_blocks': provenance.get('execution_blocks', []),
            'edit_rejections': provenance.get('edit_rejections', [])})
        # Below-threshold groups cannot be skipped by the planner. Execution
        # failures remain explicit rather than being labelled a planning skip.
        provenance["controller"] = {
            "offered_actions": len(actions or []),
            "applied_actions": len(applied),
            "rejected_actions": len(provenance.get('edit_rejections', [])),
            "blocked_actions": len(provenance.get('execution_blocks', [])),
            "model_called": bool((provenance.get('planner') or {}).get('model_called')),
            "no_edit": not actions,
            "edited_groups": edited_groups,
        }
        state = update_groups(state, applied, scene)
        unfulfilled = [g for g in gate['repair_groups'] if state['groups'][g] != 'active']
        provenance['group_activation'] = {
            'rule': 'draft_group75_then_accepted_llm_actions', 'structure_gate': 'recorded',
            'required_repair_groups': gate['repair_groups'],
            'unfulfilled_groups': unfulfilled,
            'failed_kinds': failed_kinds(scene, score),
            'candidate_constraints': candidate_constraints,
            'active_groups': [g for g, v in state['groups'].items() if v == 'active'],
            'cached_groups': [g for g, v in state['groups'].items() if v == 'cached']}
        if unfulfilled:
            # Do not execute a partial batch while reporting that all required
            # groups entered repair. Failed execution consumes no repair image.
            decision = {
                "scope": "no_repair",
                "structure_ok": bool(reviewed.get("structure_ok")),
                "structure_gate": "recorded",
                "active_groups": [g for g, v in state["groups"].items() if v == "active"],
                "reasons": ["Required repair groups lack executable edits; see blocks and rejections"],
                "unfulfilled_groups": unfulfilled,
                "no_repair_reason": ("planning_failed" if provenance.get('planning_failed')
                                     else "execution_blocked" if provenance.get('execution_blocks')
                                     else "edit_batch_rejected"),
                "execution_error_code": ("planning_failed" if provenance.get('planning_failed')
                                         else None),
                "ownership": None}
            scope, owners = "no_repair", None
        else:
            stage('regional_scope')
            try:
                scope, owners, decision = decide_execution_scope(
                    scene, state, reviewed, backend, draft_image=artifact["image_path"])
            except RuntimeError as exc:
                # Pre-registered §4.11 execution-failure fallback: a blocked scope
                # is recorded as no_repair and the draft stays selected.  The
                # campaign must not turn this into an error, and no partial repair
                # image is produced (the draft image is still on disk).
                code = getattr(exc, 'error_code', 'localization_failed')
                decision = dict(getattr(exc, 'scope_decision', {}) or {})
                decision.update({
                    'scope': 'no_repair',
                    'executed_mode': 'no_repair',
                    'no_repair_reason': 'execution_blocked',
                    'execution_error_code': code,
                    'execution_error': str(exc),
                    'active_groups': [g for g, v in state["groups"].items() if v == "active"],
                    'reasons': [str(exc)],
                    'unfulfilled_groups': [],
                    'ownership': None})
                scope, owners = 'no_repair', None
                provenance['execution_blocked'] = {
                    'error_code': code, 'error': str(exc),
                    'stage': 'regional_scope', 'draft_kept': True,
                    'scope_decision': getattr(exc, 'scope_decision', None)}
                _persist(out, 'decision.json', {
                    'scope_decision': getattr(exc, 'scope_decision', {}),
                    'fallback': provenance['execution_blocked'],
                    'planner': provenance.get('planner'), 'actions': list(applied),
                    'execution_blocks': provenance.get('execution_blocks', []),
                    'edit_rejections': provenance.get('edit_rejections', [])})
        provenance["scope_decision"] = decision
        provenance["requested_branch"] = scope
        active = decision["active_groups"]
        if owners is not None:
            provenance["masks"] = {
                "mask_source": decision['ownership']['mask_source'],
                "entity_mask_sha256": decision['ownership'].get('entity_mask_sha256', {}),
                "latent_grid": list(latent_grid(backend)),
                "group_coverage": {gid: round(float(m.float().mean()), 6)
                                   for gid, m in owners.items()},
                "latent_cells": {gid: int(m.sum()) for gid, m in owners.items()}}
        # Auditability: the scope decision and the applied edit batch must be on
        # disk before the repair attempt. If the repair OOMs, this file is the
        # only surviving record of what was decided and what was edited.
        decision_record = {
            "version": "lsda-gca-decision-v1",
            "scene_id": scene["id"],
            "group_gate": gate,
            "scope_decision": decision,
            "executed_mode": scope,
            "candidate_constraints": provenance["candidate_constraints"],
            "mask_source": (decision.get("ownership") or {}).get("mask_source"),
            "overlap": (decision.get("ownership") or {}).get("overlap"),
            "draft": {"rate": score["rate"],
                      "all_pass": bool(score["all_pass"]),
                      "structure_ok": bool(reviewed.get("structure_ok")),
                      "structure_timeout": bool(
                          (reviewed.get("provenance") or {}).get("structure_timeout"))},
            "applied_actions": [
                {"segment_id": a.get("segment_id"), "entity": a.get("entity_id"),
                 "min_keep": a.get("min_keep"),
                 "attention_share": a.get("attention_share"),
                 "ranking_source": a.get("ranking_source")}
                for a in applied],
            "compressed_count": len(applied),
            "actions": list(applied),
            "edit_rejections": provenance.get('edit_rejections', []),
            "execution_blocks": provenance.get('execution_blocks', []),
            "planner": provenance.get('planner'),
            "masks": provenance["masks"],
            "ts": time.strftime("%m-%d %H:%M:%S")}
        if provenance.get("execution_blocked") or provenance.get("planning_failed"):
            # Pre-registered execution-failure fallback (main plan 4.11): the
            # no-repair outcome must stay auditable next to the scope decision.
            decision_record["fallback"] = (provenance.get("execution_blocked")
                                           or provenance.get("planning_failed"))
        _persist(out, "decision.json", decision_record)
        _release_memory()
        checkpoint("pre_repair")
        if scope == "no_repair":
            print(json.dumps({"scope": scope, "reasons": decision["reasons"],
                              "no_repair_reason": decision.get("no_repair_reason")},
                             ensure_ascii=False), flush=True)
            status = "no_repair"
        else:
            t0 = time.time()
            if scope != "regional_reuse":
                raise RuntimeError("unexecutable repair scope %r" % (scope,))
            group_prompts = {g: compose(scene, state, g)[0] for g in active}
            _persist(out, 'group_prompts.json', group_prompts)
            provenance["prompt_sha256"]["groups"] = {
                g: digest(p) for g, p in group_prompts.items()}
            stage('regional_generation')
            artifact2 = backend.repair_with_trajectory(
                scene, state, artifact["trajectory"], owners, bs,
                str(out / "repair"), active, group_prompts)
            memory["group_forward"] = artifact2.get("memory")
            checkpoint("repair")
            mode = artifact2.get("mode")
            if mode != "regional_reuse":
                raise RuntimeError("grouped repair returned mode=%r" % (mode,))
            if not artifact2.get('audit') or any(a['cached_max_error'] != 0.0 for a in artifact2['audit']):
                error = RuntimeError('Regional repair did not preserve the cached latent trajectory')
                error.error_code = 'trajectory_invariant_failed'
                raise error
            provenance.update(
                executed_mode=mode, branch_step=artifact2["branch_step"],
                active_groups=artifact2["active_groups"],
                cached_groups=artifact2["cached_groups"],
                mask_coverage=artifact2["mask_coverage"],
                audit=artifact2["audit"],
                n_steps_skipped=artifact2["n_steps_skipped"],
                replayed_steps=artifact2["replayed_steps"])
            if artifact2.get("audit"):
                provenance["cached_max_error_max"] = max(
                    a["cached_max_error"] for a in artifact2["audit"])
                provenance["frozen_delta_max"] = max(
                    a["frozen_delta_max"] for a in artifact2["audit"])
            timings["repair_secs"] = round(time.time() - t0, 1)
            provenance["x1_sha256"] = artifact2.get("image_sha256")
            repair_prompt = compose(scene, state)[0]
            t0 = time.time()
            stage('repair_review')
            reviewed2 = _run_review(scene, artifact2, reviewer, cache_root,
                                    prompt_hash=digest(repair_prompt),
                                    stats=review_stats,
                                    review_mode=review_mode)
            timings["review_secs"] = round((timings["review_secs"] or 0) +
                                           (time.time() - t0), 1)
            score2 = grade(scene, reviewed2["answers"])
            _persist(out, 'repair_review.json', {'review': reviewed2, 'score': score2})
            prov1 = reviewed2.get("provenance") or {}
            provenance["visual_feedback"]["repair"] = {
                "image_sha256": artifact2.get("image_sha256"),
                "prompt_hash": digest(repair_prompt),
                "cache": prov1.get("cache"),
                "mode": prov1.get("mode"),
                "failures": prov1.get("failures") or {},
                "structure_timeout": bool(prov1.get("structure_timeout")),
                "structure_secs": prov1.get("structure_secs"),
                "n_timeouts": prov1.get("n_timeouts"),
                "wall_ms": prov1.get("wall_ms"),
                "model": prov1.get("model"), "endpoint": prov1.get("endpoint"),
                "source": prov1.get("source"),
                "returned_model": prov1.get("returned_model"),
                "usage": prov1.get("usage"),
                "secs": round(time.time() - t0, 1)}
            rounds.append({"round": 1, "image": artifact2["image_path"],
                           "mode": provenance["executed_mode"],
                           "branch_step": provenance["branch_step"],
                           "active_groups": provenance["active_groups"],
                           "score": {k: v for k, v in score2.items() if k != "items"}})
            rec2 = {"round": 1, "image": artifact2["image_path"], "rate": score2["rate"],
                    "all_pass": score2["all_pass"],
                    "structure_ok": bool(reviewed2["structure_ok"])}
            key_draft = selection_key(best)
            key_repair = selection_key(rec2)
            if key_repair < key_draft:      # ties keep the draft (x0)
                best = rec2
                final_reviewed = reviewed2
            status = "two_generations"
            provenance["selection"] = {
                "key_draft": key_draft, "key_repair": key_repair,
                "selected": "draft" if best["round"] == 0 else "repair",
                "rule": "lexicographic(argmax c(x), argmax S(x)); tie retains x0"}
    else:
        decision = {'scope': 'no_repair', 'active_groups': [],
                    'cached_groups': gate['keep_groups'],
                    'no_repair_reason': 'group_threshold_skip',
                    'reasons': ['Every draft group has required-question pass rate >= 75%']}
        provenance.update(scope_decision=decision, requested_branch='no_repair',
                          cached_groups=gate['keep_groups'])
        _persist(out, 'decision.json', {'scene_id': scene['id'], 'group_gate': gate,
                                      'scope_decision': decision, 'actions': []})
    timings["total_secs"] = round(time.time() - t_start, 1)
    provenance["review_mode"] = review_mode or prov0.get("mode")
    if provenance["executed_mode"] == "regional_reuse":
        provenance["arm"] = "gca_group"
    else:
        provenance["arm"] = "draft"
    audit = {"scene_id": scene["id"], "arm": provenance["arm"],
             "executed_mode": provenance["executed_mode"],
             "branch_step": provenance["branch_step"],
             "n_steps_skipped": provenance["n_steps_skipped"],
             "x0_sha256": provenance["x0_sha256"],
             "x1_sha256": provenance["x1_sha256"],
             "prompt_sha256": provenance["prompt_sha256"],
             "attention": provenance["attention"],
             "atten_signal_counts": provenance["atten_signal_counts"],
             "visual_feedback": provenance["visual_feedback"],
             "masks": provenance["masks"],
              "candidate_constraints": provenance["candidate_constraints"],
             "memory": provenance["memory"],
             "review_cache": provenance["review_cache"],
             "review_mode": provenance["review_mode"],
             "selection_uses": ("review_of_x1"
                                if provenance["x1_sha256"] else "review_of_x0")}
    summary = {"version": "lsda-gca-run-v2", "pipeline_revision": PIPELINE_REVISION,
               "scene_id": scene["id"], "seed": seed, "status": status,
               "content_protection": (getattr(policy, "protection", None) or {}).get("label", "none") if isinstance(getattr(policy, "protection", None), dict) else "none",
               "group_gate": gate,
               "metric": "required_question_mean_v1",
               "selected_round": best["round"], "selected_image": best["image"],
               "selected_rate": best["rate"], "selected_all_pass": best["all_pass"],
               "selected_structure_ok": best["structure_ok"],
               "rounds": rounds,
               "audit": audit,
               "entity_masks": reviewed.get("entity_masks") or {},
               "entity_masks_reference": "draft",
               "selected_review": final_reviewed,
               "no_repair_reason": (provenance.get('scope_decision') or {}).get('no_repair_reason'),
               "branch": provenance, "timings": timings,
               "review_cache": provenance["review_cache"],
               "planner": {"kind": policy.kind,
                           "policy": type(policy).__name__},
               "acceptance": "explicit scope decision; Eq.(gca_replay) regional reuse; "
                             "lexicographic (c,S) selection, tie->draft",
               "ts": time.strftime("%m-%d %H:%M:%S")}
    summary['execution'] = {
        'sam_ran': 'segmentation' in provenance,
        'planner_called': bool((provenance.get('planner') or {}).get('model_called')),
        'offered_actions': (provenance.get('controller') or {}).get('offered_actions', 0),
        'compressed_entries': len(provenance['applied_actions']),
        'blocked_actions': len(provenance.get('execution_blocks', [])),
        'rejected_actions': len(provenance.get('edit_rejections', [])),
        'repair_generated': bool(provenance['x1_sha256']),
        'repair_selected': best['round'] == 1,
        'required_repair_groups': gate['repair_groups'],
        'unfulfilled_groups': (provenance.get('group_activation') or {}).get('unfulfilled_groups', []),
        'outcome': ('group_threshold_skip' if not gate['repair_groups'] else
                    'repair_adopted' if best['round'] == 1 else
                    'repair_not_adopted' if status == 'two_generations' else
                    summary['no_repair_reason'])}
    if provenance.get('execution_blocked') or provenance.get('planning_failed'):
        summary['execution']['fallback'] = (provenance.get('execution_blocked')
                                            or provenance.get('planning_failed'))
    if provenance["executed_mode"] == "regional_reuse":
        assert summary["branch"]["executed_mode"] == "regional_reuse"
        assert provenance["audit"], "regional repair must record its step audit"
        # The normative invariant: replay composes M_C * zbar_{k+1}, i.e. every
        # cached latent cell holds the parent state verbatim. Any drift here is
        # a real bug.
        bad = [a for a in provenance["audit"] if a["cached_max_error"] != 0.0]
        assert not bad, "cached regions were overwritten: %r" % (bad[:2],)
        # frozen_delta_max is a diagnostic, not an error. It measures how much a
        # naive freeze (holding z_k instead of parent z_{k+1}) would have
        # discarded, so with cached cells it is nonzero by construction; the
        # cached side is owned by replay and verified by cached_max_error above.
        assert provenance["n_steps_skipped"] >= 0
    stage('complete')
    _persist(out, "summary.json", summary)
    print(json.dumps({"lsda_gca": {"scene": scene["id"], "sel_round": best["round"],
                                   "rate": round(best["rate"], 3), "status": status,
                                   "mode": provenance["executed_mode"],
                                   "repair_secs": timings["repair_secs"]}},
                     ensure_ascii=False), flush=True)
    return summary


def group_owner_masks_local(scene, entity_masks, grid, device, *, image=None, active_groups=None):
    """Reuse persisted SAM masks. No segmentation rerun or rectangular fallback."""
    import torch
    from .masks import owner_masks
    return owner_masks(scene, entity_masks, grid, device, torch.float16, image=image, active_groups=active_groups)


# ---------------------------------------------------------------------------
# S4/E3: full_select, generic_rewrite, culture_trip and sld_adapter arms.
#
# Everything below is additive: the three pre-existing arms keep their exact
# code paths and output files.  The new arms write their canonical artifacts in
# the same <campaign root>/<scene id>/<arm>/ layout, and always persist
#   image.png (under variant sub-directories), meta.json (per-image sha256) and
#   prompt.txt (the exact prompt that was scored).
# ---------------------------------------------------------------------------
_NEW_ARMS = ("full_select", "generic_rewrite", "culture_trip", "sld_adapter")
_LLM_ARMS = ("generic_rewrite", "culture_trip", "sld_adapter")
_ARM_RESULT_FILES = {
    "full_select": "full_select.json",
    "generic_rewrite": "generic_rewrite.json",
    "culture_trip": "culture_trip.json",
    "sld_adapter": "sld_adapter.json",
}
_PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
_MAX_REWRITE_REQUESTS = 3
_MAX_LLM_ATTEMPTS = 3
_ENTITY_KB_VERSION = "lsda-gca-entity-kb-v1"
_ENTITY_KB_CACHE = {}


def _fresh(out_dir):
    """Require an empty output directory (the campaign treats runs as immutable)."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("fresh dir required")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _normalize_prompt(text):
    """One-line normalized prompt text; whitespace never changes the image."""
    return " ".join(str(text or "").split())


def _word_limit(backend):
    return int((getattr(backend, "config", {}) or {}).get("max_sequence_length", 512))


def _load_skill(name):
    path = _PROMPTS_DIR / name
    if not path.is_file():
        raise FileNotFoundError("missing arm prompt skill: " + str(path))
    return path.read_text(encoding="utf-8")


def _skill_prompt(name, payload):
    """Fixed skill template plus one JSON input block (no surprise instructions)."""
    return _load_skill(name).rstrip() + "\n" + json.dumps(payload, ensure_ascii=False, indent=1)


def _llm_provenance(provenance):
    provenance = provenance or {}
    keys = ("model", "returned_model", "endpoint", "temperature", "usage", "finish_reason")
    return {key: provenance[key] for key in keys if key in provenance}


def _llm_json(client, skill, payload, *, images=()):
    if client is None:
        raise ValueError("this arm requires the configured LLM client")
    response, provenance = client.request(_skill_prompt(skill, payload), list(images))
    if not isinstance(response, dict):
        raise ValueError("arm LLM must return one JSON object")
    return response, provenance


def _response_prompt(response, key="prompt"):
    value = response.get(key) if isinstance(response, dict) else None
    if not isinstance(value, str) or not value.strip():
        return None
    return _normalize_prompt(value)


def _structural_clauses(scene):
    """The immutable non-knowledge parts of a prompt, mirroring core.compose()."""
    clauses = [_normalize_prompt(scene["scene"])]
    for entity in scene["entities"]:
        placement = (", " + entity["placement"]) if entity.get("placement") else ""
        clauses.append(_normalize_prompt(entity["name"] + placement + "."))
    for relation in scene.get("relations", []):
        statement = relation_statement(relation["text"])
        if statement:
            clauses.append(_normalize_prompt(statement))
    return [clause for clause in clauses if clause]


def scene_prompt_errors(scene, text, *, word_limit=None):
    """Validate that a rewritten prompt keeps the immutable scene structure.

    Rewrites may only change knowledge clauses.  Scene skeleton, entity name
    and placement clauses, and relation sentences must all still be present.
    This is the mechanical half of the constraint; the prompt templates instruct
    the LLM on the semantic half (no new entities/relations/cultures).
    """
    if not isinstance(text, str):
        return ["prompt must be a string"]
    body = _normalize_prompt(text)
    if not body:
        return ["prompt is empty"]
    errors = ["missing structural clause: " + clause[:120]
              for clause in _structural_clauses(scene) if clause not in body]
    if word_limit is not None and len(tokens(body)) > int(word_limit):
        errors.append("length %d words exceeds limit %d" % (len(tokens(body)), int(word_limit)))
    return errors


def _generation_record(artifact, prompt, *, variant, seed):
    path = artifact["image_path"]
    try:
        size = os.path.getsize(path)
    except OSError:
        size = None
    return {"variant": variant, "image": str(path),
            "image_sha256": image_sha256(artifact),
            "prompt": prompt, "prompt_sha256": digest(prompt),
            "seed": int(seed), "size": size}


def _score_record(reviewed, score):
    return {"rate": score["rate"], "all_pass": bool(score["all_pass"]),
            "structure_ok": bool(reviewed.get("structure_ok")),
            "failed_ids": list(score.get("failed_ids") or [])}


def _review_record(reviewed):
    return {"answers": reviewed.get("answers"),
            "structure_ok": bool(reviewed.get("structure_ok")),
            "evidence": reviewed.get("evidence"),
            "provenance": reviewed.get("provenance")}


def _generate_reviewed(scene, backend, reviewer, out_dir, *, seed, prompt, spans,
                       capture, review_mode, cache_root, review_stats=None):
    """One whole-image generation plus one reviewed score in an explicit dir."""
    generator = backend.generate_with_trajectory if capture else backend.generate_fast
    artifact = generator(prompt, spans, int(seed), str(out_dir))
    if not artifact.get("ok"):
        raise RuntimeError("generation failed with status %r" % (artifact.get("status"),))
    stats = (review_stats if review_stats is not None
             else {"hits": 0, "misses": 0, "root": str(cache_root)})
    reviewed = _run_review(scene, artifact, reviewer, cache_root,
                           prompt_hash=digest(prompt), stats=stats,
                           review_mode=review_mode)
    return artifact, reviewed, grade(scene, reviewed["answers"]), stats


def _persist_arm(out, arm, *, scene, seed, status, prompt, variants,
                 selected_variant, selection=None, budget=None, failures=None,
                 extra=None):
    """Canonical per-arm artifacts: prompt text plus meta.json with every sha256."""
    out = Path(out)
    selected = variants[selected_variant]
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")
    meta = {"version": "lsda-gca-arm-meta-v1", "arm": arm, "scene_id": scene["id"],
            "seed": int(seed), "status": status,
            "selected_variant": selected_variant,
            "selected_image": selected["image"],
            "selected_image_sha256": selected["image_sha256"],
            "prompt": {"text": prompt, "sha256": digest(prompt)},
            "variants": {name: dict(record) for name, record in variants.items()},
            "selection": selection or {},
            "budget": budget or {},
            "failures": list(failures or []),
            "extra": extra or {},
            "ts": time.strftime("%m-%d %H:%M:%S")}
    _persist(out, "meta.json", meta)
    return meta


def _pick_by_key(records, order):
    """Lexicographic (c,S) selection: strictly better only; ties keep order[0]."""
    best = order[0]
    for name in order[1:]:
        if selection_key(records[name]) < selection_key(records[best]):
            best = name
    return best


def second_candidate_seed(config, seed):
    """Pre-registered second FULL candidate seed (201 -> 202); offset otherwise."""
    if int(seed) == 201:
        return 202
    return int(seed) + 1


def failure_feedback(scene, reviewed, score):
    """Coarse online failure rows: qid, question, dimension, evidence, status.

    Deliberately excludes segment ids, compression text, attention ranks, SAM
    masks and GCAG actions: the generic rewriter only gets what a failure report
    would show a human editor.
    """
    questions = {q["id"]: q for q in scene["questions"]}
    evidence = reviewed.get("evidence") or {}
    items = score.get("items") or {}
    rows = []
    for qid in score.get("failed_ids") or []:
        question = questions.get(qid)
        if question is None:
            continue
        rows.append({"question_id": qid, "question": question["question"],
                     "dimension": question["dimension"],
                     "evidence": evidence.get(qid, ""),
                     "status": items.get(qid, "fail")})
    return rows


# ---------------------------------------------------------------------------
# Arm: full_select (plan section 2.3, FULL-2)
# ---------------------------------------------------------------------------
def run_full_select(scene, backend, reviewer, out_dir, *, seed=201, review_mode=None):
    """Two FULL candidates (seed 201 and 202), same reviewer, lexicographic pick."""
    validate(scene)
    out = _fresh(out_dir)
    state = initial_state(scene)
    prompt, spans = compose(scene, state)
    cache_root = _review_cache_root(out)
    seed_b = second_candidate_seed(getattr(backend, "config", {}) or {}, seed)
    if seed_b == int(seed):
        raise ValueError("second candidate seed must differ from the base seed")
    candidates, records = {}, {}
    for name, candidate_seed in (("candidate_a", int(seed)), ("candidate_b", seed_b)):
        artifact, reviewed, score, stats = _generate_reviewed(
            scene, backend, reviewer, out / name, seed=candidate_seed,
            prompt=prompt, spans=spans, capture=False,
            review_mode=review_mode, cache_root=cache_root)
        record = _generation_record(artifact, prompt, variant=name, seed=candidate_seed)
        record.update({"score": _score_record(reviewed, score),
                       "review": _review_record(reviewed),
                       "review_cache": stats})
        candidates[name] = record
        records[name] = record["score"]
        _persist(out / name, "candidate.json", record)
    selected = _pick_by_key(records, ["candidate_a", "candidate_b"])
    selection = {"selected": selected,
                 "key_candidate_a": selection_key(records["candidate_a"]),
                 "key_candidate_b": selection_key(records["candidate_b"]),
                 "rule": "lexicographic (c,S); strict improvement only; tie -> candidate_a"}
    payload = {"version": "lsda-gca-full-select-v1", "arm": "full_select",
               "scene_id": scene["id"], "seed_base": int(seed),
               "second_seed": seed_b, "prompt": prompt,
               "prompt_sha256": digest(prompt), "status": "two_generations",
               "failures": [],
               "candidates": candidates, "selected": selected,
               "selection": selection,
               "budget": {"generations": 2, "reviews": 2, "llm_calls": 0}}
    _persist(out, "full_select.json", payload)
    _persist_arm(out, "full_select", scene=scene, seed=seed,
                 status="two_generations", prompt=prompt, variants=candidates,
                 selected_variant=selected, selection=selection,
                 budget={"generations": 2, "reviews": 2, "llm_calls": 0},
                 extra={"second_seed": seed_b})
    print(json.dumps({"full_select": {
        "scene": scene["id"], "selected": selected,
        "rate_a": round(records["candidate_a"]["rate"], 3),
        "rate_b": round(records["candidate_b"]["rate"], 3)}}, ensure_ascii=False), flush=True)
    return payload


# ---------------------------------------------------------------------------
# Arm: generic_rewrite (plan section 2.4)
# ---------------------------------------------------------------------------
def run_generic_rewrite(scene, backend, reviewer, out_dir, *, seed=201,
                        review_mode=None, llm_client=None):
    """Draft FULL -> plain failure report -> one whole-prompt rewrite -> one regen."""
    if llm_client is None:
        raise ValueError("generic_rewrite requires the configured planner client")
    validate(scene)
    out = _fresh(out_dir)
    state = initial_state(scene)
    draft_prompt, draft_spans = compose(scene, state)
    cache_root = _review_cache_root(out)
    word_limit = _word_limit(backend)
    artifact0, reviewed0, score0, stats0 = _generate_reviewed(
        scene, backend, reviewer, out / "initial", seed=seed, prompt=draft_prompt,
        spans=draft_spans, capture=False, review_mode=review_mode, cache_root=cache_root)
    draft = _generation_record(artifact0, draft_prompt, variant="initial", seed=seed)
    draft.update({"score": _score_record(reviewed0, score0),
                  "review": _review_record(reviewed0), "review_cache": stats0})
    _persist(out / "initial", "candidate.json", draft)
    failures_rows = failure_feedback(scene, reviewed0, score0)
    rewrite = {"requested": 0, "attempts": [], "fallback": False,
               "fallback_reason": None, "request_errors": [],
               "input_failure_rows": failures_rows,
               "final_prompt": draft_prompt, "final_prompt_sha256": digest(draft_prompt)}
    rewritten_prompt = None
    previous = None
    for attempt in range(1, _MAX_REWRITE_REQUESTS + 1):
        payload = {"scene_id": scene["id"], "max_words": word_limit,
                   "current_prompt": draft_prompt,
                   "failure_feedback": failures_rows,
                   "entities": [{"id": e["id"], "name": e["name"],
                                 "placement": e.get("placement")}
                                for e in scene["entities"]],
                   "relation_sentences": [relation_statement(r["text"])
                                          for r in scene.get("relations", [])],
                   "attempt": attempt}
        if previous is not None:
            payload["previous_attempt"] = previous.get("prompt")
            payload["previous_validation_errors"] = previous.get("errors")
        rewrite["requested"] += 1
        try:
            response, provenance = _llm_json(llm_client, "generic_rewriter.md", payload)
        except Exception as exc:  # transport/parse failure: counted, then retried
            rewrite["request_errors"].append("%s: %s" % (type(exc).__name__, exc))
            rewrite["attempts"].append({"attempt": attempt, "ok": False,
                                        "error": rewrite["request_errors"][-1]})
            continue
        text = _response_prompt(response, "rewritten_prompt")
        errors = scene_prompt_errors(scene, text, word_limit=word_limit)
        rewrite["attempts"].append({
            "attempt": attempt, "ok": not errors, "errors": errors,
            "llm": _llm_provenance(provenance),
            "changes": response.get("changes"), "reason": response.get("reason"),
            "prompt": text, "prompt_sha256": digest(text) if text else None})
        if not errors:
            rewritten_prompt = text
            break
        previous = {"prompt": text, "errors": errors}
    if rewritten_prompt is None:
        reason = "feedback_rewrite_fallback"
        rewrite.update(fallback=True, fallback_reason=reason)
        failures = [{"code": reason,
                     "detail": "rewrite failed within %d requests (validation=%r, errors=%r)"
                               % (_MAX_REWRITE_REQUESTS,
                                  [a.get("errors") for a in rewrite["attempts"]],
                                  rewrite["request_errors"])}]
        selected, status = "initial", "single_generation_fallback"
        variants = {"initial": draft}
        final_prompt = draft_prompt
        regenerated = None
        selection = {"selected": selected,
                     "key_initial": selection_key(draft["score"]),
                     "key_rewritten": None,
                     "rule": "rewrite not executed; pre-registered fallback keeps draft x0"}
        budget = {"generations": 1, "reviews": 1, "llm_calls": rewrite["requested"]}
    else:
        try:
            artifact1, reviewed1, score1, stats1 = _generate_reviewed(
                scene, backend, reviewer, out / "rewritten", seed=seed,
                prompt=rewritten_prompt, spans=None, capture=False,
                review_mode=review_mode, cache_root=cache_root)
        except RuntimeError as exc:
            # The rewrite passed word-level validation but the backend T5 token
            # gate rejected it.  This is the pre-registered failure path: keep
            # the draft x0 image and record the fallback, exactly as for a
            # rewrite that fails validation (never drop the arm-scene).
            if "length_blocked_full" not in str(exc):
                raise
            reason = "length_blocked_full_fallback"
            rewrite.update(fallback=True, fallback_reason=reason)
            failures = [{"code": reason,
                         "detail": "rewritten prompt failed the backend T5 token "
                                   "gate; pre-registered fallback keeps the draft x0"}]
            selected, status = "initial", "single_generation_fallback"
            variants = {"initial": draft}
            regenerated = None
            final_prompt = draft_prompt
            selection = {"selected": selected,
                         "key_initial": selection_key(draft["score"]),
                         "key_rewritten": None,
                         "rule": "rewritten prompt blocked by the T5 token gate; "
                                 "pre-registered fallback keeps the draft x0"}
            budget = {"generations": 1, "reviews": 1,
                      "llm_calls": rewrite["requested"]}
        else:
            regenerated = _generation_record(artifact1, rewritten_prompt,
                                             variant="rewritten", seed=seed)
            regenerated.update({"score": _score_record(reviewed1, score1),
                                "review": _review_record(reviewed1),
                                "review_cache": stats1})
            _persist(out / "rewritten", "candidate.json", regenerated)
            variants = {"initial": draft, "rewritten": regenerated}
            records = {"initial": draft["score"], "rewritten": regenerated["score"]}
            selected = _pick_by_key(records, ["initial", "rewritten"])
            final_prompt = rewritten_prompt if selected == "rewritten" else draft_prompt
            status = "two_generations"
            failures = []
            selection = {"selected": selected,
                         "key_initial": selection_key(records["initial"]),
                         "key_rewritten": selection_key(records["rewritten"]),
                         "rule": "lexicographic (c,S); strict improvement only; tie -> draft x0"}
            budget = {"generations": 2, "reviews": 2,
                      "llm_calls": rewrite["requested"]}
    rewrite.update(final_prompt=final_prompt, final_prompt_sha256=digest(final_prompt))
    payload = {"version": "lsda-gca-generic-rewrite-v1", "arm": "generic_rewrite",
               "scene_id": scene["id"], "seed": int(seed), "status": status,
               "failures": failures,
               "failure_feedback": failures_rows, "rewrite": rewrite,
               "draft": draft, "regenerated": regenerated,
               "selected": selected, "selection": selection, "budget": budget}
    _persist(out, "generic_rewrite.json", payload)
    _persist_arm(out, "generic_rewrite", scene=scene, seed=seed, status=status,
                 prompt=final_prompt, variants=variants, selected_variant=selected,
                 selection=selection, budget=budget, failures=failures,
                 extra={"rewrite": {"requested": rewrite["requested"],
                                    "fallback": rewrite["fallback"],
                                    "fallback_reason": rewrite["fallback_reason"]}})
    print(json.dumps({"generic_rewrite": {
        "scene": scene["id"], "selected": selected,
        "rewrite_attempts": rewrite["requested"],
        "fallback": rewrite["fallback"],
        "rate_initial": round(draft["score"]["rate"], 3),
        "rate_rewritten": (round(regenerated["score"]["rate"], 3)
                           if regenerated else None)}}, ensure_ascii=False), flush=True)
    return payload


# ---------------------------------------------------------------------------
# Arm: culture_trip (plan section 2.5, re-adapted Culture-TRIP reference)
# ---------------------------------------------------------------------------
def _local_repo_root():
    return Path(__file__).resolve().parents[2]


def _entity_kb_path():
    override = os.environ.get("GENLSDA_ENTITY_KB")
    if override:
        return Path(override)
    return _PROMPTS_DIR / "entity_kb_541.json"


def _knowledge_from_file(path):
    entry = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return {"slug": Path(path).parent.name,
            "name": entry.get("name"), "culture": entry.get("culture"),
            "knowledge": entry.get("knowledge"),
            "visual_cues": list(entry.get("visual_cues") or []),
            "web_facts": [{key: fact.get(key) for key in
                           ("fact", "dimension", "required", "question",
                            "source_url", "quote")}
                          for fact in (entry.get("web_facts") or [])]}


def _load_entity_kb(scene):
    """Compact entity KB for the 541 prompts; fallback: scene provenance files.

    The compiled lsda-max/prompts/entity_kb_541.json is what ships to the remote
    host; the provenance fallback keeps local runs working before it is built.
    """
    path = _entity_kb_path()
    if path.is_file():
        key = str(path.resolve())
        if key not in _ENTITY_KB_CACHE:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("version") != _ENTITY_KB_VERSION:
                raise ValueError("unsupported entity knowledge base: " + key)
            _ENTITY_KB_CACHE[key] = payload
        payload = _ENTITY_KB_CACHE[key]
        entries = payload.get("entities") or {}
        index = (payload.get("entity_index") or {}).get(scene["id"]) or {}
        rows = {eid: entries[slug] for eid, slug in index.items() if slug in entries}
        if rows:
            return rows, key
    rows = {}
    root = _local_repo_root()
    for eid, relative in ((scene.get("provenance") or {}).get("entity_files") or {}).items():
        source = Path(relative)
        candidates = [source] if source.is_absolute() else [root / source, Path.cwd() / source]
        for candidate in candidates:
            if candidate.is_file():
                rows[eid] = _knowledge_from_file(candidate)
                break
    return rows, "scene.provenance.entity_files"


def _culture_facts(scene, knowledge):
    rows = []
    for entity in scene["entities"]:
        entry = knowledge.get(entity["id"]) or {}
        segments = [segment for segment in scene["segments"]
                    if segment["entity_id"] == entity["id"]]
        rows.append({"entity_id": entity["id"], "name": entity["name"],
                     "placement": entity.get("placement"),
                     "culture": entry.get("culture"),
                     "knowledge": entry.get("knowledge"),
                     "visual_cues": (entry.get("visual_cues") or [])[:8],
                     "web_facts": (entry.get("web_facts") or [])[:12],
                     "segment_texts": [{"segment_id": s["id"], "text": s["text"]}
                                       for s in segments]})
    return rows


def _culture_score(response):
    keys = ("cultural_relevance", "plausibility", "groundedness")
    return {key: response.get(key) for key in keys}


def run_culture_trip(scene, backend, reviewer, out_dir, *, seed=201,
                     review_mode=None, llm_client=None):
    """3 budget-matched LLM calls (refine, self-score, refine) plus one generation.

    The scene skeleton, entity/placement clauses and relation sentences are
    immutable; only knowledge clauses may change.  No selector: the final prompt
    is generation x0.  Overlong or failed refinements fall back to the FULL
    prompt and the reason is recorded (never a silent fallback).
    """
    if llm_client is None:
        raise ValueError("culture_trip requires the configured planner client")
    _ = reviewer, review_mode  # this arm has no online review (plan section 2.5)
    validate(scene)
    out = _fresh(out_dir)
    full_state = initial_state(scene)
    full_prompt, _ = compose(scene, full_state)
    base_prompt, _ = compose(scene, _names_only_state(scene))
    knowledge, knowledge_source = _load_entity_kb(scene)
    facts = _culture_facts(scene, knowledge)
    word_limit = _word_limit(backend)
    calls, failures, fallback = [], [], None
    final_prompt = full_prompt
    self_eval = None
    try:
        response, provenance = _llm_json(llm_client, "culture_trip_refine.md", {
            "scene_id": scene["id"], "base_prompt": base_prompt,
            "current_prompt": full_prompt, "entities": facts,
            "max_words": word_limit})
        prompt1 = _response_prompt(response)
        errors1 = scene_prompt_errors(scene, prompt1, word_limit=word_limit)
        calls.append({"call": 1, "kind": "refine",
                      "llm": _llm_provenance(provenance),
                      "prompt": prompt1, "errors": errors1,
                      "changes": response.get("changes")})
        if prompt1 is None or errors1:
            fallback = "invalid_refine_fallback"
            failures.append({"code": fallback,
                             "detail": "refine output failed validation: %r" % (errors1,)})
        else:
            response, provenance = _llm_json(llm_client, "culture_trip_score.md", {
                "scene_id": scene["id"], "prompt": prompt1,
                "entities": facts, "max_words": word_limit})
            self_eval = response
            calls.append({"call": 2, "kind": "score",
                          "llm": _llm_provenance(provenance),
                          "scores": _culture_score(response),
                          "issues": response.get("issues"),
                          "suggestions": response.get("suggestions")})
            response, provenance = _llm_json(llm_client, "culture_trip_feedback.md", {
                "scene_id": scene["id"], "prompt": prompt1,
                "self_eval": self_eval, "entities": facts,
                "max_words": word_limit})
            prompt2 = _response_prompt(response)
            errors2 = scene_prompt_errors(scene, prompt2, word_limit=word_limit)
            calls.append({"call": 3, "kind": "refine_feedback",
                          "llm": _llm_provenance(provenance),
                          "prompt": prompt2, "errors": errors2,
                          "addressed": response.get("addressed")})
            if prompt2 is not None and not errors2:
                final_prompt = prompt2
            else:
                fallback = "feedback_refine_invalid"
                final_prompt = prompt1
                failures.append({"code": fallback,
                                 "detail": "feedback refine failed validation: %r; "
                                           "keeping the validated step-1 prompt" % (errors2,)})
    except Exception as exc:
        fallback = fallback or "culture_trip_fallback"
        failures.append({"code": "culture_trip_fallback",
                         "detail": "%s: %s" % (type(exc).__name__, exc)})
        final_prompt = full_prompt
    if len(tokens(final_prompt)) > word_limit:
        fallback = fallback or "length_blocked"
        failures.append({"code": "length_blocked",
                         "detail": "refined prompt exceeds %d words; fall back to FULL prompt"
                                   % word_limit})
        final_prompt = full_prompt
    artifact = backend.generate_fast(final_prompt, None, seed, str(out / "generation"))
    if not artifact.get("ok"):
        if artifact.get("status") == "length_blocked_full" and final_prompt != full_prompt:
            fallback = fallback or "length_blocked"
            failures.append({"code": "length_blocked",
                             "detail": "token gate rejected the refined prompt; "
                                       "regenerating with the FULL prompt"})
            final_prompt = full_prompt
            artifact = backend.generate_fast(full_prompt, None, seed, str(out / "generation"))
        if not artifact.get("ok"):
            error = RuntimeError("generation failed with status %r"
                                 % (artifact.get("status"),))
            error.error_code = "generation_failed"
            raise error
    generation = _generation_record(artifact, final_prompt, variant="x0", seed=seed)
    status = "single_generation_fallback" if fallback else "single_generation"
    score_trace = {"version": "lsda-gca-culture-trip-trace-v1",
                   "scene_id": scene["id"], "seed": int(seed),
                   "knowledge_source": knowledge_source,
                   "calls": calls, "self_eval": self_eval,
                   "fallback": fallback, "failures": failures,
                   "final_prompt_sha256": digest(final_prompt)}
    _persist(out, "score_trace.json", score_trace)
    payload = {"version": "lsda-gca-culture-trip-v1", "arm": "culture_trip",
               "scene_id": scene["id"], "seed": int(seed),
               "knowledge_source": knowledge_source,
               "base_prompt": base_prompt, "prompt": final_prompt,
               "prompt_sha256": digest(final_prompt),
               "generation": generation, "score_trace": score_trace,
               "selected": "x0", "status": status, "failures": failures,
               "budget": {"generations": 1, "reviews": 0,
                          "llm_calls": len(calls)}}
    _persist(out, "culture_trip.json", payload)
    _persist_arm(out, "culture_trip", scene=scene, seed=seed, status=status,
                 prompt=final_prompt, variants={"x0": generation},
                 selected_variant="x0",
                 selection={"selected": "x0", "selector": None,
                            "rule": "no selector (plan section 2.5)"},
                 budget=payload["budget"], failures=failures,
                 extra={"knowledge_source": knowledge_source,
                        "llm_calls": len(calls), "fallback": fallback})
    print(json.dumps({"culture_trip": {
        "scene": scene["id"], "status": status, "llm_calls": len(calls),
        "fallback": fallback, "prompt_sha256": digest(final_prompt)}},
        ensure_ascii=False), flush=True)
    return payload


# ---------------------------------------------------------------------------
# Arm: sld_adapter (plan section 2.7, SLD-style adapter, SD3 only)
# ---------------------------------------------------------------------------
def _sld_targets(scene, reviewed, score):
    questions = {q["id"]: q for q in scene["questions"]}
    evidence = reviewed.get("evidence") or {}
    items = score.get("items") or {}
    rows = []
    for qid in score.get("failed_ids") or []:
        question = questions.get(qid)
        if question is None:
            continue
        rows.append({"question_id": qid, "question": question["question"],
                     "dimension": question["dimension"],
                     "entity_ids": list(question.get("entity_ids") or []),
                     "evidence": evidence.get(qid, ""),
                     "status": items.get(qid, "fail")})
    return rows


def _parse_sld_response(scene, response, target_ids, word_limit):
    errors = []
    if not isinstance(response, dict):
        return None, ["response must be a JSON object"]
    eid = response.get("entity_id")
    if eid is None:
        return None, ["controller returned no target entity"]
    entity = next((e for e in scene["entities"] if e["id"] == eid), None)
    if eid not in target_ids:
        errors.append("entity_id %r is not named by a failed required question" % (eid,))
    if entity is None:
        errors.append("unknown entity_id %r" % (eid,))
    operation = str(response.get("operation") or "").strip().lower().replace("-", "_")
    if operation in ("modify", "attr_modify", "attribute", "attribute_modification"):
        operation = "attribute_modify"
    if operation not in ("attribute_modify", "delete"):
        errors.append("operation must be attribute_modify or delete")
    segment_id = response.get("segment_id")
    segments = [s for s in scene["segments"] if s["entity_id"] == eid]
    if entity is not None and not segments:
        errors.append("target entity has no knowledge segment")
    elif entity is not None and segment_id not in {s["id"] for s in segments}:
        errors.append("segment_id %r does not belong to the target entity" % (segment_id,))
    new_text = response.get("new_text")
    if operation == "attribute_modify":
        if not isinstance(new_text, str) or not new_text.strip():
            errors.append("new_text required for attribute_modify")
        elif len(tokens(new_text.strip())) > 30:
            errors.append("new_text longer than 30 words")
        elif "\n" in new_text or "\r" in new_text:
            errors.append("new_text must be one line")
    if errors:
        return None, errors
    return {"entity_id": eid, "operation": operation,
            "segment_id": segment_id,
            "new_text": _normalize_prompt(new_text or ""),
            "reason": response.get("reason")}, []


def run_sld_adapter(scene, backend, reviewer, out_dir, *, seed=201, review_mode=None,
                    segmenter=None, llm_client=None, branch_step=None):
    """Draft FULL -> one LLM-picked object/operation -> DINO+SAM -> one repair.

    Adapter, not a reproduction: at most one failed object, one prompt-clause
    edit and one regional trajectory-reuse round.  Predictable adapter limits
    (no localized target, SAM failure, controller failure) keep the draft
    selected and record an explicit failure code; they never silently disappear.
    """
    if llm_client is None:
        raise ValueError("sld_adapter requires the configured planner client")
    if segmenter is None:
        raise ValueError("sld_adapter requires the Grounding-DINO + SAM segmenter")
    config = getattr(backend, "config", {}) or {}
    model_type = str(config.get("model_type") or "")
    if model_type and model_type != "sd3":
        error = RuntimeError("sld_adapter is an SD3-only adapter; got %r" % (model_type,))
        error.error_code = "generation_failed"
        raise error
    validate(scene)
    out = _fresh(out_dir)
    state = initial_state(scene)
    draft_prompt, draft_spans = compose(scene, state)
    cache_root = _review_cache_root(out)
    n_steps = int(config.get("steps", 28))
    bs = int(branch_step) if branch_step is not None else max(1, n_steps // 4)
    if not 0 < bs < n_steps:
        raise ValueError("branch_step must be an int in (0,%d)" % (n_steps,))
    artifact0, reviewed0, score0, stats0 = _generate_reviewed(
        scene, backend, reviewer, out / "draft", seed=seed, prompt=draft_prompt,
        spans=draft_spans, capture=True, review_mode=review_mode,
        cache_root=cache_root)
    draft = _generation_record(artifact0, draft_prompt, variant="draft", seed=seed)
    draft.update({"score": _score_record(reviewed0, score0),
                  "review": _review_record(reviewed0), "review_cache": stats0})
    _persist(out / "draft", "candidate.json", draft)
    word_limit = _word_limit(backend)
    record = {"version": "lsda-gca-sld-adapter-v1", "arm": "sld_adapter",
              "adapter": "SLD-style single-object adapter (Grounding DINO + SAM, one "
                         "regional trajectory-reuse round); not a reproduction",
              "scene_id": scene["id"], "seed": int(seed), "branch_step": bs,
              "draft": draft, "controller": {"attempts": [], "selected": None},
              "localization": None, "repair": None,
              "selection": {"selected": "draft",
                            "key_draft": selection_key(draft["score"]),
                            "key_repair": None,
                            "rule": "lexicographic (c,S); strict improvement only; "
                                    "tie -> draft"},
              "failures": [], "budget": {"generations": 1, "reviews": 1,
                                         "llm_calls": 0}}

    def finalize(status, selected="draft", variants=None, final_prompt=draft_prompt):
        record.update(status=status, selected=selected,
                      final_prompt=final_prompt,
                      prompt_sha256=digest(final_prompt))
        _persist(out, "sld_adapter.json", record)
        if record["failures"]:
            _persist(out, "failure.json", {"arm": "sld_adapter",
                                           "scene_id": scene["id"],
                                           "failures": record["failures"]})
        _persist_arm(out, "sld_adapter", scene=scene, seed=seed, status=status,
                     prompt=final_prompt, variants=variants or {"draft": draft},
                     selected_variant=selected,
                     selection=record["selection"], budget=record["budget"],
                     failures=record["failures"],
                     extra={"adapter": record["adapter"], "branch_step": bs,
                            "controller": record["controller"]["selected"],
                            "localization": record["localization"]})
        print(json.dumps({"sld_adapter": {
            "scene": scene["id"], "status": status, "selected": selected,
            "failures": [row["code"] for row in record["failures"]]}},
            ensure_ascii=False), flush=True)
        return record

    targets = _sld_targets(scene, reviewed0, score0)
    if not targets:
        record["repair"] = {"skipped": "no failed required questions in the draft review"}
        return finalize("single_generation")
    target_ids = {eid for row in targets for eid in row["entity_ids"]}
    chosen = None
    for attempt in range(1, _MAX_LLM_ATTEMPTS + 1):
        payload = {"scene_id": scene["id"], "draft_prompt": draft_prompt,
                   "max_words": word_limit, "failed_questions": targets,
                   "entities": [{"id": entity["id"], "name": entity["name"],
                                 "placement": entity.get("placement"),
                                 "segments": [{"segment_id": s["id"], "text": s["text"]}
                                              for s in scene["segments"]
                                              if s["entity_id"] == entity["id"]]}
                                for entity in scene["entities"]
                                if entity["id"] in target_ids],
                   "allowed_operations": ["attribute_modify", "delete"]}
        try:
            response, provenance = _llm_json(llm_client, "sld_controller.md", payload)
        except Exception as exc:
            record["controller"]["attempts"].append(
                {"attempt": attempt, "ok": False,
                 "error": "%s: %s" % (type(exc).__name__, exc)})
            record["budget"]["llm_calls"] = attempt
            continue
        parsed, errors = _parse_sld_response(scene, response, target_ids, word_limit)
        record["controller"]["attempts"].append(
            {"attempt": attempt, "ok": not errors, "errors": errors,
             "llm": _llm_provenance(provenance), "response": response})
        record["budget"]["llm_calls"] = attempt
        if not errors:
            chosen = parsed
            break
    record["controller"]["selected"] = chosen
    if chosen is None:
        record["failures"].append(
            {"code": "planning_failed", "stage": "sld_controller",
             "detail": "no valid single-object action within %d attempts"
                       % _MAX_LLM_ATTEMPTS})
        return finalize("single_generation_controller_failed")
    entity_id = chosen["entity_id"]
    target_group = next(group["id"] for group in scene["groups"]
                        if entity_id in group["members"])
    from .segmentation import segment_draft
    masks = None
    try:
        masks, segmentation = segment_draft(scene, artifact0, segmenter, out / "sam")
        record["localization"] = {
            "entity_id": entity_id, "target_group": target_group,
            "mask_entity_ids": sorted(masks),
            "overlap_before_arbitration": segmentation.get("overlap_before_arbitration"),
            "segmentation_provenance": segmentation.get("provenance")}
        _persist(out, "localization.json", record["localization"])
        if entity_id not in masks:
            record["failures"].append(
                {"code": "sam_no_candidate", "stage": "sam_segmentation",
                 "detail": "SAM produced no exclusive mask for %r" % (entity_id,)})
    except Exception as exc:
        record["failures"].append(
            {"code": "localization_failed", "stage": "sam_segmentation",
             "detail": "%s: %s" % (type(exc).__name__, exc)})
        masks = None
    if masks is None:
        return finalize("single_generation_localization_failed")
    repair_state = initial_state(scene)
    for group_id in repair_state["groups"]:
        repair_state["groups"][group_id] = ("active" if group_id == target_group
                                            else "cached")
    if chosen["operation"] == "attribute_modify":
        repair_state["values"][chosen["segment_id"]] = chosen["new_text"]
    else:
        repair_state["active"] = [sid for sid in repair_state["active"]
                                  if sid != chosen["segment_id"]]
    repair_prompt = _normalize_prompt(compose(scene, repair_state)[0])
    reviewed_scope = dict(reviewed0)
    reviewed_scope["entity_masks"] = masks
    try:
        scope, owners, decision = decide_execution_scope(
            scene, repair_state, reviewed_scope, backend,
            draft_image=artifact0["image_path"])
        scope_decision = decision
    except RuntimeError as exc:
        scope, owners = "no_repair", None
        decision = dict(getattr(exc, "scope_decision", {}) or {})
        scope_decision = decision
        record["failures"].append(
            {"code": getattr(exc, "error_code", "localization_failed"),
             "stage": "regional_scope", "detail": str(exc)})
    _persist(out, "decision.json", {
        "version": "lsda-gca-sld-decision-v1", "scene_id": scene["id"],
        "controller": chosen, "scope_decision": scope_decision,
        "executed_mode": scope, "fallback": bool(record["failures"])})
    if scope != "regional_reuse" or owners is None:
        return finalize("single_generation_scope_blocked")
    active_groups = list(decision.get("active_groups") or [])
    group_prompts = {group_id: compose(scene, repair_state, group_id)[0]
                     for group_id in active_groups}
    artifact1 = backend.repair_with_trajectory(
        scene, repair_state, artifact0["trajectory"], owners, bs,
        str(out / "repair"), active_groups, group_prompts)
    audit = artifact1.get("audit") or []
    bad = [row for row in audit if row.get("cached_max_error") != 0.0]
    if not artifact1.get("ok"):
        record["failures"].append(
            {"code": "generation_failed", "stage": "repair_generation",
             "detail": "regional repair returned status %r" % (artifact1.get("status"),)})
        return finalize("single_generation_repair_failed")
    if not audit or bad:
        record["failures"].append(
            {"code": "trajectory_invariant_failed", "stage": "repair_generation",
             "detail": "cached latent cells changed: %r" % (bad[:2],)})
        return finalize("single_generation_repair_failed")
    repair_stats = {"hits": 0, "misses": 0, "root": str(cache_root)}
    reviewed1 = _run_review(scene, artifact1, reviewer, cache_root,
                            prompt_hash=digest(repair_prompt), stats=repair_stats,
                            review_mode=review_mode)
    score1 = grade(scene, reviewed1["answers"])
    repair = _generation_record(artifact1, repair_prompt, variant="repair", seed=seed)
    repair.update({"score": _score_record(reviewed1, score1),
                   "review": _review_record(reviewed1),
                   "review_cache": repair_stats, "scope": scope_decision,
                   "audit": audit})
    _persist(out / "repair", "candidate.json", repair)
    _persist(out, "repair_review.json", {"review": reviewed1, "score": score1})
    record["repair"] = repair
    record["budget"]["generations"] = 2
    record["budget"]["reviews"] = 2
    keys = {"draft": draft["score"], "repair": repair["score"]}
    selected = _pick_by_key(keys, ["draft", "repair"])
    final_prompt = repair_prompt if selected == "repair" else draft_prompt
    record["selection"] = {
        "selected": selected, "key_draft": selection_key(keys["draft"]),
        "key_repair": selection_key(keys["repair"]),
        "rule": "lexicographic (c,S); strict improvement only; tie -> draft"}
    return finalize("two_generations", selected=selected,
                    variants={"draft": draft, "repair": repair},
                    final_prompt=final_prompt)


# ---------------------------------------------------------------------------
# Entity knowledge base compiler (compact KB shipped with the remote bundle)
# ---------------------------------------------------------------------------
def _default_scene_dirs(workspace):
    root = Path(workspace)
    return [root / "Data/pilot_scale/scenes_km240", root / "Data/lsda400/scenes"]


def build_entity_kb(scene_dirs, out_path):
    """Collect only the knowledge fields the culture_trip arm consumes."""
    entries, entity_index = {}, {}
    root = _local_repo_root()
    for scene_dir in scene_dirs:
        for path in sorted(Path(scene_dir).glob("*.json")):
            try:
                scene = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if not isinstance(scene, dict) or scene.get("id") is None \
                    or "entities" not in scene:
                continue
            index = {}
            for eid, relative in ((scene.get("provenance") or {})
                                  .get("entity_files") or {}).items():
                source = Path(relative)
                slug = source.parent.name
                index[eid] = slug
                if slug in entries:
                    continue
                candidates = ([source] if source.is_absolute()
                              else [root / source, Path.cwd() / source])
                for candidate in candidates:
                    if candidate.is_file():
                        entries[slug] = _knowledge_from_file(candidate)
                        break
            if index:
                entity_index[scene["id"]] = index
    payload = {"version": _ENTITY_KB_VERSION,
               "scope": "entities referenced by the 541 main-experiment prompts",
               "entities": entries, "entity_index": entity_index}
    out = Path(out_path)
    write_json(out, payload)
    print(json.dumps({"out": str(out.resolve()), "entities": len(entries),
                      "scenes": len(entity_index),
                      "bytes": out.stat().st_size}, ensure_ascii=False), flush=True)
    return payload


# ---------------------------------------------------------------------------
# Stub backend/reviewer/segmenter/LLM for the local dry-run (no GPU, no network)
# ---------------------------------------------------------------------------
class _StubTrajectory:
    def validate(self):
        return self


class _StubBackend:
    """Freezes a deterministic 64x64 PNG per call; enough for artifact checks."""

    def __init__(self):
        self.config = {"steps": 28, "resolution": 1024, "max_sequence_length": 512,
                       "guidance": 4.5, "capture_steps": [7, 14, 21, 28],
                       "model_type": "sd3", "seeds": [201],
                       "gca": {"budget": 4, "use_attention": True, "embedding": {}},
                       "segmentation": {}}
        self.device = "cpu"
        self.latent_grid_hw = (32, 32)
        self.calls = 0

    def _write(self, out_dir, prompt, seed):
        from PIL import Image
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.calls += 1
        color = ((int(seed) * 37 + len(prompt) + self.calls * 53) % 256,
                 (self.calls * 29) % 256, 128)
        path = out / "image.png"
        Image.new("RGB", (64, 64), color).save(path)
        return {"ok": True, "image_path": str(path),
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "seed": int(seed), "attention_path": None}

    def generate_fast(self, prompt, spans, seed, out_dir, *, capture=False):
        return self._write(out_dir, prompt, seed)

    def generate_with_trajectory(self, prompt, spans, seed, out_dir):
        record = self._write(out_dir, prompt, seed)
        record.update({"trajectory": _StubTrajectory(),
                       "timesteps": [1.0] * int(self.config["steps"]),
                       "mu": None, "condition_hash": digest({"prompt": prompt})})
        return record

    def repair_with_trajectory(self, scene, state, parent, owners, branch_step,
                               out_dir, active_group_ids, group_prompts):
        record = self._write(out_dir, " ".join(group_prompts.values()), 0)
        n_steps = int(self.config["steps"])
        active = list(active_group_ids)
        record.update({
            "mode": "regional_reuse", "branch_step": int(branch_step),
            "n_steps": n_steps, "replayed_steps": n_steps - int(branch_step),
            "n_steps_skipped": int(branch_step) * len(active),
            "active_groups": active,
            "cached_groups": [g["id"] for g in scene["groups"] if g["id"] not in active],
            "mask_coverage": {g: 1.0 / max(1, len(active)) for g in active},
            "memory": [], "attention_available": False,
            "condition_hash": digest({"values": state["values"]}),
            "trajectory_id": "stub",
            "audit": [{"step": k, "active_groups": active,
                       "cached_max_error": 0.0, "frozen_delta_max": 0.0,
                       "active_latent_cells": 1}
                      for k in range(int(branch_step), n_steps)]})
        return record


class _StubReviewer:
    model = "stub-vlm"

    def __init__(self, fail=()):
        self.fail = set(fail)
        self.calls = 0

    def __call__(self, scene, artifact):
        self.calls += 1
        answers = {q["id"]: ("no" if q["id"] in self.fail else "yes")
                   for q in scene["questions"]}
        return {"answers": answers, "structure_ok": True,
                "evidence": {q["id"]: "stub visible evidence" for q in scene["questions"]},
                "provenance": {"model": self.model, "cache": {"hit": False}}}


class _StubSegmenter:
    """Deterministic disjoint column masks; one SAM record per scene entity."""

    def segment(self, image, entities):
        import numpy as np
        from PIL import Image
        with Image.open(image) as handle:
            rgb = handle.convert("RGB")
        width, height = rgb.size
        masks, details = {}, {}
        count = max(1, len(entities))
        for index, entity in enumerate(entities):
            mask = np.zeros((height, width), dtype=bool)
            start = (width * index) // count
            end = (width * (index + 1)) // count
            mask[:, start:max(end, start + 1)] = True
            masks[entity["id"]] = mask
            details[entity["id"]] = {"query": entity["name"], "status": "segmented"}
        return masks, {"models": {"stub": True}, "entities": details}


def _stub_payload(prompt):
    marker = "INPUT_JSON"
    index = prompt.rfind(marker)
    if index < 0:
        raise ValueError("stub LLM input lacks INPUT_JSON")
    raw = prompt[index + len(marker):].strip()
    if "\n" in raw:
        raw = raw.split("\n", 1)[1]
    return json.loads(raw)


class _StubLLM:
    """Deterministic JSON answers for the four LLM-facing dry-run paths."""

    def __init__(self):
        self.calls = 0

    def request(self, text, images=()):
        self.calls += 1
        lowered = text.lower()
        payload = _stub_payload(text)
        if "generic prompt rewriter" in lowered:
            prompt = payload["current_prompt"]
            return ({"rewritten_prompt": prompt + " The arrangement honors the local "
                                                 "craft tradition.",
                     "changes": [{"entity_id": "stub", "change": "stub"}]},
                    {"model": "stub-llm", "endpoint": "stub"})
        if "culture-trip prompt refinement (step 1" in lowered:
            return ({"prompt": payload["current_prompt"] + " The object was made for "
                                                           "everyday use.",
                     "changes": [], "knowledge_used": []},
                    {"model": "stub-llm", "endpoint": "stub"})
        if "culture-trip prompt self-evaluation" in lowered:
            return ({"cultural_relevance": 8, "plausibility": 8, "groundedness": 8,
                     "issues": [], "suggestions": ["Mention the material."],
                     "summary": "stub"}, {"model": "stub-llm", "endpoint": "stub"})
        if "culture-trip prompt refinement (step 3" in lowered:
            return ({"prompt": payload["prompt"] + " Its surface shows the maker's hand.",
                     "changes": [], "addressed": []},
                    {"model": "stub-llm", "endpoint": "stub"})
        if "sld-style single-object controller" in lowered:
            questions = payload.get("failed_questions") or []
            entities = payload.get("entities") or []
            if questions and entities:
                entity = entities[0]
                segments = entity.get("segments") or []
                if segments:
                    return ({"entity_id": entity["id"],
                             "operation": "attribute_modify",
                             "segment_id": segments[0]["segment_id"],
                             "new_text": "The object shows a corrected stub detail.",
                             "reason": "stub controller"},
                            {"model": "stub-llm", "endpoint": "stub"})
            return ({"entity_id": None, "operation": None, "segment_id": None,
                     "new_text": "", "reason": "no localized target"},
                    {"model": "stub-llm", "endpoint": "stub"})
        raise ValueError("stub LLM does not recognise skill input")


def _stub_fail_question(scene):
    for question in scene["questions"]:
        if (question.get("required") and question.get("expected") == "yes"
                and question.get("dimension") != "presence"):
            return question["id"]
    for question in scene["questions"]:
        if question.get("required") and question.get("expected") == "yes":
            return question["id"]
    return None


def _arm_artifact_check(arm_dir, arm):
    arm_dir = Path(arm_dir)
    problems = []
    meta_path = arm_dir / "meta.json"
    prompt_path = arm_dir / "prompt.txt"
    result_path = arm_dir / _ARM_RESULT_FILES[arm]
    for path in (meta_path, prompt_path, result_path):
        if not path.is_file():
            problems.append("missing " + path.name)
    images = []
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for variant, record in (meta.get("variants") or {}).items():
            image = Path(str(record.get("image") or ""))
            if not image.is_file():
                problems.append("missing image for variant " + variant)
            images.append({"variant": variant, "image": str(image),
                           "sha256": record.get("image_sha256")})
        if prompt_path.is_file() and digest(
                prompt_path.read_text(encoding="utf-8")) != (meta.get("prompt") or {}).get(
                    "sha256"):
            problems.append("prompt.txt sha256 does not match meta.json")
        selected = Path(str(meta.get("selected_image") or ""))
        if not selected.is_file():
            problems.append("missing selected image")
    return {"problems": problems, "images": images,
            "meta": str(meta_path.resolve())}


def _load_scene_for_dryrun(workspace, scene_id):
    root = Path(workspace)
    for candidate in (root / "Data/pilot_scale/scenes_km240" / (scene_id + ".json"),
                      root / "Data/lsda400/scenes" / (scene_id + ".json")):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8-sig"))
    raise FileNotFoundError("scene not found for dry-run: " + scene_id)


def dryrun(workspace, scene_id, out_dir=None):
    """Stub end-to-end run of the four new arms on one scene (no GPU/network)."""
    scene = _load_scene_for_dryrun(workspace, scene_id)
    validate(scene)
    out = Path(out_dir) if out_dir else (Path(workspace) / "runs" / "_dryrun_arms")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'dry-run output directory must be empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    scene_dir = _fresh(out / scene["id"])
    _persist(scene_dir, "scene.json", scene)
    backend = _StubBackend()
    segmenter = _StubSegmenter()
    llm = _StubLLM()
    fail_qid = _stub_fail_question(scene)
    results = {}

    def run_arm(name, runner, **kwargs):
        reviewer = _StubReviewer(
            fail=[fail_qid] if name in ("generic_rewrite", "sld_adapter") else [])
        arm_dir = scene_dir / name
        try:
            runner(scene, backend, reviewer, arm_dir, **kwargs)
            check = _arm_artifact_check(arm_dir, name)
            results[name] = {"status": "ok" if not check["problems"] else "failed",
                             **check}
        except Exception as exc:
            import traceback
            traceback.print_exc()
            results[name] = {"status": "failed",
                             "error": "%s: %s" % (type(exc).__name__, exc)}

    run_arm("full_select", run_full_select, review_mode="single")
    run_arm("generic_rewrite", run_generic_rewrite, review_mode="single",
            llm_client=llm)
    run_arm("culture_trip", run_culture_trip, llm_client=llm)
    run_arm("sld_adapter", run_sld_adapter, review_mode="single",
            segmenter=segmenter, llm_client=llm)
    ok = all(result["status"] == "ok" for result in results.values())
    report = {"version": "lsda-gca-arm-dryrun-v1", "scene_id": scene["id"],
              "ok": ok, "out": str(out.resolve()), "stub_fail_question": fail_qid,
              "arms": results, "ts": time.strftime("%m-%d %H:%M:%S")}
    _persist(out, "dryrun_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    return 0 if ok else 1


def _fallback_plan_rows(scene, state, evaluation):
    """Stub planner input: one valid compress action per active repair group."""
    failed = set(evaluation["failed_ids"])
    rows = []
    for group in scene["groups"]:
        if state["groups"].get(group["id"]) != "active":
            continue
        members = set(group["members"])
        question = next((q for q in scene["questions"]
                         if q["id"] in failed and q.get("required")
                         and set(q.get("entity_ids") or []) & members), None)
        if question is None:
            continue
        chosen = None
        for segment in scene["segments"]:
            if segment["id"] in state["active"] and segment["entity_id"] in members:
                before = state["values"].get(segment["id"], segment["text"])
                if len(before.split()) >= 3:
                    chosen = segment
                    break
        if chosen is None:
            continue
        before = state["values"].get(chosen["id"], chosen["text"])
        value = " ".join(before.split()[:-1])
        rows.append((group, question, chosen, before, value))
    return rows


def dryrun_gca_fallback(workspace, scene_id, out_dir=None):
    """Stub check of the pre-registered 4.11 GCAG execution-failure fallback.

    Fails every required question (all groups become repair groups), executes a
    valid stub edit batch, then runs _run_repair with decide_execution_scope
    patched to raise a RuntimeError carrying error_code='mask_empty_group'. The
    fallback must keep the draft, record execution_blocked, emit the image and
    summary, and never raise into the campaign.
    """
    from .llm_policy import LLMCompressionPolicy
    from .semantic import SemanticEditor

    global decide_execution_scope
    original_scope = decide_execution_scope
    scene = _load_scene_for_dryrun(workspace, scene_id)
    validate(scene)
    out = Path(out_dir) if out_dir else (Path(workspace) / "runs" / "_dryrun_gca_fallback")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'dry-run output directory must be empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    scene_dir = _fresh(out / scene["id"])
    _persist(scene_dir, "scene.json", scene)
    required = [q["id"] for q in scene["questions"] if q.get("required")]
    backend = _StubBackend()
    reviewer = _StubReviewer(fail=required)
    segmenter = _StubSegmenter()

    class _FallbackPolicy(LLMCompressionPolicy):
        def __init__(self):
            self.kind = "llm_semantic"
            self.budget = 4
            self.use_attention = True
            self.skill = ""
            self.last_plan = None
            self.last_constraints = []

        def __call__(self, scene, state, evaluation, artifact):
            actions = []
            for group, question, segment, before, value in _fallback_plan_rows(
                    scene, state, evaluation):
                keep = max(0.1, min(0.9, multiset_retained(before, value)))
                actions.append({
                    "kind": "compress",
                    "question_id": question["id"],
                    "question": question["question"],
                    "segment_id": segment["id"],
                    "entity_id": segment["entity_id"],
                    "group_id": group["id"],
                    "source_group_id": group["id"],
                    "question_entity_ids": list(question.get("entity_ids") or []),
                    "target_entity_ids": [segment["entity_id"]],
                    "min_keep": keep,
                    "reason": "stub fallback action",
                    "attention_score": None,
                    "attention_share": None,
                    "attention_rank": None,
                    "ranking_source": "stub"})
            self.last_plan = {"kind": self.kind, "model_called": True,
                              "status": "accepted", "actions": actions}
            return actions

    class _FallbackEditor(SemanticEditor):
        def __init__(self):
            self.model = "stub"
            self.revision = None
            self.local_files_only = True
            self.max_length = 256
            self.compressor = None

        def __call__(self, scene, state, action):
            segment = {s["id"]: s for s in scene["segments"]}[action["segment_id"]]
            before = state["values"].get(segment["id"], segment["text"])
            value = " ".join(before.split()[:-1])
            return {**action, "text": value,
                    "provenance": {"engine": "embedding-extractive-unprotected-v1",
                                   "name": "stub-editor"}}

    def blocked_scope(scene, state, reviewed, backend, *, draft_image=None):
        active = [gid for gid, kind in state["groups"].items() if kind == "active"]
        exc = RuntimeError("SAM ownership cannot execute regional repair: "
                           "mask_empty_group: stub")
        exc.error_code = "mask_empty_group"
        exc.scope_decision = {
            "scope": "execution_blocked",
            "ownership": {"valid": False, "error": "stub",
                          "error_code": "mask_empty_group"},
            "active_groups": active,
            "reasons": ["stub"]}
        raise exc

    arm_dir = scene_dir / "lsda_gca"
    decide_execution_scope = blocked_scope
    try:
        summary = _run_repair(scene, backend, reviewer, _FallbackPolicy(),
                              _FallbackEditor(), arm_dir, seed=201,
                              review_mode="single", segmenter=segmenter)
    finally:
        decide_execution_scope = original_scope

    execution = summary.get("execution") or {}
    fallback = execution.get("fallback") or {}
    selected = Path(str(summary.get("selected_image") or ""))
    decision_path = arm_dir / "decision.json"
    decision = (json.loads(decision_path.read_text(encoding="utf-8"))
                if decision_path.is_file() else {})
    checks = {
        "status_no_repair": summary.get("status") == "no_repair",
        "reason_execution_blocked":
            summary.get("no_repair_reason") == "execution_blocked",
        "error_code_recorded": fallback.get("error_code") == "mask_empty_group",
        "draft_kept": summary.get("selected_round") == 0,
        "repair_not_generated": not execution.get("repair_generated"),
        "image_emitted": bool(str(selected) and selected.is_file()),
        "decision_fallback_records_error":
            (decision.get("fallback") or {}).get("error_code") == "mask_empty_group",
        "summary_written": (arm_dir / "summary.json").is_file(),
    }
    report = {"version": "lsda-gca-fallback-dryrun-v1", "scene_id": scene["id"],
              "ok": all(checks.values()), "checks": checks,
              "status": summary.get("status"),
              "no_repair_reason": summary.get("no_repair_reason"),
              "execution_fallback": fallback,
              "selected_image": str(selected),
              "out": str(out.resolve()), "arm_dir": str(arm_dir.resolve()),
              "ts": time.strftime("%m-%d %H:%M:%S")}
    _persist(out, "fallback_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)
    return 0 if report["ok"] else 1


def _main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        description="LSDA-GCA extended arms: stub dry-run and compact entity KB build.")
    sub = parser.add_subparsers(dest="command", required=True)
    default_workspace = str(Path(__file__).resolve().parents[2])
    dry = sub.add_parser("dryrun", help="stub dry-run of the four new arms")
    dry.add_argument("--workspace", default=default_workspace)
    dry.add_argument("--scene", default="scene_s0026")
    dry.add_argument("--out", default=None)
    fb = sub.add_parser("dryrun-fallback",
                        help="stub check of the pre-registered 4.11 GCAG fallback")
    fb.add_argument("--workspace", default=default_workspace)
    fb.add_argument("--scene", default="scene_s0026")
    fb.add_argument("--out", default=None)
    kb = sub.add_parser("build-kb", help="compile the compact entity_kb_541.json")
    kb.add_argument("--workspace", default=default_workspace)
    kb.add_argument("--out", default=str(_PROMPTS_DIR / "entity_kb_541.json"))
    kb.add_argument("--scenes", nargs="*", default=None)
    args = parser.parse_args(argv)
    if args.command == "dryrun":
        return dryrun(args.workspace, args.scene, args.out)
    if args.command == "dryrun-fallback":
        return dryrun_gca_fallback(args.workspace, args.scene, args.out)
    build_entity_kb(args.scenes or _default_scene_dirs(args.workspace), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
