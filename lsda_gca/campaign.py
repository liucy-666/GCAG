"""Single wiring entry point for the LSDA-GCA campaign (SPEC §2/§10).

One place that assembles the three arms; CLI wrappers share this implementation.

    arm 'baseline' : entity names only, one whole-image generation
    arm 'full'     : complete scene knowledge, one whole-image generation
    arm 'lsda_gca' : draft generation with recorded trajectory + attention,
                     LLM decision -> pretrained semantic compression -> regional repair

Every failure is written as ``error.json`` with a code from ``ERROR_CODES``;
Planner validation retries are recorded in planner.json; failures never silently
degrade to another policy or model.
"""
import json
import hashlib
import os
import time
from pathlib import Path

from .batch_runner import (run_baseline, run_full, _run_repair, PIPELINE_REVISION,
                           run_full_select, run_generic_rewrite, run_culture_trip,
                           run_sld_adapter, _LLM_ARMS)
from .schema import validate
from .io_utils import write_json

ERROR_CODES = (
    'sam_no_candidate',
    'mask_empty_group',
    'mask_partition_violation',
    'ownership_overlap',
    'generation_failed',
    'localization_failed',
    'planning_failed',
    'embedding_failed',
    'review_failed',
    'initialization_failed',
    'trajectory_invariant_failed',
)
ARMS = ('baseline', 'full', 'lsda_gca',
        'full_select', 'generic_rewrite', 'culture_trip', 'sld_adapter')
RESULT_FILES = {'baseline': 'baseline.json', 'full': 'full.json',
                'lsda_gca': 'summary.json', 'full_select': 'full_select.json',
                'generic_rewrite': 'generic_rewrite.json',
                'culture_trip': 'culture_trip.json',
                'sld_adapter': 'sld_adapter.json'}


def parse_arms(value):
    arms = tuple(arm.strip() for arm in value.split(',') if arm.strip())
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(ARMS):
        raise ValueError('Choose unique arm IDs from: ' + ', '.join(ARMS))
    return arms


def configured_seed(config, override=None):
    if override is not None:
        return override
    seeds = config.get('seeds', [201])
    if not isinstance(seeds, list) or len(seeds) != 1 or type(seeds[0]) is not int:
        raise ValueError('Specify one integer in config.seeds per invocation')
    return seeds[0]


def _gca_settings(config):
    cfg = config.get('gca', {})
    retired = sorted(set(cfg) & {'decision_mode', 'min_keep', 'max_keep'})
    if retired:
        raise ValueError('removed gca configuration fields: ' + ', '.join(retired))
    from .protection import normalize_protection
    cfg = dict(cfg)
    cfg['protection'] = normalize_protection(cfg.get('protection'))
    return cfg


def _build_pipeline(config, client=None):
    """The single LLM + pretrained semantic compression assembly."""
    cfg = _gca_settings(config)
    from .clients import ConfiguredPlannerClient
    from .llm_policy import LLMCompressionPolicy
    from .semantic import SemanticEditor
    emb = cfg.get('embedding', {})
    policy = LLMCompressionPolicy(ConfiguredPlannerClient(config, client), budget=cfg.get('budget', 4),
                                  use_attention=cfg.get('use_attention', True),
                                  protection=cfg.get('protection'))
    editor = SemanticEditor(model=emb.get('model', 'sentence-transformers/all-MiniLM-L6-v2'),
                            revision=emb.get('revision'),
                            local_files_only=emb.get('local_files_only', True),
                            max_length=emb.get('max_length', 256))
    return policy, editor


def _error(out_dir: Path, code: str, detail: str, stage=None):
    assert code in ERROR_CODES, code
    write_json(out_dir / 'error.json', {'code': code, 'detail': detail, 'stage': stage})


def _run_identity(scene, config, seed, branch_step, review_mode):
    """Bind a run to its source, scene, supplied configuration and inference controls."""
    root = Path(__file__).parent
    paths = sorted(p for p in root.rglob('*') if p.is_file()
                   and 'tests' not in p.relative_to(root).parts
                   and (p.suffix == '.py' or p.parent.name == 'prompts' and p.suffix == '.md'))
    files = [(p.relative_to(root).as_posix(), p) for p in paths]
    # Extended-arm skills and data (lsda-max/prompts) are part of the run identity.
    extra_root = root.parent / 'prompts'
    if extra_root.is_dir():
        for p in sorted(extra_root.rglob('*')):
            if p.is_file() and p.suffix in ('.md', '.json'):
                files.append(('prompts/' + p.relative_to(extra_root).as_posix(), p))
    source = hashlib.sha256()
    for name, p in files:
        source.update(name.encode())
        source.update(p.read_bytes())
    env_names = {'GENLSDA_VLM_URL', 'GENLSDA_VLM_MODEL', 'GENLSDA_PLANNER_URL',
                 'GENLSDA_PLANNER_MODEL', 'GENLSDA_TE_CPU', 'GENLSDA_ATTN_SLICE',
                 'GENLSDA_THINKING', 'GENLSDA_REASONING_EFFORT', 'GENLSDA_REVIEW_TIMEOUT_S',
                 'GENLSDA_REVIEW_STRUCTURE_TIMEOUT_S', 'GENLSDA_ENTITY_KB'}
    for key in ('url_env', 'model_env'):
        value = ((config or {}).get('evaluator') or {}).get(key)
        if value:
            env_names.add(value)
    # Hash values only; credentials are never included in metadata or output.
    payload = {'scene': scene, 'config': config, 'seed': seed,
               'branch_step': branch_step, 'review_mode': review_mode or 'single',
               'environment': {k: os.environ.get(k) for k in sorted(env_names)},
               'code_sha256': source.hexdigest(), 'pipeline_revision': PIPELINE_REVISION}
    value = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return {'sha256': value, 'code_sha256': source.hexdigest(), 'pipeline_revision': PIPELINE_REVISION}


def _run_arm(scene, arm, out_dir, *, backend, reviewer, policy, editor, seed=201,
            branch_step=None, segmenter=None, review_mode=None, llm_client=None):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'output directory must be fresh: {out_dir}')
    if arm == 'baseline':
        run_baseline(scene, backend, reviewer, out_dir, seed=seed,
                     review_mode=review_mode)
    elif arm == 'full':
        run_full(scene, backend, reviewer, out_dir, seed=seed,
                 review_mode=review_mode)
    elif arm == 'lsda_gca':
        _run_repair(scene, backend, reviewer, policy, editor, out_dir, seed=seed,
                     branch_step=branch_step,
                     segmenter=segmenter, review_mode=review_mode)
    elif arm == 'full_select':
        run_full_select(scene, backend, reviewer, out_dir, seed=seed,
                        review_mode=review_mode)
    elif arm == 'generic_rewrite':
        run_generic_rewrite(scene, backend, reviewer, out_dir, seed=seed,
                            review_mode=review_mode, llm_client=llm_client)
    elif arm == 'culture_trip':
        run_culture_trip(scene, backend, reviewer, out_dir, seed=seed,
                         review_mode=review_mode, llm_client=llm_client)
    elif arm == 'sld_adapter':
        run_sld_adapter(scene, backend, reviewer, out_dir, seed=seed,
                        review_mode=review_mode, segmenter=segmenter,
                        llm_client=llm_client, branch_step=branch_step)
    else:
        raise ValueError(f'unknown arm {arm}')
    return 'done'


def run_campaign(scene_ids, out_root, *, arms=ARMS, backend_factory, reviewer,
                 seed=201, branch_step=None, limit=None, resume=True,
                 segmenter=None, review_mode=None,
                 config=None, planner_client=None, llm_client=None,
                 sld_subset=None, policy=None, editor=None):
    """Run ``arms`` for every scene id; return per-(scene, arm) status rows.

    ``sld_subset`` restricts the SLD adapter to the pre-registered subset (the
    120 lowest scene ids); other arms still run on every scene.  Skipped rows
    are recorded with status ``skipped_subset``, never silently omitted.
    """
    out_root = Path(out_root)
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(ARMS):
        raise ValueError('Explicit unique supported arms required')
    if type(seed) is not int or limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('Integer seed and positive limit required')
    expected_kind = 'llm_semantic'
    _gca_settings(config or {})
    allowed_sld = set(sld_subset) if sld_subset is not None else None
    rows = []
    ids = list(scene_ids)[:limit] if limit else list(scene_ids)
    for sid in ids:
        scene_dir = out_root / sid
        scene_path = scene_dir / 'scene.json'
        if scene_path.exists():
            scene = json.loads(scene_path.read_text(encoding='utf-8'))
        else:
            raise FileNotFoundError(f'missing scene.json for {sid}: {scene_path}')
        validate(scene)
        identity = _run_identity(scene, config, seed, branch_step, review_mode)
        for arm in arms:
            if arm == 'sld_adapter' and allowed_sld is not None and sid not in allowed_sld:
                rows.append({'scene_id': sid, 'arm': arm, 'status': 'skipped_subset'})
                continue
            arm_dir = scene_dir / arm
            result_path = arm_dir / RESULT_FILES[arm]
            if resume and result_path.exists():
                if arm == 'lsda_gca':
                    old = json.loads(result_path.read_text(encoding='utf-8'))
                    old_kind = (old.get('planner') or {}).get('kind', 'unknown')
                    if old_kind != expected_kind or old.get('pipeline_revision') != PIPELINE_REVISION:
                        raise ValueError('Existing summary uses %s, requested %s; use a fresh output directory'
                                         % (old_kind + '/' + str(old.get('pipeline_revision', 'unknown')),
                                            expected_kind + '/' + PIPELINE_REVISION))
                identity_path = arm_dir / 'run_identity.json'
                previous = json.loads(identity_path.read_text(encoding='utf-8')) if identity_path.exists() else {}
                if previous != identity:
                    raise ValueError('Run inputs/code/config changed; use a fresh output directory')
                rows.append({'scene_id': sid, 'arm': arm, 'status': 'skipped'})
                continue
            if arm_dir.exists() and any(arm_dir.iterdir()):
                raise FileExistsError('Non-empty output; use a fresh output directory: ' + str(arm_dir))
            write_json(scene_dir / (arm + '.request.json'), identity)
            t0 = time.time()
            stage = 'initialization'
            try:
                backend = backend_factory(scene, arm, arm_dir)
                run_config = config if config is not None else backend.config
                if arm in ('lsda_gca', 'sld_adapter') and segmenter is None:
                    from .segmentation import SamSegmenter
                    segmenter = SamSegmenter(**run_config.get('segmentation', {}))
                if arm == 'lsda_gca' and policy is None:
                    policy, editor = _build_pipeline(
                        run_config,
                        planner_client if planner_client is not None else getattr(reviewer, 'client', None))
                elif arm == 'lsda_gca' and editor is None:
                    raise ValueError('Stub policy and editor must be injected together')
                if arm in _LLM_ARMS and llm_client is None:
                    from .clients import ConfiguredPlannerClient
                    llm_client = ConfiguredPlannerClient(
                        run_config,
                        planner_client if planner_client is not None else getattr(reviewer, 'client', None))
                stage = 'execution'
                status = _run_arm(scene, arm, arm_dir, backend=backend,
                                 reviewer=reviewer, policy=policy, editor=editor,
                                 seed=seed, branch_step=branch_step,
                                 segmenter=segmenter, review_mode=review_mode,
                                 llm_client=llm_client)
                write_json(arm_dir / 'run_identity.json', identity)
            except Exception as exc:  # noqa: BLE001 - surfaced as error.json
                stage_file = arm_dir / 'stage.json'
                if stage_file.exists():
                    stage = json.loads(stage_file.read_text(encoding='utf-8')).get('stage', stage)
                default = {'initialization': 'initialization_failed', 'llm_planning': 'planning_failed',
                           'semantic_compression': 'embedding_failed', 'sam_segmentation': 'localization_failed',
                           'draft_review': 'review_failed', 'repair_review': 'review_failed'}.get(stage, 'generation_failed')
                code = getattr(exc, 'error_code', default)
                write_json(arm_dir / 'run_identity.json', identity)
                if hasattr(exc, 'review'):
                    write_json(arm_dir / 'review_error.json', exc.review)
                _error(arm_dir, code, f'{type(exc).__name__}: {exc}'[:400], stage)
                status = 'error'
            rows.append({'scene_id': sid, 'arm': arm, 'status': status,
                         'seconds': round(time.time() - t0, 1)})
    receipt = {
        'version': 'lsda-gca-campaign-v1',
        'scenes': ids,
        'arms': list(arms),
        'sld_subset': sorted(allowed_sld) if allowed_sld is not None else None,
        'rows': rows, 'scope': 'this invocation', 'pid': os.getpid(),
    }
    write_json(out_root / ('campaign_summary.%d.json' % os.getpid()), receipt)
    write_json(out_root / 'campaign_summary.json', receipt)
    return rows
