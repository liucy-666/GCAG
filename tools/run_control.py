#!/usr/bin/env python
"""Stage scene directories and run a BASE / FULL / LSDA-GCA control batch.

Stages scene.json files into an output root, verifies that the campaign's
composed FULL/BASE prompts match a supplied JSONL, then runs the requested arms
through ``lsda_gca.campaign.run_campaign`` on one GPU.

Examples
--------
Prepare only (no model load, no API):
  python tools/run_control.py --config lsda_gca/config.example.json --out runs/prepare \
      --scene-dir examples/scenes --prepare-only --skip-verify

Run one shard of 3 on GPU1:
  python tools/run_control.py --config config_sd3.local.json --out runs/control \
      --scene-dir SCENE_DIR --prompts PROMPTS_JSONL \
      --gpu 1 --shard 1 --shards 3
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lsda_gca.core import compose, initial_state                       # noqa: E402
from lsda_gca.batch_runner import _names_only_state, PIPELINE_REVISION  # noqa: E402
from lsda_gca.campaign import RESULT_FILES, configured_seed, parse_arms
from lsda_gca.io_utils import read_json, write_json
from lsda_gca.schema import validate                                   # noqa: E402


def make_client(config, root):
    """Build the in-loop VLM client exactly like the repository providers do."""
    from lsda_gca.clients import configured_client
    return configured_client(config, backoff_path=Path(root) / 'api-backoff.json')


def load_scenes(scene_dirs):
    scenes = {}
    for root in scene_dirs:
        for path in sorted(Path(root).glob('*.json')):
            scene = read_json(path)
            sid = scene.get('id')
            if not sid:
                raise SystemExit('scene without id: %s' % path)
            if sid in scenes:
                raise SystemExit('duplicate scene id %s (%s)' % (sid, path))
            validate(scene)
            scenes[sid] = (path, scene)
    if not scenes:
        raise SystemExit('no scenes found in %s' % list(scene_dirs))
    return scenes


def verify_prompts(scenes, prompts_jsonl):
    expected = {}
    for line in Path(prompts_jsonl).read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            expected[row['sid']] = row
    report = {'source': str(prompts_jsonl), 'checked': 0,
              'full_mismatch': [], 'base_mismatch': [],
              'missing_scene': sorted(set(expected) - set(scenes)),
              'missing_expected': sorted(set(scenes) - set(expected))}
    for sid, (_path, scene) in scenes.items():
        row = expected.get(sid)
        if row is None:
            continue
        full, _ = compose(scene, initial_state(scene))
        base, _ = compose(scene, _names_only_state(scene))
        report['checked'] += 1
        if full != row['full_prompt']:
            report['full_mismatch'].append(sid)
        if base != row['base_prompt']:
            report['base_mismatch'].append(sid)
    report['ok'] = (not report['full_mismatch'] and not report['base_mismatch']
                    and not report['missing_scene']
                    and report['checked'] == len(scenes))
    return report


def stage_scenes(scenes, out_root):
    staged = 0
    for sid, (_path, scene) in scenes.items():
        target = Path(out_root) / sid / 'scene.json'
        if target.exists() and read_json(target) == scene:
            continue
        if target.exists() and any((target.parent / arm).exists() for arm in RESULT_FILES):
            raise SystemExit('Scene input changed beside existing runs; use a fresh output root: %s' % target)
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, scene)
        staged += 1
    return staged


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--scene-dir', action='append', required=True)
    parser.add_argument('--prompts', type=Path,
                        help='FULL/BASE reference JSONL with sid, full_prompt and base_prompt')
    parser.add_argument('--arms', default='baseline,full,lsda_gca')
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--seed', type=int, help='override the single seed in the config')
    parser.add_argument('--branch-step', type=int, default=None)
    parser.add_argument('--review-mode', choices=['single', 'parallel'], default='single')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--sids', default=None, help='comma separated scene ids')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--skip-verify', action='store_true')
    parser.add_argument('--retry-errors', action='store_true',
                        help='archive failed arm dirs before retrying; preserve all failure records')
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error('require shards >= 1 and 0 <= shard < shards')

    config_path = Path(args.config).resolve()
    config = read_json(config_path)
    try:
        arms = parse_arms(args.arms)
        seed = configured_seed(config, args.seed)
    except ValueError as error:
        parser.error(str(error))
    if not args.skip_verify:
        if args.prompts is None:
            # Older checkouts may still ship their frozen manifest.
            args.prompts = REPO / 'data/prompts_325/prompts_325.jsonl'
        if not args.prompts.is_file():
            parser.error('reference JSONL missing; supply --prompts or use --skip-verify for a new set')
    if args.gpu is not None:
        config['gpu'] = args.gpu
        # FluxTrajectoryBackend selects its device from config['device'] and
        # ignores config['gpu']; pin both so per-shard GPU placement works.
        config['device'] = 'cuda:%d' % args.gpu
    if not (args.prepare_only or args.verify_only or config.get('generation_enabled')):
        raise SystemExit('generation_enabled is false in %s' % config_path)

    scenes = load_scenes(args.scene_dir)
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    print(json.dumps({'scenes': len(scenes), 'arms': list(arms),
                      'config': str(config_path), 'out': str(out_root),
                      'gpu': config.get('gpu')}), flush=True)

    if not args.skip_verify:
        report = verify_prompts(scenes, args.prompts)
        write_json(out_root / 'verify_prompts.json', report)
        print(json.dumps({'verify': {'ok': report['ok'], 'checked': report['checked'],
                                     'full_mismatch': len(report['full_mismatch']),
                                     'base_mismatch': len(report['base_mismatch']),
                                     'missing_scene': len(report['missing_scene'])}}),
              flush=True)
        if not report['ok']:
            raise SystemExit('prompt verification failed; see %s' % (out_root / 'verify_prompts.json'))

    if args.verify_only:
        return 0
    staged = stage_scenes(scenes, out_root)
    print(json.dumps({'staged': staged}), flush=True)
    if args.prepare_only:
        return 0

    sids = sorted(scenes)
    if args.sids:
        wanted = [s.strip() for s in args.sids.split(',') if s.strip()]
        sids = [s for s in wanted if s in scenes]
        missing = [s for s in wanted if s not in scenes]
        if missing:
            raise SystemExit('unknown scene ids: %s' % missing[:5])
    if args.shards > 1:
        sids = sids[args.shard::args.shards]
    if args.limit:
        sids = sids[:args.limit]
    if not sids:
        raise SystemExit('no scenes selected for this shard')
    print(json.dumps({'selected': len(sids), 'first': sids[0], 'last': sids[-1],
                      'shard': args.shard, 'shards': args.shards}), flush=True)

    if args.retry_errors:
        import shutil
        cleaned = []
        for sid in sids:
            for arm in arms:
                arm_dir = out_root / sid / arm
                if ((arm_dir / 'error.json').exists()
                        and not (arm_dir / RESULT_FILES[arm]).exists()):
                    expected_root = out_root.resolve()
                    resolved_arm = arm_dir.resolve()
                    if expected_root not in resolved_arm.parents:
                        raise SystemExit('retry path escapes output root')
                    archive = out_root / '_failed' / sid / (arm + '.' + str(time.time_ns()))
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(resolved_arm), str(archive))
                    cleaned.append('%s/%s' % (sid, arm))
        print(json.dumps({'retry_errors_cleaned': cleaned}), flush=True)

    from lsda_gca.backend import make_backend
    from lsda_gca.campaign import run_campaign
    from lsda_gca.review import VLMReviewer
    from lsda_gca.review import ParallelReviewer

    client = make_client(config, out_root)
    if args.review_mode == 'parallel':
        reviewer = ParallelReviewer(lambda: make_client(config, out_root))
    else:
        reviewer = VLMReviewer(client)
    backend = make_backend(config, allow_generation=True)

    meta_path = out_root / ('run_meta.shard%d.json' % args.shard)
    meta = {'argv': sys.argv, 'config': str(config_path),
            'pipeline_revision': PIPELINE_REVISION, 'gpu': config.get('gpu'),
            'arms': list(arms), 'review_mode': args.review_mode,
            'seed': seed, 'branch_step': args.branch_step,
            'shard': args.shard, 'shards': args.shards,
            'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    write_json(meta_path, meta)

    started = time.time()
    rows = run_campaign(sids, out_root, arms=arms,
                        backend_factory=lambda scene, arm, arm_dir: backend,
                        reviewer=reviewer, seed=seed,
                        branch_step=args.branch_step,
                        review_mode=args.review_mode,
                        config=config, planner_client=client)
    counts = {}
    for row in rows:
        counts[row['status']] = counts.get(row['status'], 0) + 1
    meta['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    meta['seconds'] = round(time.time() - started, 1)
    meta['counts'] = counts
    write_json(meta_path, meta)
    print(json.dumps({'done': True, 'seconds': meta['seconds'], 'counts': counts}),
          flush=True)
    return 1 if counts.get('error') else 0


if __name__ == '__main__':
    sys.exit(main())
