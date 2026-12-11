"""CPU-only inspection commands plus the single generation entry point.

Every generation path goes through ``campaign.run_campaign``; ``validate``,
``compose`` and ``grade`` remain offline inspection helpers.
"""
import argparse
import json
from pathlib import Path

from .core import compose, grade, initial_state
from .schema import validate
from .io_utils import read_json, write_json


def _require(condition, message):
    if not condition:
        raise SystemExit(message)


def _run(scene, config_path, output, review_mode='single', arms=None):
    from .backend import make_backend
    from .campaign import ARMS, configured_seed, run_campaign
    from .review import VLMReviewer
    from . import clients

    config = read_json(config_path)
    seed = configured_seed(config)
    validate(scene)
    _require(config.get('generation_enabled'), 'Generation disabled in config')
    output = Path(output)
    _require(not (output.exists() and any(output.iterdir())),
             'Output must be empty')
    scene_dir = output / scene['id']
    scene_dir.mkdir(parents=True, exist_ok=True)
    write_json(scene_dir / 'scene.json', scene)
    client = clients.configured_client(config, backoff_path=output / 'api-backoff.json')
    if review_mode == 'parallel':
        from .review import ParallelReviewer
        reviewer = ParallelReviewer(
            lambda: clients.configured_client(config, backoff_path=output / 'api-backoff.json'))
    else:
        reviewer = VLMReviewer(client)
    backend = make_backend(config, allow_generation=True)
    return run_campaign([scene['id']], output, arms=arms or ARMS,
                        backend_factory=lambda sc, arm, d: backend,
                        reviewer=reviewer, review_mode=review_mode,
                        config=config, planner_client=client, seed=seed)


def main():
    parser = argparse.ArgumentParser(
        description='LSDA-GCA commands; generation is wired only through '
                    'campaign.run_campaign (run requires explicit flags).')
    parser.add_argument('command', choices=['validate', 'compose', 'grade', 'run', 'doctor'])
    parser.add_argument('scene', nargs='?')
    parser.add_argument('--answers')
    parser.add_argument('--config')
    parser.add_argument('--arms', help='comma-separated arm IDs for run (default: all)')
    parser.add_argument('--out')
    parser.add_argument('--allow-generation', action='store_true')
    parser.add_argument('--allow-api', action='store_true')
    parser.add_argument('--capture-verified', action='store_true')
    parser.add_argument('--review-mode', choices=['single', 'parallel'],
                        default='single',
                        help='single: one VLM call for all questions; '
                             'parallel: one call per question (parallel reviewer)')
    args = parser.parse_args()
    if args.command == 'doctor':
        if not args.config:
            parser.error('--config required')
        from .runtime import inspect_runtime
        result = inspect_runtime(read_json(args.config))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result['inventory_ready'] else 1)
    if not args.scene:
        parser.error('scene is required')
    scene = read_json(args.scene)
    if args.command == 'run':
        validate(scene)
        if not (args.allow_generation and args.allow_api and args.capture_verified):
            parser.error('run requires --allow-generation --allow-api --capture-verified')
        if not args.config or not args.out:
            parser.error('--config and --out required')
        from .campaign import parse_arms
        try:
            arms = parse_arms(args.arms) if args.arms is not None else None
            result = _run(scene, Path(args.config).resolve(), args.out,
                          review_mode=args.review_mode, arms=arms)
        except ValueError as error:
            parser.error(str(error))
    else:
        validate(scene)
        if args.command == 'compose':
            state = initial_state(scene)
            prompt, spans = compose(scene, state)
            result = {'global_prompt': prompt, 'spans': spans,
                      'group_prompts': {g['id']: compose(scene, state, g['id'])[0]
                                        for g in scene['groups']}}
        elif args.command == 'grade':
            if not args.answers:
                parser.error('--answers is required')
            result = grade(scene, read_json(args.answers))
        else:
            result = {'valid': True, 'scene_id': scene['id'],
                      'entities': len(scene['entities']),
                      'groups': len(scene['groups'])}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == 'run' and any(r['status'] == 'error' for r in result):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
