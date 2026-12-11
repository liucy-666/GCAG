"""Offline runtime inventory; never downloads weights, calls APIs or generates images."""
import importlib.metadata
import json
import os
from pathlib import Path


def memory_snapshot():
    """CUDA allocated/peak-reserved MB; also used by inference diagnostics."""
    import torch
    if not torch.cuda.is_available():
        return None, None
    return (round(torch.cuda.memory_allocated() / 2 ** 20, 1),
            round(torch.cuda.max_memory_reserved() / 2 ** 20, 1))


def inspect_runtime(config):
    from .batch_runner import PIPELINE_REVISION
    versions, blockers, models = {}, [], {}
    for name in ('torch', 'diffusers', 'transformers', 'numpy', 'Pillow', 'huggingface-hub'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
            blockers.append('missing_dependency:' + name)
    cuda = False
    try:
        import torch
        cuda = torch.cuda.is_available()
    except ImportError:
        pass
    if not cuda:
        blockers.append('cuda_unavailable')
    generation = Path(config.get('model_dir', ''))
    models['generation'] = {'model': str(generation),
                            'model_index_present': (generation / 'model_index.json').is_file()}
    if not models['generation']['model_index_present']:
        blockers.append('generation_model_not_local')
    choices = {
        'embedding': (config.get('gca', {}).get('embedding', {}).get('model',
                      'sentence-transformers/all-MiniLM-L6-v2'),
                      config.get('gca', {}).get('embedding', {}).get('revision')),
        'sam': (config.get('segmentation', {}).get('sam_model', 'facebook/sam-vit-base'), None),
        'grounding': (config.get('segmentation', {}).get('grounding_model',
                     'IDEA-Research/grounding-dino-tiny'), None)}
    for kind, (model, revision) in choices.items():
        root = Path(model)
        def local_file(name):
            if root.is_dir():
                p = root / name
                return p if p.is_file() else None
            try:
                from huggingface_hub import try_to_load_from_cache
                value = try_to_load_from_cache(model, name, revision=revision)
                return Path(value) if isinstance(value, str) else None
            except Exception:
                return None
        config_path = local_file('config.json')
        weight = next((p for name in ('model.safetensors', 'pytorch_model.bin',
                                      'model.safetensors.index.json', 'pytorch_model.bin.index.json')
                       if (p := local_file(name)) is not None), None)
        shards_ok = True
        if weight and weight.name.endswith('.index.json'):
            shards = set(json.loads(weight.read_text(encoding='utf-8'))['weight_map'].values())
            shards_ok = all(local_file(name) is not None for name in shards)
        ready = bool(config_path and weight and shards_ok)
        models[kind] = {'model': model, 'config_present': bool(config_path),
                        'weights_present': bool(weight), 'shards_present': shards_ok,
                        'weight_inventory_complete': ready}
        if not ready:
            blockers.append(kind + '_weights_not_local')
    ev = config.get('evaluator', {})
    url = os.environ.get('GENLSDA_VLM_URL') or os.environ.get(ev.get('url_env', 'GENLSDA_VLM_URL')) or ev.get('url')
    model = os.environ.get('GENLSDA_VLM_MODEL') or os.environ.get(ev.get('model_env', 'GENLSDA_VLM_MODEL')) or ev.get('model')
    credential = bool(os.environ.get(ev.get('key_env', 'GENLSDA_VLM_KEY')))
    if not (url and model and credential):
        blockers.append('evaluator_configuration_or_credential_missing')
    return {'pipeline_revision': PIPELINE_REVISION, 'versions': versions,
            'cuda_available': cuda, 'models': models, 'blockers': blockers,
            'inventory_ready': not blockers,
            'scope': 'offline inventory; does not establish model loading, endpoint access or GPU execution'}
