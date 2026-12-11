"""Whole-image attention observations for group editing; no causal claims."""
import json
from pathlib import Path
from .io_utils import file_hash, digest
from .core import rank_segments
from .masks import load_mask


def question_attention(scene, state, artifact, review, evaluation, prompt):
    path = artifact.get('attention_path')
    if not path: return {}
    record = json.loads(Path(path).read_text(encoding='utf-8'))
    if record.get('prompt_hash') != digest(prompt): raise ValueError('Observation prompt mismatch')
    if record.get('image_sha256') != file_hash(artifact['image_path']): raise ValueError('Observation image mismatch')
    if record.get('seed') != artifact.get('seed'): raise ValueError('Observation seed mismatch')
    grid = record['grid']
    questions = {q['id']:q for q in scene['questions']}
    result = {}
    for qid, question in questions.items():
        if qid not in evaluation['failed_ids']: continue
        targets = set(question['entity_ids'])
        masks = []
        sources = {}
        for eid in sorted(targets):
            entry = review.get('entity_masks', {}).get(eid)
            if entry is None:
                continue
            from PIL import Image
            import numpy as np
            values = load_mask(entry, artifact['image_path'])
            pooled = Image.fromarray(values.astype('float32')).resize(
                (grid[1], grid[0]), Image.Resampling.BOX)
            masks.append(np.asarray(pooled).reshape(-1).tolist())
            sources[eid] = 'sam_mask'
        if len(masks) != len(targets): continue
        mask = [max(v) for v in zip(*masks)]
        rows = rank_segments(scene,state,None,record['segment_maps'],mask)
        segments = {s['id']:s for s in scene['segments']}
        owners = {eid:g['id'] for g in scene['groups'] for eid in g['members']}
        rows = [{**r,'entity_id':segments[r['segment_id']]['entity_id'],
                 'source_group_id':owners[segments[r['segment_id']]['entity_id']]} for r in rows]
        result[qid] = {'target_entity_ids':sorted(targets),
                      'region_sources':sources,
                      'self_attention':[r for r in rows if r['entity_id'] in targets],
                      'incoming_attention':[r for r in rows if r['entity_id'] not in targets],
                      'measurement':'mean_segment_attention_in_target_region',
                      'causal_interference_verified':False}
    return result
