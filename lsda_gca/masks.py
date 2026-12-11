"""SAM-only persisted entity masks and exact group ownership; no bbox fallback."""
import numpy as np
from .io_utils import file_hash

MAX_ENTITIES = 64
OVERLAP_TOL = 0.03


def load_mask(entry, image=None):
    from PIL import Image
    if entry.get('source') != 'sam':
        raise ValueError('Only SAM entity masks are accepted')
    if file_hash(entry['path']) != entry['sha256']:
        raise ValueError('SAM mask checksum mismatch')
    if image is not None and file_hash(image) != entry['image_sha256']:
        raise ValueError('SAM mask image provenance mismatch')
    with Image.open(entry['path']) as im:
        values = np.asarray(im.convert('L'))
    if not np.isin(values, [0, 255]).all() or not values.any():
        raise ValueError('Nonempty binary SAM mask required')
    if values.shape != tuple(entry['shape']):
        raise ValueError('SAM mask dimensions mismatch')
    if image is not None:
        with Image.open(image) as im:
            if values.shape != (im.height, im.width):
                raise ValueError('SAM mask and source image dimensions mismatch')
    return values > 0


def _arbitrate(masks, order):
    """Nearest-centroid arbitration of contested pixels; returns exclusive stack."""
    first = next(iter(masks.values()))
    stack = np.zeros((len(order),) + np.asarray(first).shape, dtype=bool)
    for i, eid in enumerate(order):
        stack[i] = np.asarray(masks[eid], dtype=bool)
    winner = stack.argmax(axis=0)
    contested = stack.sum(axis=0) > 1
    total = max(1, int(sum(int(m.sum()) for m in masks.values())))
    overlap = float(contested.sum()) / total
    if contested.any():
        centres = []
        for i in range(len(order)):
            m = stack[i]
            if not m.any():
                centres.append((0.5, 0.5))
            else:
                ys, xs = np.nonzero(m)
                centres.append((xs.mean(), ys.mean()))
        ys, xs = np.nonzero(contested)
        distances = np.array([(xs - centres[i][0]) ** 2 + (ys - centres[i][1]) ** 2
                              for i in range(len(order))])
        distances[~stack[:, ys, xs]] = np.inf
        best = distances.argmin(axis=0)
        for i in range(len(order)):
            hit = best == i
            winner[ys[hit], xs[hit]] = i
    out = np.zeros_like(stack)
    for i in range(len(order)):
        out[i] = stack[i] & (winner == i)
    return out, overlap


def owner_masks(scene, entity_masks, grid_hw, device, dtype, *, image=None,
                max_entities=MAX_ENTITIES, overlap_tol=OVERLAP_TOL, active_groups=None):
    """Pool the already selected SAM masks; never segment again for repair."""
    import torch
    from PIL import Image
    if len(scene['entities']) > max_entities:
        raise ValueError('scene exceeds max_entities=%d' % max_entities)
    per_entity = {e['id']: load_mask(entity_masks[e['id']], image)
                  for e in scene['entities'] if e['id'] in entity_masks}
    if not per_entity:
        raise ValueError('no entity could be prompted/segmented by SAM')
    shapes = {m.shape for m in per_entity.values()}
    if len(shapes) != 1:
        raise ValueError('SAM masks must share source image dimensions')
    if len({entity_masks[e]['image_sha256'] for e in per_entity}) != 1:
        raise ValueError('SAM masks came from different images')
    order = list(per_entity)
    stack, overlap = _arbitrate(per_entity, order)
    if overlap > overlap_tol:
        raise ValueError('ownership_overlap: %.3f > %.3f' % (overlap, overlap_tol))
    shape = next(iter(shapes))
    arrays = {g['id']: np.zeros(shape, dtype=bool) for g in scene['groups']}
    group_of = {e: g['id'] for g in scene['groups'] for e in g['members']}
    for i, eid in enumerate(order):
        arrays[group_of[eid]] |= stack[i]
    arrays['background'] = ~stack.any(axis=0)
    gh, gw = grid_hw
    coverage = [np.asarray(Image.fromarray(m.astype('float32')).resize((gw, gh), Image.Resampling.BOX))
                for m in arrays.values()]
    winner = np.stack(coverage).argmax(axis=0)
    required_groups = ({g['id'] for g in scene['groups']} if active_groups is None
                       else set(active_groups))
    if required_groups - set(arrays):
        raise ValueError('Unknown active ownership group')
    owners, unrepresented = {}, []
    for i, gid in enumerate(arrays):
        arr = winner == i
        if not arr.any():
            if gid in required_groups:
                raise ValueError('mask_empty_group: ' + gid)
            unrepresented.append(gid)
            continue
        owners[gid] = torch.from_numpy(arr.copy()).to(device=device, dtype=dtype)[None, None]
    if not bool(torch.all(sum(owners.values()) == 1)):
        raise ValueError('Owner masks must partition the canvas exactly once')
    return owners, {'mask_source': 'sam', 'overlap': round(overlap, 6),
                    'unrepresented_cached_groups': [g for g in unrepresented if g != 'background'],
                    'entity_mask_sha256': {eid: entity_masks[eid]['sha256'] for eid in order},
                    'coverage': {g: float(m.float().mean()) for g, m in owners.items()}}
