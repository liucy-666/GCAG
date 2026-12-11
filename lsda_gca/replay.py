"""Tensor-only regional replay, independent of diffusers and legacy HandOff.

z[0] is initial noise; z[k+1] is after step k. A candidate update callback must
own a correctly restored scheduler. This module never infers scheduler history.
"""
from dataclasses import dataclass
from copy import deepcopy


@dataclass
class Trajectory:
    id: str
    metadata: dict
    states: list

    def validate(self):
        import torch
        required = {'model', 'scheduler', 'timesteps', 'seed', 'initial_hash', 'layout_hash', 'owners_hash', 'conditions_hash'}
        if not self.id or not required.issubset(self.metadata): raise ValueError('Incomplete trajectory provenance')
        if len(self.states) != len(self.metadata['timesteps'])+1 or len(self.states) < 2:
            raise ValueError('Trajectory must include initial and every post-step state')
        first = self.states[0]
        if first.ndim != 4: raise ValueError('Expected BCHW latent states')
        for s in self.states:
            if s.shape != first.shape or s.dtype != first.dtype or s.device != first.device or not torch.isfinite(s).all():
                raise ValueError('Incompatible/nonfinite trajectory state')
        return self


def require_branch_step(branch_step, n):
    """Explicit branch index; no coercion (int(None) must never be swallowed)."""
    if type(branch_step) is not int:
        raise TypeError("branch_step must be an int, got %r" % (branch_step,))
    if not 0 <= branch_step < n:
        raise ValueError("branch_step must be in [0,%d), got %d" % (n, branch_step))
    return branch_step


def expand_owner_mask(mask, like):
    """Pooled token-grid owner mask -> dense latent grid (nearest, block-copy).

    group_owner_masks arbitrates at the transformer patch grid; Eq.(gca_replay)
    composes dense latents, so each patch cell's owner is applied to its whole
    patch block. Disjointness/one-hot is preserved by construction."""
    h, w = like.shape[-2:]
    mh, mw = mask.shape[-2:]
    if (mh, mw) == (h, w):
        return mask
    if h % mh or w % mw:
        raise ValueError("Owner mask grid %r does not divide latent grid %r"
                         % ((mh, mw), (h, w)))
    return mask.repeat_interleave(h // mh, dim=-2).repeat_interleave(w // mw, dim=-1)


def check_schedule(recorded, current, tol=1e-2):
    """Prove the live scheduler sits at the parent's k0, not at step 0.

    Scheduler position is positional state, not inferred from the latent: a
    scheduler that starts at step 0 while the parent branches at k0 still
    produces finite latents, just at the wrong noise level. The parent's
    recorded timesteps are authoritative, so any length difference or drift
    beyond `tol` is a hard error (no re-derivation, no clamping)."""
    rec = [float(t) for t in recorded]
    cur = [float(t) for t in current]
    if len(rec) != len(cur):
        raise ValueError("Schedule length drift: parent=%d current=%d"
                         % (len(rec), len(cur)))
    drift = max((abs(a - b) for a, b in zip(cur, rec)), default=0.0)
    if drift > tol:
        raise ValueError("Schedule drift vs parent trajectory: %.6g" % drift)
    return drift


def replay(parent, owners, active_ids, update, *, candidate_id, metadata, branch_step=0):
    """update(k, current, active_ids) returns a full-canvas post-step candidate.

    Cache is always from ONE parent; active predictions may read shared context.
    No independence or visible-pixel invariance is implied.
    """
    import torch
    parent.validate()
    active_ids = tuple(active_ids)
    if not active_ids or len(set(active_ids)) != len(active_ids) or set(active_ids)-set(owners):
        raise ValueError('Explicit unique active owner IDs required')
    if not candidate_id or candidate_id == parent.id: raise ValueError('Distinct candidate ID required')
    for field in ('model','scheduler','timesteps','seed','initial_hash','layout_hash','owners_hash'):
        if metadata.get(field) != parent.metadata[field]: raise ValueError('Cache mismatch: '+field)
    if not metadata.get('conditions_hash'): raise ValueError('Candidate conditions provenance required')
    n = len(parent.states)-1
    if type(branch_step) is not int or not 0 <= branch_step < n: raise ValueError('Invalid branch step')
    first = parent.states[0]
    total = torch.zeros_like(first)
    active = torch.zeros_like(first)
    for gid, mask in owners.items():
        if mask.shape != (1,1,*first.shape[-2:]) or mask.device != first.device:
            raise ValueError('Owners must be 11HW on the trajectory device')
        if not torch.all((mask == 0) | (mask == 1)) or not torch.any(mask):
            raise ValueError('Owners must be nonempty binary masks')
        total += mask
        if gid in active_ids: active += mask
    if not torch.all(total == 1): raise ValueError('Owners must partition the canvas exactly once')
    states = [s.clone() for s in parent.states[:branch_step+1]]
    audit = []
    with torch.no_grad():
        for k in range(branch_step,n):
            proposed = update(k, states[-1].clone(), active_ids)
            if proposed.shape != first.shape or proposed.dtype != first.dtype or proposed.device != first.device or not torch.isfinite(proposed).all():
                raise ValueError('Invalid post-step candidate')
            result = active*proposed+(1-active)*parent.states[k+1]
            audit.append({'step': k, 'active_ids': list(active_ids),
                          'cached_max_error': float(((1-active)*(result-parent.states[k+1])).abs().max())})
            states.append(result)
    meta = deepcopy(metadata); meta.update(parent_id=parent.id, branch_step=branch_step,
                                           active_ids=list(active_ids), step_audit=audit)
    return Trajectory(candidate_id, meta, states).validate()
