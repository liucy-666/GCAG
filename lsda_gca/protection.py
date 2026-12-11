"""Planner-side content protection: participants and identity entries.

The GCAG intervention is meant to remove *neighbour* knowledge, not to rewrite
the description of the entity that failed.  Two constraints express that:

``participants``
    Entries owned by any entity named in a failed question (its participants)
    are never offered to the planner and are rejected if a response tries to
    compress them anyway.  For an attribute failure this protects the failing
    entity; for a relation failure it protects every entity involved.

``identity_entries``
    Entries that carry an entity's identity/definition are never compressed.
    An entry is identity-designated when the scene annotates it
    (``entry_kind``/``identity`` or a ``dimensions`` value such as
    ``identity``/``definition``); when no annotation exists a conservative
    definitional-sentence heuristic is used and the source is recorded in the
    planner payload.

The spec is read from ``gca.protection`` in the run configuration and accepts
``"participants+identity"`` (default), ``"participants"``, ``"identity"``,
``"none"`` (the earlier unrestricted behaviour, kept as the ablation switch),
or an explicit ``{"participants": bool, "identity_entries": bool}`` mapping.

Layer note: this module only decides *what may be edited*.  The word-level
compressor (``compress.py``) still has no identity/anchor protection of its
own; a selected entry is shortened under the entity-level ``min_keep`` floor
that the planner chooses.
"""
from __future__ import annotations

import re

DEFAULT_LABEL = 'participants+identity'
_SUPPORTED = ('participants+identity', 'participants', 'identity', 'none')
_IDENTITY_DIMENSIONS = {'identity', 'definition', 'definitions', 'identity_entry'}
_IDENTITY_KEYS = ('entry_kind', 'identity', 'is_identity', 'identity_entry')
_IDENTITY_KINDS = {'identity', 'definition', 'definitional', 'identity_entry'}

# Definitional phrasing that does not depend on the entity name at sentence start.
_DEFINITIONAL_PHRASES = (
    ' also known as ', ' also called ', ' refers to ', ' is a style of ',
    ' is a type of ', ' is a kind of ', ' is a form of ', ' is a traditional ',
    ' are a style of ', ' are a type of ', ' are a kind of ', ' are a form of ',
)


def normalize_protection(spec=None):
    """Validate/normalise a protection spec into ``{label, participants, identity_entries}``."""
    if spec is None:
        spec = DEFAULT_LABEL
    if isinstance(spec, str):
        label = spec.strip().lower()
        if label not in _SUPPORTED:
            raise ValueError('Unsupported gca.protection value: %r (expected one of %s)'
                             % (spec, ', '.join(_SUPPORTED)))
        return {'label': label,
                'participants': label in ('participants+identity', 'participants'),
                'identity_entries': label in ('participants+identity', 'identity')}
    if isinstance(spec, dict):
        unknown = sorted(set(spec) - {'participants', 'identity_entries', 'label'})
        if unknown:
            raise ValueError('Unknown protection fields: ' + ', '.join(unknown))
        participants = bool(spec.get('participants', True))
        identity = bool(spec.get('identity_entries', True))
        label = spec.get('label') or '+'.join(
            name for name, on in (('participants', participants), ('identity', identity)) if on) or 'none'
        return {'label': label, 'participants': participants, 'identity_entries': identity}
    raise ValueError('gca.protection must be a string or mapping, got %r' % (type(spec).__name__,))


def entity_display_name(entity):
    """Human-facing entity name used by the definitional heuristic."""
    return (entity.get('name') or entity.get('id') or '').strip()


def _annotation_source(segment):
    """Return the annotation marker that designates an identity entry, if any."""
    kind = segment.get('entry_kind')
    if isinstance(kind, str) and kind.strip().lower() in _IDENTITY_KINDS:
        return 'entry_kind=%s' % kind.strip().lower()
    for key in _IDENTITY_KEYS:
        if key == 'entry_kind':
            continue
        if segment.get(key) is True:
            return key
    dims = segment.get('dimensions') or []
    for dim in dims:
        if isinstance(dim, str) and dim.strip().lower() in _IDENTITY_DIMENSIONS:
            return 'dimensions=%s' % dim.strip().lower()
    return None


def _name_pattern(name):
    """Regex matching "<name> ... is/are ..." at the start of a sentence."""
    cleaned = re.sub(r'[_/]+', ' ', name or '').strip()
    if not cleaned:
        return None
    escaped = re.escape(cleaned)
    return re.compile(r'^\s*(?:the\s+|an?\s+)?' + escaped + r'\b[^.;]{0,80}?\b(?:is|are|was|were)\b',
                      re.IGNORECASE)


def is_definitional(text, entity_name=None):
    """Conservative test for a sentence that defines the entity."""
    body = (text or '').strip()
    if not body:
        return False
    lowered = ' ' + body.lower() + ' '
    if any(phrase in lowered for phrase in _DEFINITIONAL_PHRASES):
        return True
    pattern = _name_pattern(entity_name or '')
    return bool(pattern and pattern.match(body))


def identity_source(segment, entity_name=None):
    """``(is_identity, source)`` where source is ``annotation``/``heuristic``/``None``."""
    marker = _annotation_source(segment)
    if marker:
        return True, 'annotation'
    if is_definitional(segment.get('text'), entity_name):
        return True, 'heuristic'
    return False, None


def protected_identity_ids(scene):
    """Segment ids that carry entity identity/definition, with their source."""
    names = {e['id']: entity_display_name(e) for e in scene.get('entities') or []}
    out = {}
    for segment in scene.get('segments') or []:
        hit, source = identity_source(segment, names.get(segment.get('entity_id')))
        if hit:
            out[segment['id']] = source
    return out
