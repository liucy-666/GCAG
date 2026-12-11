"""Versioned multi-entity scene contracts; no implicit left/right or A/B roles."""
VERSION = "lsda-gca-scene-v1"


def indexed(rows, kind):
    result = {}
    for row in rows:
        key = row.get('id')
        if not isinstance(key, str) or not key.strip() or key in result:
            raise ValueError('Invalid/duplicate '+kind+' ID')
        result[key] = row
    return result


def validate(scene):
    if scene.get('version') != VERSION:
        raise ValueError('Unsupported scene version')
    sid = scene.get('id')
    if (not isinstance(sid, str) or not sid.strip() or sid in ('.', '..')
            or any(c in sid for c in '/\\:') or not str(scene.get('scene', '')).strip()):
        raise ValueError('Scene ID and scene description required')
    entities = indexed(scene['entities'], 'entity')
    groups = indexed(scene['groups'], 'group')
    if 'background' in groups:
        raise ValueError('background is reserved for unowned image regions')
    segments = indexed(scene['segments'], 'segment')
    relations = indexed(scene.get('relations', []), 'relation')
    questions = indexed(scene['questions'], 'question')
    if len(entities) < 2 or not groups or not questions:
        raise ValueError('At least two entities, groups and questions required')
    members = []
    for g in groups.values():
        if not g['members'] or len(set(g['members'])) != len(g['members']):
            raise ValueError('Invalid group members')
        members.extend(g['members'])
    if len(members) != len(set(members)) or set(members) != set(entities):
        raise ValueError('Groups must partition entities exactly once')
    for e in entities.values():
        if not str(e.get('name', '')).strip():
            raise ValueError('Entity name required')
    for s in segments.values():
        if s['entity_id'] not in entities or not s['text'].strip() or not s.get('dimensions'):
            raise ValueError('Invalid segment')
    for r in relations.values():
        if len(set(r['members'])) < 2 or set(r['members']) - set(entities) or not r['text'].strip():
            raise ValueError('Invalid relation')
    for q in questions.values():
        owners = q.get('entity_ids', [])
        if not owners or len(set(owners)) != len(owners) or set(owners)-set(entities):
            raise ValueError('Invalid question owners')
        if q.get('expected') not in ('yes', 'no') or type(q.get('required')) is not bool:
            raise ValueError('Explicit expected/required needed')
        if not q.get('question', '').strip() or not q.get('dimension'):
            raise ValueError('Question text and dimension required')
        if set(q.get('depends', []))-set(questions):
            raise ValueError('Unknown dependency')
        if set(q.get('segment_ids', []))-set(segments):
            raise ValueError('Unknown segment reference')
    seen, visiting = set(), set()
    def visit(key):
        if key in visiting: raise ValueError('Question dependency cycle')
        if key in seen: return
        visiting.add(key)
        for dep in questions[key].get('depends', []): visit(dep)
        visiting.remove(key); seen.add(key)
    for key in questions: visit(key)
    for eid in entities:
        if not any(q['required'] and eid in q['entity_ids'] for q in questions.values()):
            raise ValueError('Each entity needs required evaluation')
    return scene
