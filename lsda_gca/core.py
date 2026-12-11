"""Pure state, scoring, prompt compilation and constrained group editing."""
from copy import deepcopy
import math
from .schema import validate, indexed
from .text import is_subsequence, multiset_retained, relation_statement, tokens


def initial_state(scene):
    validate(scene)
    return {'active': [s['id'] for s in scene['segments']], 'values': {},
            'groups': {g['id']: 'active' for g in scene['groups']}}


def compose(scene, state, group_id=None):
    entities = scene['entities']
    if group_id is not None:
        members = indexed(scene['groups'], 'group')[group_id]['members']
        entities = [e for e in entities if e['id'] in members]
    ids = {e['id'] for e in entities}
    prompt, spans = scene['scene'].strip()+' ', []
    for e in entities:
        prompt += e['name'] + (', '+e['placement'] if e.get('placement') else '') + '. '
        rows = [s for s in scene['segments'] if s['id'] in state['active'] and s['entity_id'] == e['id']]
        for s in rows:
            value = state['values'].get(s['id'], s['text']).strip()
            start = len(prompt); prompt += value
            spans.append({'id': s['id'], 'entity_id': e['id'], 'start': start, 'end': len(prompt)})
            prompt += '; '
    for r in scene.get('relations', []):
        # Group prompts retain boundary relations as explicit context.  The
        # released relation texts are often judging questions themselves, so
        # the prompt states the relation instead of asking it.
        if ids.intersection(r['members']):
            statement = relation_statement(r['text'])
            if statement: prompt += statement+' '
    return prompt.rstrip(' ;'), spans


def grade(scene, answers):
    questions = indexed(scene['questions'], 'question')
    if set(answers) != set(questions) or any(a not in ('yes','no','uncertain') for a in answers.values()):
        raise ValueError('Complete valid answers required; transport failures are not scores')
    items = {}
    def evaluate(key):
        if key in items: return items[key]
        q = questions[key]
        status = ('blocked' if any(evaluate(d) != 'pass' for d in q.get('depends', []))
                  else 'uncertain' if answers[key] == 'uncertain'
                  else 'pass' if answers[key] == q['expected'] else 'fail')
        items[key] = status
        return status
    for key in questions: evaluate(key)
    def summary(rows):
        required = [q for q in rows if q['required']]
        failed = [q['id'] for q in required if items[q['id']] != 'pass']
        passed = sum(items[q['id']] == 'pass' for q in required)
        return {'rate': passed/len(required) if required else None, 'passed': passed,
                'required': len(required), 'failed_ids': failed, 'all_pass': bool(required) and not failed}
    entities = {e['id']: summary([q for q in questions.values() if e['id'] in q['entity_ids']]) for e in scene['entities']}
    groups = {g['id']: summary([q for q in questions.values() if set(g['members']).intersection(q['entity_ids'])]) for g in scene['groups']}
    result = summary(list(questions.values()))
    result.update(items=items, entities=entities, groups=groups,
                  relations=summary([q for q in questions.values() if len(q['entity_ids']) > 1]))
    return result


def group_repair_gate(scene, evaluation):
    """Fixed 75% draft gate. Integer comparison includes the exact boundary."""
    rows = {}
    for group in scene['groups']:
        result = evaluation['groups'][group['id']]
        required = result['required']
        passed = result['passed']
        if required < 1 or not 0 <= passed <= required:
            raise ValueError('Every group requires a valid draft pass count')
        rows[group['id']] = {'passed': passed, 'required': required,
            'rate': passed / required, 'decision': 'keep' if passed * 4 >= required * 3 else 'repair'}
    return {'threshold': .75, 'groups': rows,
            'keep_groups': [g for g, r in rows.items() if r['decision'] == 'keep'],
            'repair_groups': [g for g, r in rows.items() if r['decision'] == 'repair']}


_PRESENCE_DIM = 'presence'


def is_presence_question(question):
    """True for the 'is this entity there at all' probe (dimension == presence)."""
    return (question.get('dimension') == _PRESENCE_DIM
            or question['id'].endswith('_presence'))


def _item_status(item):
    """Status of one graded question: ``grade`` stores dicts, tests use strings."""
    if isinstance(item, dict):
        return item.get('status')
    return item


def failed_kinds(scene, evaluation):
    """Classify failed required questions as 'absence' or 'interference'.

    These are reviewer-derived diagnostic labels, never repair eligibility gates.
    'absence' means a presence requirement failed or blocked this entity's
    attributes; 'interference' names a remaining failure and does not prove cause.
    """
    questions = indexed(scene['questions'], 'question')
    items = evaluation.get('items') or {}
    absent = {eid
              for q in questions.values()
              if is_presence_question(q)
              and _item_status(items.get(q['id'])) not in ('pass', None)
              for eid in q['entity_ids']}
    kinds = {}
    for qid in evaluation.get('failed_ids') or ():
        question = questions.get(qid)
        if question is None:
            continue
        kinds[qid] = ('absence'
                      if is_presence_question(question) or absent & set(question['entity_ids'])
                      else 'interference')
    return kinds


def update_groups(state, actions, scene):
    """Activate the source/target groups of accepted LLM edits, and no others."""
    out = deepcopy(state)
    group_of = {e: g['id'] for g in scene['groups'] for e in g['members']}
    active = set()
    for action in actions:
        if state['groups'][action['group_id']] != 'active':
            raise ValueError('Cannot activate a draft group at or above 75%')
        active.add(action['group_id'])
        active.update(group_of[e] for e in action['target_entity_ids']
                      if state['groups'][group_of[e]] == 'active')
    if active - set(out['groups']):
        raise ValueError('Unknown group in accepted edit batch')
    for gid in out['groups']:
        out['groups'][gid] = 'active' if gid in active else 'cached'
    return out


def apply_edit(scene, state, action):
    """Validate and commit one embedding-executed compression; no other edit mode."""
    if action.get('kind') != 'compress':
        raise ValueError('Only semantic compress actions are supported')
    out = deepcopy(state)
    group = indexed(scene['groups'], 'group')[action['group_id']]
    if state['groups'][group['id']] != 'active':
        raise ValueError('Cannot edit cached group')
    seg = indexed(scene['segments'], 'segment')[action['segment_id']]
    sid = seg['id']
    if sid not in state['active'] or seg['entity_id'] not in group['members']:
        raise ValueError('Inactive segment or source outside repair group')
    question = indexed(scene['questions'], 'question').get(action.get('question_id'))
    if question is None:
        raise ValueError('Known target question required')
    if action.get('source_group_id', group['id']) != group['id']:
        raise ValueError('Incorrect compression source group')
    if (action.get('provenance') or {}).get('engine') != 'embedding-extractive-unprotected-v1':
        raise ValueError('Pretrained semantic compression provenance required')
    value = (action.get('text') or '').strip()
    before = state['values'].get(sid, seg['text'])
    keep = action.get('min_keep')
    if type(keep) not in (int, float) or not math.isfinite(keep) or not 0 < keep < 1:
        raise ValueError('Invalid preservation threshold')
    if not value or len(tokens(value)) >= len(tokens(before)) or not is_subsequence(before, value):
        raise ValueError('Compression must shorten using original words')
    if multiset_retained(seg['text'], value) < keep:
        raise ValueError('Compression breaks the original-word retention floor')
    out['values'][sid] = value
    return out


def rank_segments(scene, state, group_id, segment_maps, mask):
    if not mask or any(not math.isfinite(v) or v < 0 for v in mask) or sum(mask) <= 0:
        raise ValueError('Nonempty finite region mask required')
    members = (indexed(scene['groups'], 'group')[group_id]['members'] if group_id is not None
               else [e['id'] for e in scene['entities']])
    result = []
    for s in scene['segments']:
        if s['id'] not in state['active'] or s['entity_id'] not in members: continue
        values = segment_maps[s['id']]
        if len(values) != len(mask) or any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError('Invalid segment observation')
        result.append({'segment_id': s['id'], 'score': sum(a*b for a,b in zip(values, mask))/sum(mask)})
    return sorted(result, key=lambda r: (-r['score'], r['segment_id']))
