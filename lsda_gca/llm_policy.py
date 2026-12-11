"""Visual + attention-conditioned LLM planning; no text generation by the editor.

The planner is constrained twice: candidates exclude the failed question's own
participants (neighbour-first intervention) and entries that carry an entity's
identity/definition, and the response validator rejects any action that reaches
into either protected set.  ``gca.protection`` selects the constraint set and
``"none"`` reproduces the earlier unrestricted behaviour for the ablation.
"""
import hashlib
import json
import math
from pathlib import Path

from .core import failed_kinds, group_repair_gate
from .compress import retention_limits, removal_budget
from .protection import (entity_display_name, normalize_protection,
                         protected_identity_ids)


class LLMCompressionPolicy:
    kind = 'llm_semantic'

    def __init__(self, client, *, budget=4, use_attention=True, protection=None):
        if type(budget) is not int or budget < 1:
            raise ValueError('Positive integer action budget required')
        self.client = client
        self.budget = budget
        self.use_attention = use_attention
        self.protection = normalize_protection(protection)
        self.skill = Path(__file__).with_name('prompts').joinpath('semantic_planner.md').read_text(encoding='utf-8')
        self.last_constraints = []
        self.last_plan = None

    def _identity_pool(self, scene, state):
        """Active segment ids that carry identity/definition text, with source."""
        if not self.protection['identity_entries']:
            return {}
        active = set(state['active'])
        return {sid: source for sid, source in protected_identity_ids(scene).items() if sid in active}

    def __call__(self, scene, state, evaluation, artifact):
        self.last_constraints = []
        self.last_plan = {'kind': self.kind, 'status': 'building',
                          'skill_sha256': hashlib.sha256(self.skill.encode()).hexdigest(),
                          'image_path': artifact.get('image_path'),
                          'image_sha256': artifact.get('image_sha256'),
                          'use_attention': self.use_attention, 'model_called': False,
                          'protection': dict(self.protection)}
        kinds = failed_kinds(scene, evaluation)
        gate = group_repair_gate(scene, evaluation)
        required_groups = set(gate['repair_groups'])
        self.last_plan['group_gate'] = gate
        if not required_groups:
            self.last_plan.update(status='threshold_skip', response={
                'decision': 'skip', 'actions': [], 'reason': 'All draft groups reach 75%'})
            return []
        questions = {q['id']: q for q in scene['questions']}
        groups = {e: g['id'] for g in scene['groups'] for e in g['members']}
        segments = {s['id']: s for s in scene['segments']}
        names = {e['id']: entity_display_name(e) for e in scene['entities']}
        identity_pool = self._identity_pool(scene, state)
        participant_blocked = set()
        blocked_by_question = {}
        feedback = {k: v for k, v in (artifact.get('visual_feedback') or {}).items()
                    if k != 'regions'}
        candidate_map, rows = {}, []
        for qid in evaluation.get('failed_ids', []):
            q = questions[qid]
            target = set(q['entity_ids'])
            editable_targets = {e for e in target if groups[e] in required_groups}
            if not editable_targets:
                continue
            attn = ((artifact.get('question_attention') or {}).get(qid) or {}) if self.use_attention else {}
            observations = attn.get('incoming_attention', []) + attn.get('self_attention', [])
            scores = {r['segment_id']: r['score'] for r in observations
                      if isinstance(r.get('score'), (int, float)) and math.isfinite(r['score'])}
            candidates = []
            for sid, seg in segments.items():
                if sid not in state['active'] or groups[seg['entity_id']] not in required_groups:
                    continue
                if self.protection['participants'] and seg['entity_id'] in target:
                    participant_blocked.add(sid)
                    blocked_by_question.setdefault(qid, set()).add(sid)
                    continue
                if sid in identity_pool:
                    continue
                limits = retention_limits(state['values'].get(sid, seg['text']))
                if limits['max_keep'] is None:
                    continue
                row = {'segment_id': sid, 'owner': seg['entity_id'],
                       'text': state['values'].get(sid, seg['text']),
                       'dimensions': seg.get('dimensions', []), **limits,
                       'attention_score': scores.get(sid)}
                candidates.append(row)
                candidate_map[(qid, sid)] = row
            if not candidates:
                protected = bool(self.protection['participants'] or self.protection['identity_entries'])
                self.last_constraints.append({
                    'question_id': qid,
                    'reason': 'no_candidate_under_protection' if protected else 'no_shortenable_entry',
                    'protected_participant_entity_ids': sorted(target)})
            total = sum(max(c['attention_score'] or 0, 0) for c in candidates)
            for rank, c in enumerate(sorted(candidates, key=lambda c: (-(c['attention_score'] or 0), c['segment_id'])), 1):
                c['attention_rank'] = rank if c['attention_score'] is not None else None
                c['attention_share'] = max(c['attention_score'], 0) / total if total and c['attention_score'] is not None else None
            rows.append({'question_id': qid, 'question': q['question'],
                         'dimension': q['dimension'], 'target_entity_ids': sorted(target),
                         'editable_target_entity_ids': sorted(editable_targets),
                         'failure_category': kinds.get(qid),
                         'target_sam_available': editable_targets.issubset(feedback.get('entity_masks') or {}),
                         'missing_target_masks': sorted(editable_targets - set(feedback.get('entity_masks') or {})),
                         'attention_available': bool(scores),
                         'protected_participant_entity_ids': sorted(
                             target) if self.protection['participants'] else [],
                         'candidates': candidates})
        # Groups whose entries are all protected cannot be repaired by an edit;
        # they are recorded and removed from the coverage the model must satisfy.
        repairable = {groups[c['owner']] for c in candidate_map.values()}
        blocked_groups = sorted(required_groups - repairable)
        planner_required = required_groups - set(blocked_groups)
        for group_id in blocked_groups:
            self.last_constraints.append({'group_id': group_id,
                                          'reason': 'all_candidate_entries_protected'})
        sources = {'annotation': 0, 'heuristic': 0}
        for source in identity_pool.values():
            sources[source] = sources.get(source, 0) + 1
        protection_block = {
            'spec': self.protection['label'],
            'participants': 'never_compressed' if self.protection['participants'] else 'allowed',
            'identity_entries': 'never_compressed' if self.protection['identity_entries'] else 'allowed',
            'participant_protected_segment_ids': sorted(participant_blocked),
            'identity_protected_segment_ids': sorted(identity_pool),
            'identity_sources': sources,
            'blocked_repair_groups': blocked_groups,
            'rules': [
                ('Entries owned by an entity named in a failed question are protected: they stay '
                 'in the prompt untouched and are never offered as candidates.'
                 if self.protection['participants'] else
                 'Participant entries may be selected (protection disabled).'),
                ('Entries carrying an entity identity/definition are protected and are never '
                 'offered as candidates.' if self.protection['identity_entries'] else
                 'Identity entries may be selected (protection disabled).')]}
        self.last_plan['protection_summary'] = {
            'label': self.protection['label'],
            'identity_sources': sources,
            'blocked_repair_groups': blocked_groups,
            'participant_protected_segments': len(participant_blocked),
            'identity_protected_segments': len(identity_pool)}
        if not planner_required:
            self.last_plan.update(status='protection_blocked', response={
                'decision': 'skip', 'actions': [],
                'reason': 'Every required repair group is covered only by protected entries'})
            return []
        # No expected-answer labels or hidden reference images are sent to the planner.
        payload = {'scene': scene['scene'], 'entities': scene['entities'],
                   'group_gate': gate, 'required_repair_groups': sorted(planner_required),
                   'blocked_repair_groups': [{'group_id': g, 'reason': 'all_candidate_entries_protected'}
                                             for g in blocked_groups],
                   'limits': {'max_actions': self.budget,
                              'protection': {'participants': protection_block['participants'],
                                             'identity_entries': protection_block['identity_entries']},
                              'retention_range': '0 < min_keep <= candidate.max_keep'},
                   'protection': protection_block,
                   'failures': rows, 'visual_feedback': feedback,
                   'requirements': [{'id': q['id'], 'question': q['question'],
                                     'entity_ids': q['entity_ids'], 'dimension': q['dimension'],
                                     'status': evaluation.get('items', {}).get(q['id'])}
                                    for q in scene['questions']]}
        self.last_plan.update(input=payload, status='ready')
        hard_protected = {qid: set(identity_pool) | blocked_by_question.get(qid, set())
                          for qid in {row['question_id'] for row in rows}}
        prompt = self.skill + '\nINPUT_JSON\n' + json.dumps(payload, ensure_ascii=False)
        self.last_plan['request_sha256'] = hashlib.sha256(prompt.encode()).hexdigest()
        self.last_plan['attempts'] = []
        feedback_text = ''
        for attempt in range(3):
            self.last_plan['model_called'] = True
            record = {'attempt': attempt + 1}
            self.last_plan['attempts'].append(record)
            try:
                rec, provenance = self.client.request(prompt + feedback_text, [artifact['image_path']])
                self.last_plan.update(response=rec, provenance=provenance)
                record.update(response=rec, provenance=provenance)
                actions = self._validate(rec, candidate_map, questions, segments, groups,
                                         planner_required, hard_protected)
            except ValueError as exc:
                self.last_plan.update(status='error', error=str(exc))
                record['validation_error'] = str(exc)
                if attempt == 2:
                    raise
                feedback_text = ('\nRejected plan: ' + str(exc)
                                 + '\nReturn a valid compress plan covering every listed required '
                                   'repair group, using only the listed candidate entries. Skip is forbidden.')
            except Exception as exc:
                self.last_plan.update(status='error', error=str(exc))
                raise
            else:
                self.last_plan.pop('error', None)
                self.last_plan.update(status='accepted', actions=actions)
                return actions

    def _validate(self, rec, candidates, questions, segments, groups, required_groups, hard_protected=()):
        if not isinstance(rec, dict) or rec.get('decision') != 'compress':
            raise ValueError('Draft groups below 75% must be modified; skip is forbidden')
        actions = rec.get('actions')
        if not isinstance(actions, list) or len(actions) > self.budget:
            raise ValueError('Invalid planner actions/budget')
        if not isinstance(rec.get('reason'), str) or not rec['reason'].strip():
            raise ValueError('Planner rationale required')
        if not actions:
            raise ValueError('A required repair needs at least one action')
        result, used = [], set()
        for a in actions:
            if not isinstance(a, dict):
                raise ValueError('Planner action must be an object')
            qid, sid = a.get('question_id'), a.get('segment_id')
            if sid in hard_protected.get(qid, ()):
                raise ValueError('Planner selected a protected entry (participant or identity)')
            if (qid, sid) not in candidates or sid in used:
                raise ValueError('Unknown or duplicate candidate')
            keep = a.get('min_keep')
            if type(keep) not in (int, float) or not math.isfinite(keep) or not 0 < keep <= candidates[(qid, sid)]['max_keep']:
                raise ValueError('Invalid planner word-retention ratio')
            if not isinstance(a.get('reason'), str) or not a['reason'].strip():
                raise ValueError('Action rationale required')
            c = candidates[(qid, sid)]
            removal_budget(c['text'], keep)
            used.add(sid)
            result.append({'kind': 'compress', 'question_id': qid,
                           'question': questions[qid]['question'], 'segment_id': sid,
                           'entity_id': segments[sid]['entity_id'],
                           'group_id': groups[segments[sid]['entity_id']],
                           'source_group_id': groups[segments[sid]['entity_id']],
                           'question_entity_ids': questions[qid]['entity_ids'],
                           'target_entity_ids': [e for e in questions[qid]['entity_ids'] if groups[e] in required_groups],
                           'min_keep': float(keep), 'reason': a['reason'],
                           'attention_score': c['attention_score'],
                           'attention_share': c['attention_share'],
                           'attention_rank': c['attention_rank'], 'ranking_source': 'llm_visual_attention',
                           'protection': self.protection['label']})
        covered = {a['group_id'] for a in result}
        covered.update(groups[e] for a in result for e in a['target_entity_ids'])
        if required_groups - covered:
            raise ValueError('Required repair groups not covered: ' + ', '.join(sorted(required_groups - covered)))
        return result
