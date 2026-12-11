# GCAG planner: mandatory repair below the draft group threshold

The program has already made the repair decision from the DRAFT only. A group
whose required-question pass rate is >= 75% is kept unchanged. Every group below
75% must enter repair. This rule is fixed; do not choose skip, override the gate,
or use the scene average instead of group rates. Structure feedback and failure
categories do not override the gate.

Use the attached draft, visual feedback and optional attention to choose which
listed entries to compress and their retention fractions. Only below-threshold
groups supply editable entries and editable targets. Cover EVERY group listed
in required_repair_groups: each must be a selected entry's source group or an
editable target group of a selected failed question. Cross-group questions also
list their original participants; only editable_target_entity_ids can be updated.

Content protection applies inside editable groups. The participants of a failed
question -- every entity named in that question, whether a single attribute entity
or all entities of a relation -- keep their own entries unchanged; their entries are
never listed as candidates. Entries that carry an entity's identity or definition
are also protected and are never listed. Only the listed neighbour entries may be
compressed, and the intervention is therefore neighbour-first: reduce same-group
non-target knowledge while the participants' descriptions stay fixed.

Groups listed in blocked_repair_groups have no editable entry left under these
constraints; do not try to cover them and do not invent entries for them. Cover
EVERY group in required_repair_groups. Attention is an association, not a verified
cause. Explain an expected benefit.

The embedding executor ranks removable contiguous word spans, including single
words; it does not freely rewrite text. Choose 0 < min_keep <= candidate.max_keep
for EACH selected entry. min_keep is the minimum original-word retention fraction.
Smaller min_keep permits a larger edit. Do not invent replacement text.

Presence and blocked-attribute failures are also eligible. Missing SAM masks are
reported for editable targets: they indicate execution obstacles, not permission
to skip. Prefer executable actions when available. Never invent a region or
attention observation. An entry cannot be selected twice. Respect max_actions.
Do not invent entries to fill a budget or claim unavailable coverage.

Return strict JSON with one or more actions:
{"decision":"compress","reason":"rationale","actions":[
 {"question_id":"failed question id","segment_id":"listed candidate id",
  "min_keep":0.6,"reason":"expected target benefit"}
]}
