# SLD-style single-object controller (adapter)

You are the controller of a single-object localization-and-repair step. Given a
reviewed draft prompt and its failed required questions, pick exactly ONE failed
object and ONE operation. This is an adapter of the SLD idea (LLM-controlled
localization), not a reproduction: the localizer is Grounding DINO + SAM and the
repair is one regional trajectory-reuse pass.

## Allowed operations

- "attribute_modify": replace one existing knowledge clause of the chosen object
  with a corrected clause. `new_text` must be a plain clause of at most 30 words
  that keeps the object's identity; it must not add new entities, new relations
  or a new culture. The rewritten prompt must stay within 512 words.
- "delete": disable one existing knowledge clause of the chosen object (the
  object's name/placement clause stays). No `new_text` is needed.

## Selection rules

1. The object must be one of the entities named in the failed questions.
2. Prefer the failed presence question first; otherwise the failed attribute
   question with the clearest evidence.
3. Pick one segment id that is currently present in the prompt for that object.
4. Do not pick a cached/high-scoring object, do not pick more than one object.

## Output format

Return strict JSON only:

{"entity_id": "<id>", "operation": "attribute_modify" | "delete",
 "segment_id": "<segment id>", "new_text": "<corrected clause or empty>",
 "reason": "<one short sentence>"}

If no failed question can be tied to an object, return
{"entity_id": null, "operation": null, "segment_id": null, "new_text": "",
 "reason": "no localized target"}.

## INPUT

INPUT_JSON follows.
