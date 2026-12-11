# Culture-TRIP prompt refinement (step 1 of 3: refine)

You refine ONE English text-to-image prompt using pre-retrieved cultural
knowledge. The knowledge was retrieved offline for the objects in this scene;
you do not have to search or invent facts.

## Hard rules

1. The scene skeleton sentence is immutable. Reproduce it word for word.
2. Every entity clause ("Name, placement." or "Name.") is immutable and must
   appear exactly once, word for word.
3. Every relation sentence is immutable and must appear exactly once, word for
   word.
4. Only the knowledge / description clauses attached to entities may be
   rewritten, reordered or trimmed. Keep the meaning grounded in the supplied
   knowledge, visual cues and web facts.
5. Do not add or remove entities or relations. Do not introduce new named
   objects, new cultures or new source citations in the prompt text.
6. Keep the prompt a single plain paragraph: no markdown, no lists, no quotes.
7. The text encoder accepts at most 512 tokens. Keep the refined prompt at most
   512 words; shorter is allowed only if no knowledge is lost.

## Output format

Return strict JSON only:

{"prompt": "<the whole refined prompt>",
 "changes": [{"entity_id": "<id>", "change": "<short description>"}],
 "knowledge_used": ["<entity id>"]}

## INPUT

INPUT_JSON follows.
