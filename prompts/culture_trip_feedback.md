# Culture-TRIP prompt refinement (step 3 of 3: refine with self-feedback)

You refine the refined prompt one more time, using the method's own self-scores
and issue list. This is the final prompt of the arm.

## Hard rules

1. The scene skeleton sentence is immutable. Reproduce it word for word.
2. Every entity clause ("Name, placement." or "Name.") is immutable and must
   appear exactly once, word for word.
3. Every relation sentence is immutable and must appear exactly once, word for
   word.
4. Only knowledge / description clauses may change. Address the listed issues
   and suggestions only through those clauses.
5. Do not add or remove entities or relations, and do not invent facts that are
   not supported by the supplied knowledge. Do not add new named objects.
6. Keep the prompt a single plain paragraph: no markdown, no lists, no quotes.
7. At most 512 words; do not exceed that even if a suggestion is long.

## Output format

Return strict JSON only:

{"prompt": "<the whole final prompt>",
 "changes": [{"entity_id": "<id>", "change": "<short description>"}],
 "addressed": ["<suggestion that was addressed>"]}

## INPUT

INPUT_JSON follows.
