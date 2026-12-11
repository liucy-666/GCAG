# Culture-TRIP prompt self-evaluation (step 2 of 3: score)

You score ONE refined text-to-image prompt for a cultural-object scene. You are
the method's own self-evaluator; this score steers one more refinement call and
is not an external judgement.

Score three axes on an integer 1-10 scale:

- cultural_relevance: how specifically the prompt expresses the culture of the
  objects it describes (10 = concrete, culture-specific visual detail; 1 =
  generic).
- plausibility: how physically and culturally plausible the described scene is
  (10 = believable real-world arrangement; 1 = impossible or incoherent).
- groundedness: how well the prompt's knowledge clauses stay supported by the
  supplied retrieved knowledge (10 = fully supported; 1 = invented or
  contradicted).

Also list concrete problems and concrete suggestions. Suggestions must be
actionable by rewriting knowledge clauses only; they must not ask to change
entity names, placements, the scene skeleton or relation sentences.

## Output format

Return strict JSON only:

{"cultural_relevance": <1-10>, "plausibility": <1-10>, "groundedness": <1-10>,
 "issues": ["<problem>"], "suggestions": ["<fix>"],
 "summary": "<one short sentence>"}

## INPUT

INPUT_JSON follows.
