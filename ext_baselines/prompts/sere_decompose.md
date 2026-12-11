# SERE - atomic concept decomposition (VisualPrompter, ICLR 2026)

You decompose a text-to-image prompt into atomic visual concepts that can be
verified by looking at one generated image.

Rules:
- Use ONLY information that is explicitly stated in the prompt. Never add
  cultural, material or provenance knowledge that the prompt does not contain.
- 4 to {max_concepts} concepts. Every concept must be checkable with a yes/no
  question about visible pixels (object present, colour, material appearance,
  pattern, shape, component, count, spatial relation).
- Do not invent entities that are not in the prompt.
- `question` must be answerable without knowing the expected answer.
- `depends_on` lists ids of concepts that must be true for this concept to be
  meaningful (for example an attribute depends on its object). Use [] when the
  concept is independent.

Return JSON only:
{
  "concepts": [
    {"id": "c1", "text": "the serving plate", "question": "Is a serving plate visible?", "depends_on": []},
    {"id": "c2", "text": "the plate has a blue painted landscape motif", "question": "Does the plate show a blue painted landscape motif?", "depends_on": ["c1"]}
  ]
}
