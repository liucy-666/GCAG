# GCAG test dataset

This is the 537-scene matched test split used in the paper’s main comparison. Each of the nine methods in the final scoring roster covers the same 537 unique IDs. The ID is the join key across the prompt files and the visual checklist.

| Item | Count |
|:--|--:|
| Scenes with four entities | 259 |
| Scenes with five entities | 278 |
| Entity instances | 2,426 |
| Entity instances with cultural features | 2,215 |
| Presence requirements | 2,426 |
| Cultural-feature requirements | 3,447 |
| Relation requirements | 863 |
| **Total visual checklist items** | **6,736** |

Each checklist item is one scorable requirement tied to a scene ID. The count sums the items across the 537 scenes once. Every method's image for a given scene is assessed against that scene's checklist.

| Item type | Example from P0130 |
|:--|:--|
| Presence | Is the tempura udon visible and recognizable? |
| Cultural feature | Does the shrimp have a golden, crispy-looking coating? |
| Relation | Is the aehobak served with the tempura udon? |

## Files

- [prompts.json](prompts.json) and [baseline-prompts.json](baseline-prompts.json) are arrays of `{"id": "P0001", "prompt": "..."}` records. The texts are the FULL and Baseline prompts used for the matched scenes.
- [checklist.json](checklist.json) contains metadata and an `items` array. Each item has a stable `item_id`, prompt ID `p_id`, requirement `kind`, an observation question, and any dependencies or accepted visual variants. The repository’s [checklist loader](../offline_eval/checklist.py) validates item references.
- [SHA256SUMS](SHA256SUMS) lists the hashes of the three data files. On Linux, run `sha256sum -c SHA256SUMS` from this directory.

## Provenance and usage

The split is filtered from the original 541-prompt pool using the paper’s final matched scoring roster. The export keeps prompt text and checklist scoring fields and removes internal source paths and build metadata. The 537 FULL prompts were matched against the recorded FULL prompts. The export uses a new file checksum.

Use the text prompts as generation inputs or join your generated image manifest to the checklist by `p_id` for assessment. See the [evaluator guide](../offline_eval/README.md). The structured inputs for the legacy regional-repair runner have a separate schema, shown in [the tabletop example](../examples/scenes/tabletop.json).
