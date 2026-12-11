<div align="center">
  <h1><img src="docs/assets/gcag-logo.png" width="84" align="middle" alt="GCAG mascot, an orange robot holding a pair of scissors">&nbsp; Compress Your Neighbors</h1>
  <p><strong>Cross-Entity Knowledge Repair for Cultural Image Composition</strong></p>
  <p>
    <a href="#framework">Framework</a> ·
    <a href="#method">Method</a> ·
    <a href="#results">Results</a> ·
    <a href="#test-dataset">Test Dataset</a> ·
    <a href="#quickstart">Quickstart</a> ·
    <a href="docs/reproduction.md">复现说明</a>
  </p>
</div>

---

[![Four cultural scenes comparing Standard, Cultural RAG, and GCAG: Vera Cruz of Caspe, soju, tempura udon, and cuzcuz paulista](docs/assets/phenomenon.webp)](docs/assets/phenomenon.webp)

*Qualitative comparison across four scenes. Red boxes highlight incorrect depictions and green boxes highlight correct ones. Click the figure to inspect it at full resolution.*

## Overview

Adding cultural knowledge about one entity can change how nearby entities appear in a generated image. **GCAG** uses visual feedback to pinpoint an unmet requirement, selectively reduce neighboring knowledge, and repair the affected region. In the tempura udon example, the repair brings back the golden coating on the shrimp.

## Framework

[![GCAG architecture showing draft diagnosis, protected knowledge intervention, and grouped trajectory repair](docs/assets/method.png)](docs/assets/method.png)

<details>
<summary>Illustrated walkthrough with Bunad, Kulhar, and Patera</summary>

[![Full-knowledge and selective-knowledge generation compared on Bunad, Kulhar, and Patera](docs/assets/workflow.png)](docs/assets/workflow.png)

</details>

## Method

1. **Draft and diagnose.** Generate a full-knowledge draft and record attention and the denoising trajectory. A vision-language reviewer checks visual requirements and localizes the participants of unmet requirements.
2. **Select entries to remove.** For each eligible failed requirement, keep its participants’ descriptions fixed. Rank eligible entries from other entities in the same interaction group using regional attention and descriptive priority. Identity protection, a per-entity minimum number of retained entries, and a deletion budget constrain the edits.
3. **Repair and verify.** Resume from the draft trajectory, write updates into active group regions, and reuse cached draft states elsewhere. Check the whole scene and compare the draft and repair. A tie keeps the draft.

## Results

**GCAG reaches 29.95% CFF-L, 44.86% SRF-L, and 20.93% Complete-L on 537 matched scenes.** The gains over FULL are **6.38**, **4.61**, and **6.40** percentage points, respectively.

| Method | CFF-L ↑ | SRF-L ↑ | Complete-L ↑ | CFF-U | Complete-U | Unresolved ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| Baseline | 14.23 | 29.64 | 8.16 | 55.25 | 50.63 | 37.27 |
| Prompt Enhancer | 23.98 | 37.89 | 15.86 | 60.45 | 55.30 | 32.77 |
| Visual Prompter | 25.55 | 41.28 | 17.01 | 62.86 | 57.36 | 33.36 |
| PAG | 25.01 | 40.02 | 16.57 | 62.24 | 56.77 | 33.28 |
| Generic Rewrite | 26.05 | 42.44 | 16.83 | 66.87 | 61.04 | 37.14 |
| Culture-TRIP | 24.30 | 41.36 | 15.61 | 64.66 | 58.96 | 36.22 |
| FULL | 23.57 | 40.25 | 14.53 | 65.19 | 59.32 | 37.05 |
| FULL Select | 23.02 | 39.32 | 14.51 | 66.81 | 61.28 | 39.43 |
| **GCAG** | **29.95** | **44.86** | **20.93** | 66.83 | 61.38 | 33.11 |

Table 1, percentages. L credits confirmed satisfaction. U also credits unresolved requirements. The paper combines GLM-5.3-flash and DeepSeek-flash judgments with human adjudication before averaging over scenes. [Metric definitions, feature breakdown, and component ablations](docs/results.md).

## Test Dataset

**537 scenes · 2,426 entity instances · 6,736 visual checklist items.** Each item checks one requirement in a generated image, such as whether an entity appears, whether it has a specific cultural feature, or whether two entities have the expected relationship.

| File | Contents |
|:--|:--|
| [Full-knowledge prompts](benchmark/prompts.json) | 537 prompts keyed by test ID |
| [Baseline prompts](benchmark/baseline-prompts.json) | 537 corresponding prompts without knowledge enrichment |
| [Visual checklist](benchmark/checklist.json) | 2,426 presence, 3,447 cultural-feature, and 863 relation requirements |
| [Dataset card](benchmark/README.md) | Schema, checksums, and provenance |

## Quickstart

From the repository root, use Python 3.10 or later to check the bundled scene and compile its prompts.

```bash
python -m lsda_gca validate examples/scenes/tabletop.json
python -m lsda_gca compose examples/scenes/tabletop.json
python -m offline_eval.independence
```

The checkout includes an executable LSDA-GCA implementation with SD3.5 and FLUX backends, plus an independent evaluator. Its `llm-semantic-sam-v4-group75` path uses a 75% group gate and LLM-directed word-level compression. The paper results above describe the whole-entry deletion protocol. See [implementation and reproduction](docs/reproduction.md) for runtime setup, runnable commands, and experiment provenance.
