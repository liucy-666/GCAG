# Paper results

Values follow Tables 1–3 and Figure 4 of *Compress Your Neighbors: Cross-Entity Knowledge Repair for Cultural Image Composition*. The README contains the main comparison from Table 1.

## Benchmark and scoring

The main comparison covers 537 matched scenes. The checklist contains 6,736 requirements across 2,426 entity instances. Cultural features appear in every scene and cover 2,215 entity instances. Each scene’s final score combines GLM-5.3-flash and DeepSeek-flash judgments with human adjudication for substantial disagreements.

| Metric | Aggregation |
|:--|:--|
| CFF | Mean feature score within each feature-bearing entity, then mean across those entities within a scene, then mean across scenes |
| SRF | Pool presence and relation requirements within each scene, then average scenes |
| Complete | Fraction of feature-bearing entities with all evaluated features satisfied within a scene, then mean across scenes |
| Unresolved | Fraction of undecidable presence, feature, and relation requirements within a scene, then mean across scenes |

For lower-bound scores (L), a confirmed satisfied item scores 1, and both unsatisfied and unresolved items score 0. Upper-bound scores (U) also credit unresolved items. Explicit absence invalidates dependent features and relations. Execution-missing items are excluded from the evaluated denominator. Scores are percentages. Deltas are percentage points.

## Cultural-feature breakdown

Table 2 reports CFF-L (%) for the same 537 scenes, with equal entity weighting within each dimension.

| Method | Color | Material | Pattern | Texture | Shape | Components |
|:--|--:|--:|--:|--:|--:|--:|
| Baseline | 22.15 | 21.93 | 5.57 | 16.43 | 6.19 | 5.38 |
| Prompt Enhancer | 35.85 | 34.57 | 9.14 | 14.98 | 11.67 | 5.46 |
| Visual Prompter | 39.20 | 31.21 | 10.73 | 18.79 | 14.03 | 4.69 |
| PAG | 39.35 | 31.35 | 9.75 | 19.31 | 14.38 | 5.70 |
| Generic Rewrite | 40.46 | 33.15 | 11.65 | 21.84 | 14.33 | 5.70 |
| Culture-TRIP | 39.37 | 31.82 | 10.11 | **23.46** | 12.75 | 4.58 |
| FULL | 37.06 | 31.85 | 10.04 | 19.36 | 13.31 | 4.43 |
| FULL Select | 35.95 | 29.81 | 9.46 | 19.90 | 13.31 | 4.87 |
| **GCAG** | **41.99** | **37.30** | **12.56** | 23.03 | **18.16** | **7.14** |

## Component study

Table 3 reports confirmed scores on 100 matched scenes. Δ is the CFF-L difference from complete GCAG.

| Variant | CFF-L (%) | SRF-L (%) | Complete-L (%) | Δ (pp) |
|:--|--:|--:|--:|--:|
| **GCAG** | **32.48** | **46.20** | **24.05** | — |
| w/o compression (FULL) | 27.01 | 42.05 | 18.33 | −5.47 |
| Random selection | 26.51 | 42.03 | 17.83 | −5.97 |
| w/o identity protection | 26.85 | 42.10 | 18.16 | −5.64 |
| w/o retention floor | 25.91 | 41.54 | 16.85 | −6.57 |
| w/o spatial locality | 27.26 | 42.66 | 18.58 | −5.22 |

## Knowledge-addition diagnostic

![Degradation at 2, 3, 4 and 5 input entities: 17%, 21%, 36% and 34%. Overall: 27%.](assets/degradation.png)

Figure 4, replotted. Each bar summarizes 100 before/after pairs, sampled at seed 1. Each pair varies the designated knowledge of one entity while keeping the other descriptions and questions fixed. The overall count is 108 of 400 pairs.
