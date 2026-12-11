# offline_eval — independent offline VLM judge (GCAG main experiment, k=1)

Frozen interface **v1** for the offline evaluation stage of the GCAG main
experiment. Protocol tag: `gcag-offline-v1-k1` (package version 1.0.0).
This package is server-side code: it reads scene/checklist data only through
JSON paths and **must not import any `lsda_gca` module** (protocol D6).
`python -m offline_eval.independence` enforces that mechanically.

Everything below is a contract other workstreams (arm runner, checklist
builder, reporting) can rely on. Do not silently change field names; bump the
protocol/cache-key version instead.

---

## 1. Quick start

Run from the repository root. Use the released 537-scene checklist and point the manifest at your generated images:

```bash
# smoke: no network, no API keys needed
python -m offline_eval --version
python -m offline_eval judge --manifest images_manifest.jsonl \
    --checklist benchmark/checklist.json \
    --out results/judge --mock --workers 8 --include-mechanism

# real run (keys: GENLSDA_VLM_KEY or --api-key-file)
python -m offline_eval judge --manifest images_manifest.jsonl \
    --checklist benchmark/checklist.json --out results/judge \
    --workers 64 --api-key-file .secrets/glm_keys.txt --include-mechanism

python -m offline_eval score     --judge results/judge --checklist benchmark/checklist.json --out results/scores
python -m offline_eval filter    --judge results/judge --checklist benchmark/checklist.json \
    --out results/filter --report results/filter/filtered_scenes.md
python -m offline_eval aggregate --judge results/judge --checklist benchmark/checklist.json \
    --out results/aggregate --bootstrap 5000 --permutations 10000 \
    --groups pilot240 lsda301 --report results/aggregate/aggregate_summary.md
python tools/report_main.py --judge results/judge --checklist benchmark/checklist.json \
    --out results/aggregate
```

Production judge command (multi-host merged manifest, real API spend):

```bash
python -m offline_eval judge --manifest _scratch_judge/merged/manifest_merged.jsonl \
    --checklist benchmark/checklist.json --out _scratch_judge/local_judge_main \
    --workers 48 --rate-limit 40 --max-tokens 1024 --reasoning-effort low \
    --api-key-file .secrets/glm_keys.txt --retry-missing --include-mechanism
```

Zero-cost rehearsal against an existing cache (no API keys needed, never calls
the API; a slot absent from the cache is reported as `CACHE_ONLY_MISS`):

```bash
python -m offline_eval judge --manifest _scratch_judge/merged/manifest_merged.jsonl \
    --checklist benchmark/checklist.json --out _scratch_judge/rehearsal/judge \
    --cache-only --cache-dir _scratch_judge/local_judge_main \
    --workers 48 --max-tokens 1024 --reasoning-effort low --include-mechanism
```

`judge --dry-run` resolves the manifest and writes only `judge_plan.json`,
`manifest_used.jsonl` and `missing.jsonl` (no API calls, no cache entries).
`--mock` (`--mock-profile mixed|satisfied|unresolved|absent`) judges with a
deterministic synthetic observer and costs nothing.

`score`, `filter`, `aggregate` also accept the Appendix A flags
(`--judge --checklist --out`, `filter`: `--report`; `aggregate`:
`--bootstrap --groups --corrections --final-scene-set`); extras are listed in
`--help`.

## 2. Frozen inputs

### 2.1 Checklist container

The [benchmark export](../benchmark/README.md) contains the matched 537 scenes. The internal 541-scene parent checklist used to build it has SHA-256:

```
1bffe8982efda2ae885dda4cd89500634caff5ef2cf5801758d3f6ac4d4a0625
```

6790 items (cultural_feature 3478, presence 2443, relation 869), 541 scenes.
The loader is `offline_eval.checklist.load_checklist(path)`; an optional
integration test validates the real file when it is present.

Container: `{"meta": {...}, "items": [item, ...]}`.

Per-item fields consumed by this package (extra fields are ignored and kept in
`item.raw`):

| field | meaning |
|---|---|
| `item_id` | unique id, e.g. `P0001/Kakiemon/color/0`; prefix is `P_id` |
| `p_id` | scene id (`P0001`) |
| `scene_id` | dataset scene key (`scene_p0143`) |
| `entity_id` | entity slug; `""` for relation items |
| `entity_ids` | participant entity ids (relation items: all participants) |
| `kind` | `cultural_feature` \| `presence` \| `relation` |
| `dimension` | `color`, `material`, `shape`, `components`, `pattern`, `texture`, `relation`, ... |
| `feature_id` | segment id for CFF (e.g. `Kakiemon__S1`), relation id, or `X__presence` |
| `source_ids` | provenance only (never sent to the observer) |
| `required_by_task` | `false` items are excluded by default |
| `visual_requirement` | evaluator-side requirement text (never sent) |
| `neutral_locator` | sent to observer |
| `observation_questions` | sent to observer |
| `depends_on` | CFF: entity presence item id(s); relation: participant presence item ids |
| `accepted_visual_variants` | canonical attribute terms; `["present"]` for presence/relation |
| `variant_mode` | `any_of` (any variant matching satisfies) or `all_of` (all must match). Frozen v1 uses `any_of` for every item |
| `scoring_rule`, `visibility_policy` | documentation only |
| `status` | `frozen_v1` for the run |
| `group` | optional lane (`pilot240` / `lsda301`), used by group tables |

The judge cache key pins the **raw file bytes** sha256
(`checklist.source_sha256`) so a reformatted checklist invalidates the cache;
`items_sha256` (canonical item JSON) is the fallback for in-memory payloads.

### 2.2 `images_manifest.jsonl`

One JSON object per line. One **selected** row per `(P_id, arm)` is required
for the main table; `draft` / `repair` rows supply the mechanism table.

| field | meaning |
|---|---|
| `P_id` or `p_id` | scene id (either casing accepted) |
| `scene_id` | dataset scene key (optional) |
| `arm` | canonical arm: `baseline`, `full`, `full_select`, `generic_rewrite`, `culture_trip`, `lsda_gca`, `sld_adapter` |
| `variant` | pipeline variant, e.g. `x0`, `candidate_a`, `rewritten`, `draft`, `repair` |
| `role` | `selected` \| `draft` \| `repair` \| `""` (empty = infer from variant) |
| `path` | absolute image path (recommended) |
| `sha256` (or `sha`) | image bytes sha256; computed from `path` when absent |
| `size` | e.g. `1024x1024` (informational) |
| `seed` | generation seed (informational) |
| `status` | usable: `ok`/`success`/`generated`/...; failed rows are skipped |
| `group` | `pilot240` / `lsda301` (fallback: checklist scene group, then id-map CSV) |
| `host` | `main` (default) or `shuyou`; provenance only — **never** used to split the main table |

Selection precedence for `(P_id, arm)`: an explicit `role: "selected"` row;
then an explicit `--selection` override (variant name or sha prefix); then a
single usable row; then per-arm fallbacks (`x0`-style arms prefer `draft`,
`generic_rewrite` prefers `repair`). `lsda_gca` and `full_select` require an
explicit selected row; otherwise the pair is recorded as
`selection_missing` in `missing.jsonl` instead of being fabricated.

Pairing is always by `(P_id, arm, variant/role)`. Rows may come from different
hosts (`main` / `shuyou`); aggregation must not assume one host.

### 2.3 Multi-host merged manifest

The A100 (`host: "main"`) and BW-DCU (`host: "bw1"/"bw2"/"bw3"`) runs publish
per-host manifest files; merge them **per scene** before judging:

```bash
python ccfa-workfiles/experiment-design/gcag-oral-study/main-exp/executor/merge_hosts.py \
    --main-manifest _scratch_judge/local_manifest_all.jsonl \
    --bw-manifest _scratch_judge/bw_manifest_local.jsonl \
    --out _scratch_judge/merged
# writes manifest_merged.jsonl, scene_host_map.csv, merge_report.md
```

`merge_hosts.py` keeps one host per scene when possible (A100 if it covers all
six core arms, otherwise a single BW host), and marks scenes mixed only when
unavoidable. Use `manifest_merged.jsonl` (local image paths) as `--manifest`;
rows may carry `role: "variant"` for draft/repair, which is inferred from the
variant name. Each `(P_id, arm, variant, role)` is prepared once, and identical
image bytes share judge-cache entries across hosts (and across arms).

## 3. Judge protocol (k=1, deviation D15)

- Observer: GLM-5.3-flash, `https://open.bigmodel.cn/api/paas/v4/chat/completions`,
  temperature `0`, fixed `max_tokens=1024`, `reasoning_effort="low"`, image sent
  as 1024-px PNG (display condition `png1024`), JSON reply parsed for the
  observer schema. GLM-5.3-flash always thinks (cannot disable); without the low
  effort budget some slots spent the whole token budget on reasoning
  (`finish_reason=length`, empty content → `BAD_OUTPUT`). HF-20261113-05.
- **One API call per observation slot** `(unique image bytes, item_id)`; there
  is no repeat sampling. `--repeats` must be `1` and is rejected otherwise.
- Identical image bytes are shared across arms/methods and judged **once**;
  the result is reused from the on-disk cache.
- The observer sees only `neutral_locator`, `observation_questions` and the
  image (never `visual_requirement`, variants, `scoring_rule`, or `source_ids`).
- API keys: `GENLSDA_VLM_KEY` (single) or `--api-key-file` (one key per line,
  rotated round-robin). Keys are never printed or logged; only masked ids may
  appear in debug fields.
- 429/401/403 rotate to the next key; 5xx/timeouts use exponential backoff
  (base 1 s, cap 30 s, at most 3 retries) and end as `status: "missing"`.
  A process-wide token-bucket rate limit applies (default 8 req/s).
- If a presence item is explicitly absent, downstream CFF/relation slots for
  that entity/participants may be skipped; each skip is recorded in
  `skipped.jsonl`, and `score` resolves it as not satisfied
  (`entity_absent` / `participant_absent`).
- `--cache-only [--cache-dir <judge-dir>]`: never calls the API and does not
  require API keys. Cache hits are returned exactly like a normal run; a slot
  with no cached entry is reported as `status: "missing"` with
  `error_code: "CACHE_ONLY_MISS"`, is **not** written to the cache, and cannot
  be retried by `--retry-missing`. Use it to validate a merged manifest against
  an existing cache at zero API cost. `--cache-dir` points at an existing judge
  directory whose `entries/` are read (default: `--out`); the `--cache-dir`
  directory itself is only read, while the returned hits and image summaries
  are exposed under `--out/entries/` and `--out/images/` so `filter`,
  `aggregate` and `score --judge <out>` work on the rehearsal output directly.

### Cache key

```
cache_key = sha256( image_sha256 + "|" + checklist_sha + "|" + observer_config_sha
                   + "|" + display_condition + "|" + item_id )
```

- `image_sha256`: sha256 of the exact image bytes sent (after optional resize).
- `checklist_sha`: raw checklist file sha256 (`source_sha256`); fallback canonical
  items sha for in-memory payloads.
- `observer_config_sha`: sha256 of canonical JSON of `ObserverConfig`
  (model, endpoint, temperature, max_tokens, reasoning_effort, prompt_version,
  display_condition, image_format, image_max_side, k, cache_key_version).
- `display_condition`: `png1024`.
- No repeat index (k=1). Changing any config field (model, prompt version,
  max_tokens, display condition, ...) invalidates the cache automatically.

## 4. Judge output layout

```
<judge>/
  judge_config.json          # frozen config + hashes + flags
  entries/<cache_key>.json   # one file per judged observation slot
  images/<sha256[:32]>.json  # per-image summary (item count, status)
  manifest_used.jsonl        # rows actually judged (role selected/draft/repair)
  missing.jsonl              # execution-missing / image / selection records
  skipped.jsonl              # downstream slots skipped because a presence was absent
  judge_summary.json         # counts, timing, hashes
  (dry-run only) judge_plan.json   # planned slots; no entries/ or images/
```

Entry fields (`entries/<cache_key>.json`):

```
key, p_id, item_id, scene_id, arm, image_sha, display_condition,
observer_config_sha, checklist_sha, prompt_sha256, raw, parsed, status,
model_returned, ts, attempts, mock, error_code, error, eval, cached
```

- `status`: `ok` (parsed reply), `unresolved` (unparsable reply), `missing`
  (network/backoff exhausted; `error_code` explains).
- `parsed`: the observer JSON exactly as parsed (may be null on bad output).
- `eval`: deterministic scoring of this slot at judge time
  `{verdict, reason, normalized, matched_variant, instance_state, visibility, skipped_call}`;
  verdict is `satisfied` / `not_satisfied` / `unresolved`.
- `arm` records the arm that issued the first call for shared image bytes.
  Read the arm set from `manifest_used.jsonl` / `images`, not from entries.

`missing.jsonl` rows: `{p_id, arm, scene_id, item_id, status: "missing",
error_code, error}`; manifest selection problems use `error_code:
"selection_missing"` with the original error text.

## 5. Scoring semantics (plan §4.2/§4.3)

- `absent` instance state → feature not satisfied (0), denominator kept.
- `uncertain` / `multiple_candidates` / visibility `low` → unresolved.
- Execution-missing is reported separately from not-satisfied.
- CFF-L treats unresolved as 0; CFF-U treats unresolved as 1 (bounds). CFF is
  `100 × mean_scene(mean_entity(satisfied / F_ie))` (scene-equal entity
  weighting). SRF is the scene-internal mean over required presence+relation
  slots. Complete Entity = all `F_ie` features of an entity satisfied.
- Presence propagation: an explicitly absent entity forces its CFF items to
  not-satisfied (`entity_absent`); an unresolved presence forces
  `dependency_unresolved`; a relation with any explicitly absent participant is
  not-satisfied (`participant_absent`).
- `complete_case` policy excludes missing slots from denominators;
  `all_scene` counts them as unresolved for the CFF-U/SRF-U bounds.

## 6. Selector-consistency filter (plan §4.6)

`filter` compares CFF-L of GCAG (`lsda_gca`) against FULL (`full`) on the same
scene and image role `selected`. Outputs:

| file | contents |
|---|---|
| `selector_consistency.json` | per-scene rows: `P_id, group, status, error_code, delta, delta_pp, cff_full(_pp), cff_gcag(_pp), cff_*_l/u, n_entities, per_entity, failed_dimensions, image_shas, coverage` + summary |
| `filtered_scenes.md` | human-readable table |
| `deleted_scenes_table.tex` | LaTeX table of scenes deleted by P0 |
| `final_scene_set_v1.json` | P0 scene set: `{version:"v1", scenes:[...], deleted:[{P_id, group, delta_pp, reason, decision}], needs_review:[...]}` |
| `strict_scene_set_v1.json` | User-required strict variant: `{version:"strict_v1", source:"user_strict_rule_full_gt_gcag", scenes:[...]}` keeping only scenes with paired CFF-L(GCAG) ≥ CFF-L(FULL); every Δ < 0 scene (and every unpaired scene) is excluded |
| `final_scene_set_v2.json` | P1 (only with `--corrections`): `{version:"v2", parent_version:"v1", scenes, restored, confirmed_deleted, held_deleted, meta}` |
| `corrections_applied.json` | applied P1 decisions and unknown ids |

Statuses: `keep`, `temp_delete` (Δ = CFF-L(GCAG) − CFF-L(FULL) < 0),
`needs_review` (execution missing or unresolved-heavy) and `unpaired`.
Execution-missing scenes are **never** auto-deleted. Only P0 temp-deletes are
revisited by P1; a correction cannot silently delete a scene that P0 kept.

`strict_scene_set_v1.json` is a **separate, user-requested** quality view that
applies the P0 rule maximally (drop all scenes with CFF_GCAG < CFF_FULL;
unpaired scenes are dropped because the rule cannot be verified). It never
replaces or modifies `final_scene_set_v1/v2`; pass it to
`aggregate --final-scene-set results/filter/strict_scene_set_v1.json`.

`corrections.json` format accepted by `--corrections` (any of these shapes):

```json
{"scenes": {"P0001": {"decision": "restore"}, "P0002": {"decision": "confirm_delete"},
                          "P0003": {"corrected_delta_pp": 1.5}}}
```
```json
{"scenes": [{"P_id": "P0001", "decision": "restore"}]}
```
```json
{"P0001": {"decision": "keep_deleted"}}
```

`decision` ∈ `restore` (Δ* ≥ 0 → back into the analysis set),
`confirm_delete` (Δ* < 0 → stays deleted) or `keep_deleted` (still unresolved);
alternatively `corrected_delta_pp` (percentage points) decides the same way.

## 7. Aggregation outputs

`aggregate` writes under `<out>/`:

`main_table.csv`, `main_table.tex`, `main_table.json`,
`main_table_all_scenes.csv/.tex/.json` (unfiltered descriptive table),
`group_tables.csv/.tex`, `contrasts.csv`, `contrasts_all_scenes.csv`,
`contrasts.tex`, `mechanism_scenes.csv`, `mechanism_table.csv/.tex`,
`filter_table.csv/.tex`, `scene_scores.csv`, `cff_policy_sensitivity.csv`,
`stats.json`, `aggregate_summary.md`.

- Main table rows: arm label, CFF-L (95% CI), CFF-U, SRF-L, Complete Entity,
  Unresolved, N (scenes), missing items; CFF values shown in percentage
  points. The filtered scene set is used when available
  (`--final-scene-set`, else `final_scene_set_v2`/`v1`, else all judged
  scenes with a warning).
- Preregistered paired contrasts (scene-level permutation, 10,000 draws,
  BH-FDR over the five-family): FULL vs BASE, GCAG vs FULL,
  FULL+resample vs FULL, Generic rewrite vs FULL, Culture-TRIP vs FULL.
  Effects are paired scene means in percentage points; CFF bounds use
  `[mean_a,L − mean_b,U, mean_a,U − mean_b,L]`.
- Scene-cluster bootstrap: 5,000 resamples for 95% CIs, deterministic seed
  `20261113` unless `--seed` is given.
- Mechanism table (repair-generated subset only, scenes with both `draft` and
  `repair` judged): raw repair gain (repair − draft), final selection gain
  (selected − repair), total gain, target recovery rate, source-entity
  degradation rate, passed-requirement retention, restoration/degradation
  counts.
- Group tables use the scene `group` (`pilot240`, `lsda301`) when present.
- Report-script compatibility (G5'/G6 in `main-exp/executor/`): each arm in
  `main_table.json` / `main_table_all_scenes.json` also carries
  `complete_entity` (= `complete_l`) and `unresolved` (= `unresolved_rate`);
  `contrasts.csv` also carries `delta_pp`, `ci_low`, `ci_high`, `p_adj` and
  `decision` next to the canonical columns. G5'/G6 read a collected-results
  layout of `filter_v1/`, `main_filtered/` and `main_unfiltered/`; copy the
  aggregate/filter artifacts there when preparing the report bundle.

## 8. Package layout and tests

```
offline_eval/
  config.py        frozen observer config + prompt + arms + contrasts
  checklist.py     checklist loader / scene index / hashes
  normalize.py     bilingual attribute normalization, any_of / all_of matching
  score.py         deterministic per-slot verdicts, propagation, CFF/SRF
  observer.py      API client, key rotation, rate limit, backoff, mock, run_judge
  cache.py         on-disk judge cache (one JSON per slot)
  manifest.py      images_manifest loader and selected-row resolution
  results.py       read-side loader, scene/mechanism scoring helpers
  filter.py        selector-consistency P0/P1
  aggregate.py     tables, bootstrap CIs, paired permutation + BH-FDR, mechanism
  reporting.py     CSV/Markdown/LaTeX formatting
  cli.py           python -m offline_eval judge|score|filter|aggregate
  independence.py  D6 no-lsda_gca-import checker
  tools/report_main.py  thin main-table reporter
```

Tests use synthetic PNGs and a deterministic mock observer.

```bash
python -m unittest discover -s offline_eval/tests -v
python -m offline_eval.independence
```

## 9. Deviations / versions frozen in this interface

- **D15**: k=1, one observer call per slot (no repeats, no majority vote).
- Display conditioning: exact PNG ≤1024 px keeps its bytes; other formats are
  converted to RGB PNG and resized so the longest side is 1024 px.
- Prompt version `offline-observer-v1`; scoring version `offline-score-v1`;
  cache-key version `k1-v1`; protocol `gcag-offline-v1-k1`.
- No `lsda_gca` imports in scoring/normalization/filter/aggregation code.
