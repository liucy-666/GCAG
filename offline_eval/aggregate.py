"""Aggregation: main table, group tables, mechanism table, statistics.

Reads the per-slot judge cache produced by ``observer.run_judge`` and the frozen
checklist, then writes the analysis tables required by the main experiment plan
(§1 main table, §3.3/§3.5, §4.6 filter summary, §8 statistics).

All statistics are computed with the standard library:
* scene-cluster bootstrap (default 5,000 resamples) for 95% CIs,
* paired scene-level permutation tests (default 10,000) for the five
  preregistered contrasts,
* Benjamini-Hochberg FDR across that five-test family,
* CFF-L / CFF-U bounds ``[L_a - U_b, U_a - L_b]``.

Everything is deterministic given ``--seed`` (default 20261113).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import PROTOCOL
from .checklist import CFF, Checklist, ChecklistItem, SceneIndex
from .config import (
    ARMS,
    ARM_LABELS,
    DEFAULT_BOOTSTRAP,
    DEFAULT_GROUPS,
    DEFAULT_PERMUTATIONS,
    DEFAULT_SEED,
    PREREGISTERED_CONTRASTS,
)
from .filter import FilterError, apply_corrections, load_corrections, load_scene_set
from .jsonio import ensure_dir, read_json, utc_now_iso, write_json_atomic, write_text_atomic
from .reporting import fmt, fmt_pp, latex_escape, latex_table, markdown_table, pct_bound, write_lines
from .results import (
    JudgeResults,
    ResultsError,
    group_for,
    load_id_map,
    paired_scenes,
    scene_mechanics,
    score_scene_arm,
)
from .score import (
    NOT_SATISFIED,
    POLICY_ALL_SCENE,
    POLICY_COMPLETE_CASE,
    SATISFIED,
    UNRESOLVED,
    RequirementTransitions,
    SceneScore,
    compare_requirements,
)

AGGREGATE_VERSION = "gcag-aggregate-v1"


class AggregateError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# statistics helpers
# ---------------------------------------------------------------------------


def _mean(values: Iterable[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def _clean(values: Iterable[float | None]) -> list[float]:
    return [float(value) for value in values if value is not None]


def bootstrap_ci(
    values: Sequence[float],
    n_bootstrap: int,
    rng: Any,
    *,
    low: float = 0.025,
    high: float = 0.975,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI for the mean of ``values`` (scene-cluster)."""
    n = len(values)
    if n == 0 or n_bootstrap <= 0:
        return (None, None)
    means: list[float] = []
    for _ in range(int(n_bootstrap)):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo_index = max(0, int(math.floor(low * len(means))) - 1)
    hi_index = min(len(means) - 1, int(math.ceil(high * len(means))) - 1)
    if hi_index < lo_index:
        lo_index, hi_index = hi_index, lo_index
    return (means[lo_index], means[hi_index])


def permutation_test_p(
    diffs: Sequence[float],
    n_permutations: int,
    rng: Any,
) -> float | None:
    """Two-sided paired scene-level sign-flip permutation test on mean diff."""
    n = len(diffs)
    if n == 0 or n_permutations <= 0:
        return None
    observed = sum(diffs) / n
    if abs(observed) < 1e-18:
        return 1.0
    count = 0
    for _ in range(int(n_permutations)):
        total = 0.0
        for value in diffs:
            total += value if rng.random() < 0.5 else -value
        permuted = total / n
        if abs(permuted) >= abs(observed) - 1e-18:
            count += 1
    return (count + 1.0) / (n_permutations + 1.0)


def bh_fdr(pvalues: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg adjusted p-values (q-values), same order as input."""
    indexed = [(index, float(value)) for index, value in enumerate(pvalues) if value is not None]
    m = len(indexed)
    if not m:
        return [None] * len(pvalues)
    indexed.sort(key=lambda item: item[1])
    adjusted: list[float | None] = [None] * len(pvalues)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        index, value = indexed[rank]
        q = min(1.0, value * m / (rank + 1))
        running = min(running, q)
        adjusted[index] = running
    return adjusted


# ---------------------------------------------------------------------------
# arm metrics
# ---------------------------------------------------------------------------


@dataclass
class ArmMetrics:
    arm: str
    label: str
    n_scenes: int = 0
    n_missing_items: int = 0
    cff_l: float | None = None
    cff_u: float | None = None
    srf_l: float | None = None
    srf_u: float | None = None
    complete_l: float | None = None
    complete_u: float | None = None
    unresolved_rate: float | None = None
    n_unresolved_items: int = 0
    cff_l_ci: tuple[float | None, float | None] = (None, None)
    cff_u_ci: tuple[float | None, float | None] = (None, None)
    srf_l_ci: tuple[float | None, float | None] = (None, None)
    complete_l_ci: tuple[float | None, float | None] = (None, None)
    cff_all_scene_l: float | None = None
    cff_all_scene_u: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "label": self.label,
            "n_scenes": self.n_scenes,
            "n_missing_items": self.n_missing_items,
            "cff_l": self.cff_l,
            "cff_u": self.cff_u,
            "cff_l_ci": list(self.cff_l_ci),
            "cff_u_ci": list(self.cff_u_ci),
            "srf_l": self.srf_l,
            "srf_u": self.srf_u,
            "srf_l_ci": list(self.srf_l_ci),
            "complete_l": self.complete_l,
            "complete_u": self.complete_u,
            "complete_l_ci": list(self.complete_l_ci),
            "unresolved_rate": self.unresolved_rate,
            "n_unresolved_items": self.n_unresolved_items,
            "cff_all_scene_l": self.cff_all_scene_l,
            "cff_all_scene_u": self.cff_all_scene_u,
        }


def compute_arm_metrics(
    scores: Mapping[str, SceneScore],
    arm: str,
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    rng: Any = None,
    label: str | None = None,
    policy_scores: Mapping[str, SceneScore] | None = None,
) -> ArmMetrics:
    """Aggregate per-scene scores for one arm (scene-equal weighting)."""
    metrics = ArmMetrics(arm=arm, label=label or ARM_LABELS.get(arm, arm))
    scenes = [scores[p_id] for p_id in sorted(scores)]
    metrics.n_scenes = len(scenes)
    metrics.n_missing_items = sum(scene.n_missing for scene in scenes)
    metrics.n_unresolved_items = sum(scene.n_unresolved for scene in scenes)
    metrics.cff_l = _mean(scene.cff_l for scene in scenes)
    metrics.cff_u = _mean(scene.cff_u for scene in scenes)
    metrics.srf_l = _mean(scene.srf_l for scene in scenes)
    metrics.srf_u = _mean(scene.srf_u for scene in scenes)
    metrics.complete_l = _mean(scene.complete_l for scene in scenes)
    metrics.complete_u = _mean(scene.complete_u for scene in scenes)
    metrics.unresolved_rate = _mean(scene.unresolved_rate for scene in scenes)
    if policy_scores is not None:
        all_scores = [policy_scores[p_id] for p_id in sorted(policy_scores)]
        metrics.cff_all_scene_l = _mean(scene.cff_l for scene in all_scores)
        metrics.cff_all_scene_u = _mean(scene.cff_u for scene in all_scores)
    if rng is not None and n_bootstrap > 0 and scenes:
        cff_l_values = _clean(scene.cff_l for scene in scenes)
        cff_u_values = _clean(scene.cff_u for scene in scenes)
        srf_l_values = _clean(scene.srf_l for scene in scenes)
        complete_values = _clean(scene.complete_l for scene in scenes)
        metrics.cff_l_ci = bootstrap_ci(cff_l_values, n_bootstrap, rng)
        metrics.cff_u_ci = bootstrap_ci(cff_u_values, n_bootstrap, rng)
        metrics.srf_l_ci = bootstrap_ci(srf_l_values, n_bootstrap, rng)
        metrics.complete_l_ci = bootstrap_ci(complete_values, n_bootstrap, rng)
    return metrics


# ---------------------------------------------------------------------------
# contrast statistics
# ---------------------------------------------------------------------------


@dataclass
class ContrastResult:
    contrast: str
    arm_a: str
    arm_b: str
    n_pairs: int = 0
    effect: float | None = None
    effect_ci: tuple[float | None, float | None] = (None, None)
    p_value: float | None = None
    q_value: float | None = None
    bound_low: float | None = None
    bound_high: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "contrast": self.contrast,
            "arm_a": self.arm_a,
            "arm_b": self.arm_b,
            "n_pairs": self.n_pairs,
            "effect": self.effect,
            "effect_pp": None if self.effect is None else 100.0 * self.effect,
            "effect_ci": list(self.effect_ci),
            "effect_ci_pp": [
                None if value is None else 100.0 * value for value in self.effect_ci
            ],
            "p_value": self.p_value,
            "q_value": self.q_value,
            "cff_bound": [self.bound_low, self.bound_high],
            "cff_bound_pp": [
                None if value is None else 100.0 * value
                for value in (self.bound_low, self.bound_high)
            ],
        }


def compute_contrast(
    scores_by_arm: Mapping[str, Mapping[str, SceneScore]],
    arm_a: str,
    arm_b: str,
    *,
    label: str,
    n_bootstrap: int,
    n_permutations: int,
    rng: Any,
) -> ContrastResult:
    result = ContrastResult(contrast=label or f"{arm_a} vs {arm_b}", arm_a=arm_a, arm_b=arm_b)
    a_scores = scores_by_arm.get(arm_a, {})
    b_scores = scores_by_arm.get(arm_b, {})
    paired = [p_id for p_id in sorted(set(a_scores) & set(b_scores))]
    diffs: list[float] = []
    a_l_values: list[float] = []
    a_u_values: list[float] = []
    b_l_values: list[float] = []
    b_u_values: list[float] = []
    for p_id in paired:
        a_score = a_scores[p_id]
        b_score = b_scores[p_id]
        if a_score.cff_l is None or b_score.cff_l is None:
            continue
        diffs.append(a_score.cff_l - b_score.cff_l)
        a_l_values.append(a_score.cff_l)
        a_u_values.append(a_score.cff_u if a_score.cff_u is not None else a_score.cff_l)
        b_l_values.append(b_score.cff_l)
        b_u_values.append(b_score.cff_u if b_score.cff_u is not None else b_score.cff_l)
    result.n_pairs = len(diffs)
    result.effect = _mean(diffs)
    result.p_value = permutation_test_p(diffs, n_permutations, rng)
    result.effect_ci = bootstrap_ci(diffs, n_bootstrap, rng)
    if a_l_values and b_u_values:
        mean_a_l = _mean(a_l_values)
        mean_a_u = _mean(a_u_values)
        mean_b_l = _mean(b_l_values)
        mean_b_u = _mean(b_u_values)
        if None not in (mean_a_l, mean_a_u, mean_b_l, mean_b_u):
            result.bound_low = mean_a_l - mean_b_u
            result.bound_high = mean_a_u - mean_b_l
    return result


def compute_contrasts(
    scores_by_arm: Mapping[str, Mapping[str, SceneScore]],
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    rng: Any,
    contrasts: Sequence[tuple[str, str, str]] = PREREGISTERED_CONTRASTS,
) -> list[ContrastResult]:
    results = [
        compute_contrast(
            scores_by_arm,
            arm_a,
            arm_b,
            label=label,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            rng=rng,
        )
        for arm_a, arm_b, label in contrasts
    ]
    q_values = bh_fdr([result.p_value for result in results])
    for result, q_value in zip(results, q_values):
        result.q_value = q_value
    return results


# ---------------------------------------------------------------------------
# loading helpers
# ---------------------------------------------------------------------------


def _score_arm(
    results: JudgeResults,
    checklist: Checklist,
    arm: str,
    scenes: Sequence[str],
    *,
    role: str,
    policy: str,
) -> dict[str, SceneScore]:
    out: dict[str, SceneScore] = {}
    for p_id in scenes:
        scored = score_scene_arm(results, checklist, p_id, arm, role=role, policy=policy)
        if scored is not None:
            out[p_id] = scored[0]
    return out


def _find_scene_set(out_dir: Path, judge_dir: Path, explicit: str | Path | None) -> tuple[dict[str, Any] | None, Path | None]:
    if explicit:
        path = Path(explicit)
        return load_scene_set(path), path
    candidates: list[Path] = []
    for version in (2, 1):
        candidates.append(out_dir / f"final_scene_set_v{version}.json")
    for version in (2, 1):
        candidates.append(judge_dir / f"final_scene_set_v{version}.json")
    for version in (2, 1):
        candidates.append(judge_dir.parent / "results" / f"final_scene_set_v{version}.json")
    for candidate in candidates:
        if candidate.exists():
            try:
                return load_scene_set(candidate), candidate
            except FilterError:
                continue
    return None, None


def _corrections_scene_set(
    scene_set: dict[str, Any],
    corrections: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply P1 corrections to a v1 scene set (used when aggregate gets --corrections)."""
    deleted = list(scene_set.get("deleted") or [])
    temp_rows = [dict(row) for row in deleted]
    for row in temp_rows:
        row.setdefault("P_id", row.get("P_id") or row.get("p_id"))
        row.setdefault("group", row.get("group", ""))
        row.setdefault("delta_pp", row.get("delta_pp"))
    _, _, restored, confirmed, held = apply_corrections(temp_rows, corrections)
    restored_ids = {str(row["P_id"]) for row in restored}
    base = [str(p).upper() for p in scene_set.get("scenes") or []]
    deleted_ids = {str(row.get("P_id") or "").upper() for row in temp_rows}
    # Re-add restored scenes in checklist order is not known here; append restored ids.
    restored_scene_ids = {str(row["P_id"]) for row in restored}
    scenes = list(base)
    for p_id in sorted(restored_scene_ids):
        if p_id not in scenes:
            scenes.append(p_id)
    kept_deleted = [
        row for row in temp_rows if str(row.get("P_id") or "").upper() not in restored_ids
    ]
    payload = {
        **scene_set,
        "version": "v2-aggregate",
        "source": "aggregate_p1",
        "parent_version": scene_set.get("version", "v1"),
        "scenes": scenes,
        "deleted": kept_deleted,
        "restored": restored,
        "confirmed_deleted": confirmed,
        "held_deleted": held,
        "n_scenes": len(scenes),
        "n_deleted": len(kept_deleted),
        "n_restored": len(restored),
        "created_at": utc_now_iso(),
    }
    return payload, restored


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------


def write_csv(path: str | Path, headers: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(headers))
        for row in rows:
            values = []
            for header in headers:
                value = row.get(header, "")
                if isinstance(value, float):
                    values.append(f"{value:.10g}")
                else:
                    values.append(value if value is not None else "")
            writer.writerow(values)
    return target


# ---------------------------------------------------------------------------
# mechanism table
# ---------------------------------------------------------------------------


def build_mechanism(
    results: JudgeResults,
    checklist: Checklist,
    scenes: Sequence[str],
    *,
    id_map: Mapping[str, str] | None = None,
    policy: str = POLICY_COMPLETE_CASE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p_id in scenes:
        mech = scene_mechanics(results, checklist, p_id, policy=policy)
        if mech is None:
            continue
        full = mech.get("full")
        selected = mech.get("selected")
        draft = mech.get("draft")
        repair = mech.get("repair")
        # The mechanism table is defined on repair-generated scenes only: it
        # needs the GCAG draft and repair images (§4.3).  Scenes without them
        # contribute no mechanism row (and are listed as missing images in the
        # judge summary instead of being silently averaged as zero gain).
        if draft is None or repair is None:
            continue
        row: dict[str, Any] = {
            "P_id": p_id,
            "group": group_for(p_id, checklist, id_map),
            "cff_full_pp": _pp(full.cff_l if full else None),
            "cff_draft_pp": _pp(draft.cff_l if draft else None),
            "cff_repair_pp": _pp(repair.cff_l if repair else None),
            "cff_selected_pp": _pp(selected.cff_l if selected else None),
            "raw_repair_gain_pp": _diff_pp(repair, draft),
            "final_selection_gain_pp": _diff_pp(selected, repair),
            "total_gain_pp": _diff_pp(selected, full),
            "target_recovery_rate": None,
            "source_degradation_rate": None,
            "passed_requirement_retention": None,
            "restored_count": None,
            "degraded_count": None,
            "n_requirements": None,
        }
        effective = mech.get("effective") or {}
        if "full" in effective and "selected" in effective and selected is not None:
            scene = checklist.scene(p_id)
            cff_ids = [
                item_id
                for item_id in scene.item_ids
                if getattr(checklist.by_id[item_id], "kind", "") == CFF
            ]
            transitions = compare_requirements(
                scene, effective["full"], effective["selected"], item_filter=cff_ids
            )
            row.update(_transition_rates(transitions))
            row["n_requirements"] = transitions.n_items
        rows.append(row)

    summary = {
        "n_scenes": len(rows),
        "n_repair_scenes": sum(
            1 for row in rows if row["cff_draft_pp"] is not None and row["cff_repair_pp"] is not None
        ),
        "mean_cff_full_pp": _mean(row["cff_full_pp"] for row in rows),
        "mean_cff_draft_pp": _mean(row["cff_draft_pp"] for row in rows),
        "mean_cff_repair_pp": _mean(row["cff_repair_pp"] for row in rows),
        "mean_cff_selected_pp": _mean(row["cff_selected_pp"] for row in rows),
        "mean_raw_repair_gain_pp": _mean(row["raw_repair_gain_pp"] for row in rows),
        "mean_final_selection_gain_pp": _mean(row["final_selection_gain_pp"] for row in rows),
        "mean_total_gain_pp": _mean(row["total_gain_pp"] for row in rows),
        "target_recovery_rate": _mean(row["target_recovery_rate"] for row in rows),
        "source_degradation_rate": _mean(row["source_degradation_rate"] for row in rows),
        "passed_requirement_retention": _mean(row["passed_requirement_retention"] for row in rows),
        "restored_count": sum(int(row["restored_count"] or 0) for row in rows),
        "degraded_count": sum(int(row["degraded_count"] or 0) for row in rows),
        "note": (
            "Mechanism metrics need GCAG draft/repair images and FULL x0 judged; "
            "run `judge --include-mechanism` first. Rates are CFF requirement transitions."
            if not rows
            else ""
        ),
    }
    return rows, summary


def _pp(value: float | None) -> float | None:
    return None if value is None else 100.0 * value


def _diff_pp(a: SceneScore | None, b: SceneScore | None) -> float | None:
    if a is None or b is None or a.cff_l is None or b.cff_l is None:
        return None
    return 100.0 * (a.cff_l - b.cff_l)


def _transition_rates(transitions: RequirementTransitions) -> dict[str, Any]:
    recovery_denominator = transitions.full_unsatisfied_total
    degradation_denominator = transitions.full_satisfied_total
    return {
        "target_recovery_rate": (
            transitions.recovered / recovery_denominator if recovery_denominator else None
        ),
        "source_degradation_rate": (
            transitions.degraded / degradation_denominator if degradation_denominator else None
        ),
        "passed_requirement_retention": (
            transitions.retained / transitions.full_satisfied_total
            if transitions.full_satisfied_total
            else None
        ),
        "restored_count": transitions.recovered,
        "degraded_count": transitions.degraded,
    }


# ---------------------------------------------------------------------------
# LaTeX blocks
# ---------------------------------------------------------------------------


MAIN_COLUMNS = [
    {"header": "Model", "key": "label", "align": "l"},
    {"header": "CFF-L (95\\% CI)", "key": "cff_l_display", "align": "r"},
    {"header": "CFF-U", "key": "cff_u_display", "align": "r"},
    {"header": "SRF-L", "key": "srf_l_display", "align": "r"},
    {"header": "Complete Entity", "key": "complete_display", "align": "r"},
    {"header": "Unresolved", "key": "unresolved_display", "align": "r"},
    {"header": "$N$", "key": "n_scenes", "align": "r"},
    {"header": "Miss. items", "key": "n_missing_items", "align": "r"},
]


def _main_row(metrics: ArmMetrics, *, rate_as_pct: bool = True) -> dict[str, Any]:
    def ci(values: tuple[float | None, float | None]) -> str:
        low, high = values
        if low is None or high is None:
            return fmt_pp(metrics.cff_l)
        return f"{fmt_pp(metrics.cff_l)} [{fmt_pp(low)}, {fmt_pp(high)}]"

    return {
        "arm": metrics.arm,
        "label": metrics.label,
        "cff_l": metrics.cff_l,
        "cff_u": metrics.cff_u,
        "srf_l": metrics.srf_l,
        "complete_l": metrics.complete_l,
        "cff_l_display": ci(metrics.cff_l_ci),
        "cff_u_display": fmt_pp(metrics.cff_u),
        "srf_l_display": fmt_pp(metrics.srf_l),
        "complete_display": fmt_pp(metrics.complete_l),
        "unresolved_display": fmt_pp(metrics.unresolved_rate),
        "n_scenes": metrics.n_scenes,
        "n_missing_items": metrics.n_missing_items,
    }


def _latex_main(rows: Sequence[Mapping[str, Any]], *, caption: str, label: str, note: str = "") -> str:
    return latex_table(
        MAIN_COLUMNS,
        rows,
        caption=caption,
        label=label,
        colspec="lrrrrrrr",
        note=note
        or "CFF-L / CFF-U: complete-case and upper-bound cultural-feature fulfilment (\\%, scene-equal). SRF-L: scene-requirement fulfilment. Unresolved is the slot-weighted unresolved rate. 95\\% CIs from scene-cluster bootstrap.",
    )


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------


def _arm_json_payload(metrics: ArmMetrics) -> dict[str, Any]:
    """Arm metrics for JSON output, with report-script compatibility aliases.

    G5'/G6 (main-exp/executor/report_g5p.py, report_g6.py) read
    ``complete_entity`` and ``unresolved`` from main-table JSON; the canonical
    names stay ``complete_l`` / ``unresolved_rate``.
    """
    payload = metrics.to_dict()
    payload["complete_entity"] = metrics.complete_l
    payload["unresolved"] = metrics.unresolved_rate
    return payload


def run_aggregate(
    judge_dir: str | Path,
    checklist: Checklist,
    out_dir: str | Path,
    *,
    final_scene_set: str | Path | None = None,
    corrections: str | Path | None = None,
    bootstrap: int = DEFAULT_BOOTSTRAP,
    permutations: int = DEFAULT_PERMUTATIONS,
    groups: Sequence[str] = DEFAULT_GROUPS,
    seed: int = DEFAULT_SEED,
    id_map_path: str | Path | None = None,
    policy: str = POLICY_COMPLETE_CASE,
    arms: Sequence[str] | None = None,
    role: str = "selected",
    report: str | Path | None = None,
    progress: Any = None,
) -> dict[str, Any]:
    import random

    out = ensure_dir(out_dir)
    results = JudgeResults.load(judge_dir)
    id_map = load_id_map(id_map_path)
    # Cache sharing means an entry's ``arm`` field only records the arm that
    # happened to issue the first (unique-image) call, so derive the arm list
    # from the judged images instead: every selected row appears there even
    # when the underlying image bytes are shared across arms.
    available_arms = {str(arm).lower() for (_p_id, arm, _role) in results.images}
    arm_list = list(arms or [arm for arm in ARMS if arm in available_arms] or ARMS)
    rng = random.Random(int(seed))
    warnings: list[str] = []

    def note(message: str) -> None:
        warnings.append(message)
        if progress is not None:
            try:
                progress(message)
            except Exception:  # pragma: no cover - progress hooks are cosmetic
                pass

    # -- scene set ---------------------------------------------------------
    scene_set, scene_set_path = _find_scene_set(out, results.judge_dir, final_scene_set)
    n_restored = 0
    if scene_set is None:
        scenes_all = [p_id for p_id in checklist.p_ids if p_id in set(results.p_ids)]
        note("no final scene set found; using all judged scenes (unfiltered)")
        scene_set = {
            "version": "all",
            "source": "auto",
            "scenes": scenes_all,
        }
        scene_meta = {
            "version": "all",
            "source": "auto",
            "path": "",
            "n_deleted": 0,
            "n_restored": 0,
        }
        analysis_scenes = scenes_all
    else:
        if corrections:
            records = load_corrections(corrections)
            scene_set, restored = _corrections_scene_set(scene_set, records)
            n_restored = len(restored)
            scene_set_path_out = out / "scene_set_used.json"
            write_json_atomic(scene_set_path_out, scene_set)
            scene_meta = {
                "version": scene_set.get("version"),
                "source": scene_set.get("source", ""),
                "path": str(scene_set_path_out),
                "n_deleted": scene_set.get("n_deleted"),
                "n_restored": n_restored,
                "parent": str(scene_set_path) if scene_set_path else "",
            }
        else:
            scene_meta = {
                "version": scene_set.get("version"),
                "source": scene_set.get("source", ""),
                "path": str(scene_set_path) if scene_set_path else "",
                "n_deleted": len(scene_set.get("deleted") or []),
                "n_restored": len(scene_set.get("restored") or []),
            }
        analysis_scenes = []
        checklist_ids = set(checklist.p_ids)
        for p_id in scene_set.get("scenes") or []:
            upper = str(p_id).upper()
            if upper in checklist_ids:
                analysis_scenes.append(upper)
            else:
                note(f"scene {upper} from the final scene set is not in the checklist; skipped")
    judged_ids = set(results.p_ids)
    analysis_scenes = [p_id for p_id in analysis_scenes if p_id in judged_ids]
    if not analysis_scenes:
        raise AggregateError("no analysis scenes with judge entries; check --judge/--final-scene-set")
    all_scenes = [p_id for p_id in checklist.p_ids if p_id in judged_ids]

    # -- scores per arm ----------------------------------------------------
    scores: dict[str, dict[str, SceneScore]] = {}
    all_scores: dict[str, dict[str, SceneScore]] = {}
    for arm in arm_list:
        scores[arm] = _score_arm(results, checklist, arm, analysis_scenes, role=role, policy=policy)
        all_scores[arm] = _score_arm(results, checklist, arm, all_scenes, role=role, policy=policy)
    # All-scene missing-data policy sensitivity (same scenes as final set).
    scores_all_policy: dict[str, dict[str, SceneScore]] = {}
    for arm in arm_list:
        scores_all_policy[arm] = _score_arm(
            results, checklist, arm, analysis_scenes, role=role, policy=POLICY_ALL_SCENE
        )

    # -- main table --------------------------------------------------------
    main_metrics = [
        compute_arm_metrics(
            scores[arm],
            arm,
            n_bootstrap=bootstrap,
            rng=rng,
        )
        for arm in arm_list
    ]
    main_rows = [_main_row(metrics) for metrics in main_metrics]
    main_headers = [
        "arm",
        "label",
        "n_scenes",
        "n_missing_items",
        "cff_l",
        "cff_l_ci_low",
        "cff_l_ci_high",
        "cff_u",
        "cff_u_ci_low",
        "cff_u_ci_high",
        "srf_l",
        "srf_l_ci_low",
        "srf_l_ci_high",
        "srf_u",
        "complete_l",
        "complete_l_ci_low",
        "complete_l_ci_high",
        "unresolved_rate",
        "n_unresolved_items",
        "cff_all_scene_l",
        "cff_all_scene_u",
    ]
    main_csv_rows: list[dict[str, Any]] = []
    for metrics in main_metrics:
        payload = metrics.to_dict()
        payload.update(
            {
                "cff_l_ci_low": metrics.cff_l_ci[0],
                "cff_l_ci_high": metrics.cff_l_ci[1],
                "cff_u_ci_low": metrics.cff_u_ci[0],
                "cff_u_ci_high": metrics.cff_u_ci[1],
                "srf_l_ci_low": metrics.srf_l_ci[0],
                "srf_l_ci_high": metrics.srf_l_ci[1],
                "complete_l_ci_low": metrics.complete_l_ci[0],
                "complete_l_ci_high": metrics.complete_l_ci[1],
            }
        )
        main_csv_rows.append(payload)
    write_csv(out / "main_table.csv", main_headers, main_csv_rows)
    write_text_atomic(
        out / "main_table.tex",
        _latex_main(
            main_rows,
            caption="Main results: offline VLM judging (k=1), scene-equal averages.",
            label="tab:main-results",
        ),
    )
    main_payload = {
        "meta": {
            "protocol": PROTOCOL,
            "aggregate_version": AGGREGATE_VERSION,
            "created_at": utc_now_iso(),
            "judge_dir": str(results.judge_dir),
            "checklist_items_sha256": getattr(checklist, "items_sha256", ""),
            "observer_config_sha": results.config.get("observer_config_sha", ""),
            "policy": policy,
            "role": role,
            "seed": seed,
            "bootstrap": bootstrap,
            "permutations": permutations,
            "k": 1,
            "scene_set": scene_meta,
            "n_analysis_scenes": len(analysis_scenes),
            "n_judged_scenes": len(all_scenes),
            "arms": arm_list,
        },
        "arms": [_arm_json_payload(metrics) for metrics in main_metrics],
    }
    write_json_atomic(out / "main_table.json", main_payload)

    # -- all-scenes main table (unfiltered sensitivity) -------------------
    all_metrics = [
        compute_arm_metrics(all_scores[arm], arm, n_bootstrap=bootstrap, rng=rng)
        for arm in arm_list
    ]
    all_rows = [_main_row(metrics) for metrics in all_metrics]
    all_csv_rows = []
    for metrics in all_metrics:
        payload = metrics.to_dict()
        payload.update(
            {
                "cff_l_ci_low": metrics.cff_l_ci[0],
                "cff_l_ci_high": metrics.cff_l_ci[1],
                "cff_u_ci_low": metrics.cff_u_ci[0],
                "cff_u_ci_high": metrics.cff_u_ci[1],
                "srf_l_ci_low": metrics.srf_l_ci[0],
                "srf_l_ci_high": metrics.srf_l_ci[1],
                "complete_l_ci_low": metrics.complete_l_ci[0],
                "complete_l_ci_high": metrics.complete_l_ci[1],
            }
        )
        all_csv_rows.append(payload)
    write_csv(out / "main_table_all_scenes.csv", main_headers, all_csv_rows)
    write_text_atomic(
        out / "main_table_all_scenes.tex",
        _latex_main(
            all_rows,
            caption="Sensitivity: all judged scenes (selector-consistency filter not applied).",
            label="tab:main-results-all-scenes",
        ),
    )

    # -- missing-data policy sensitivity ----------------------------------
    sensitivity_csv_rows = []
    for arm in arm_list:
        sensitivity_csv_rows.append(
            {
                "arm": arm,
                "label": ARM_LABELS.get(arm, arm),
                "n_scenes": len(scores[arm]),
                "cff_l_complete_case": _pp(_mean(score.cff_l for score in scores[arm].values())),
                "cff_u_complete_case": _pp(_mean(score.cff_u for score in scores[arm].values())),
                "cff_l_all_scene": _pp(
                    _mean(score.cff_l for score in scores_all_policy[arm].values())
                ),
                "cff_u_all_scene": _pp(
                    _mean(score.cff_u for score in scores_all_policy[arm].values())
                ),
            }
        )
    write_csv(
        out / "cff_policy_sensitivity.csv",
        [
            "arm",
            "label",
            "n_scenes",
            "cff_l_complete_case",
            "cff_u_complete_case",
            "cff_l_all_scene",
            "cff_u_all_scene",
        ],
        sensitivity_csv_rows,
    )

    # -- group tables ------------------------------------------------------
    group_rows: list[dict[str, Any]] = []
    for group in groups:
        group_scenes = [p_id for p_id in analysis_scenes if group_for(p_id, checklist, id_map) == group]
        if not group_scenes:
            note(f"group {group!r} has no analysis scenes")
            continue
        for arm in arm_list:
            group_scores = {p_id: scores[arm][p_id] for p_id in group_scenes if p_id in scores[arm]}
            metrics = compute_arm_metrics(
                group_scores,
                arm,
                n_bootstrap=max(200, bootstrap // 5),
                rng=rng,
            )
            row = _main_row(metrics)
            row["group"] = group
            group_rows.append(row)
    group_headers = ["group"] + [column["key"] for column in MAIN_COLUMNS]
    write_csv(out / "group_tables.csv", group_headers, group_rows)
    if group_rows:
        write_text_atomic(
            out / "group_tables.tex",
            latex_table(
                [{"header": "Group", "key": "group", "align": "l"}]
                + [dict(column) for column in MAIN_COLUMNS],
                group_rows,
                caption="Group-level results (pilot240 / lsda301).",
                label="tab:group-results",
                colspec="llrrrrrrr",
            ),
        )
    # Also record scenes whose group is outside the requested groups.
    other = sorted(
        {
            group_for(p_id, checklist, id_map)
            for p_id in analysis_scenes
            if group_for(p_id, checklist, id_map) not in set(groups)
        }
    )
    if other:
        note(f"scenes with group(s) outside --groups: {other}")

    # -- preregistered contrasts ------------------------------------------
    contrasts = compute_contrasts(
        scores,
        n_bootstrap=bootstrap,
        n_permutations=permutations,
        rng=rng,
    )
    contrasts_all = compute_contrasts(
        all_scores,
        n_bootstrap=bootstrap,
        n_permutations=permutations,
        rng=rng,
    )
    contrast_headers = [
        "contrast",
        "arm_a",
        "arm_b",
        "n_pairs",
        "effect_pp",
        "effect_ci_low_pp",
        "effect_ci_high_pp",
        "p_value",
        "q_value",
        "cff_bound_low_pp",
        "cff_bound_high_pp",
        "scene_set",
        # compatibility aliases consumed by report_g6.py
        "delta_pp",
        "ci_low",
        "ci_high",
        "p_adj",
        "decision",
    ]

    def contrast_rows(items: Sequence[ContrastResult], set_name: str) -> list[dict[str, Any]]:
        rows = []
        for result in items:
            payload = result.to_dict()
            q_value = payload["q_value"]
            decision = (
                "sig (BH q<0.05)"
                if q_value is not None and float(q_value) < 0.05
                else "n.s."
            )
            rows.append(
                {
                    "contrast": payload["contrast"],
                    "arm_a": payload["arm_a"],
                    "arm_b": payload["arm_b"],
                    "n_pairs": payload["n_pairs"],
                    "effect_pp": payload["effect_pp"],
                    "effect_ci_low_pp": payload["effect_ci_pp"][0],
                    "effect_ci_high_pp": payload["effect_ci_pp"][1],
                    "p_value": payload["p_value"],
                    "q_value": payload["q_value"],
                    "cff_bound_low_pp": payload["cff_bound_pp"][0],
                    "cff_bound_high_pp": payload["cff_bound_pp"][1],
                    "scene_set": set_name,
                    "delta_pp": payload["effect_pp"],
                    "ci_low": payload["effect_ci_pp"][0],
                    "ci_high": payload["effect_ci_pp"][1],
                    "p_adj": payload["q_value"],
                    "decision": decision,
                }
            )
        return rows

    write_csv(out / "contrasts.csv", contrast_headers, contrast_rows(contrasts, "final"))
    write_csv(
        out / "contrasts_all_scenes.csv",
        contrast_headers,
        contrast_rows(contrasts_all, "all_scenes"),
    )
    write_text_atomic(
        out / "contrasts.tex",
        latex_table(
            [
                {"header": "Contrast", "key": "contrast", "align": "l"},
                {"header": "$\\Delta$ CFF-L (pp)", "key": "effect_pp", "fmt": lambda value: fmt(value)},
                {"header": "95\\% CI", "key": "ci_display", "align": "l"},
                {"header": "$p$", "key": "p_value", "fmt": lambda value: fmt(value, 4)},
                {"header": "$q$ (BH)", "key": "q_value", "fmt": lambda value: fmt(value, 4)},
                {"header": "CFF-L/U bound (pp)", "key": "bound_display", "align": "l"},
                {"header": "$N$", "key": "n_pairs", "align": "r"},
            ],
            [
                {
                    **row,
                    "ci_display": f"[{fmt(row['effect_ci_low_pp'])}, {fmt(row['effect_ci_high_pp'])}]",
                    "bound_display": f"[{fmt(row['cff_bound_low_pp'])}, {fmt(row['cff_bound_high_pp'])}]",
                }
                for row in contrast_rows(contrasts, "final")
            ],
            caption="Preregistered paired contrasts (scene-level permutation, BH-FDR over the 5-test family).",
            label="tab:contrasts",
            colspec="lrrlllr",
            note="Effects are percentage-point differences in CFF-L (complete case); CFF-L/U bound is $[L_a-U_b,\\,U_a-L_b]$ in pp.",
        ),
    )

    # -- mechanism table ---------------------------------------------------
    mechanism_rows, mechanism_summary = build_mechanism(
        results, checklist, analysis_scenes, id_map=id_map, policy=policy
    )
    mechanism_headers = [
        "P_id",
        "group",
        "n_requirements",
        "cff_full_pp",
        "cff_draft_pp",
        "cff_repair_pp",
        "cff_selected_pp",
        "raw_repair_gain_pp",
        "final_selection_gain_pp",
        "total_gain_pp",
        "target_recovery_rate",
        "source_degradation_rate",
        "passed_requirement_retention",
        "restored_count",
        "degraded_count",
    ]
    write_csv(out / "mechanism_scenes.csv", mechanism_headers, mechanism_rows)
    summary_rows = [
        {"metric": key, "value": value} for key, value in mechanism_summary.items() if key != "note"
    ]
    write_csv(out / "mechanism_table.csv", ["metric", "value"], summary_rows)
    write_text_atomic(
        out / "mechanism_table.tex",
        latex_table(
            [
                {"header": "Mechanism metric", "key": "metric", "align": "l"},
                {"header": "Value", "key": "value_display", "align": "r"},
            ],
            [
                {
                    **row,
                    "value_display": (
                        fmt(row["value"])
                        if not isinstance(row["value"], float)
                        else fmt(row["value"], 2)
                    ),
                }
                for row in summary_rows
            ],
            caption="Mechanism summarisation (raw repair gain, final-selection gain, requirement recovery/retention).",
            label="tab:mechanism",
            colspec="lr",
            note=latex_escape(mechanism_summary.get("note", ""))
            or "CFF metrics in percentage points; rates are fractions of CFF requirement transitions.",
        ),
    )

    # -- filter summary table ---------------------------------------------
    deleted_rows = list(scene_set.get("deleted") or [])
    filter_headers = ["P_id", "group", "delta_pp", "decision", "note"]
    filter_rows = []
    for row in deleted_rows:
        filter_rows.append(
            {
                "P_id": row.get("P_id") or row.get("p_id") or "",
                "group": row.get("group", ""),
                "delta_pp": row.get("delta_pp"),
                "decision": row.get("decision", "temp_delete"),
                "note": row.get("note", ""),
            }
        )
    write_csv(out / "filter_table.csv", filter_headers, filter_rows)
    write_text_atomic(
        out / "filter_table.tex",
        latex_table(
            [
                {"header": "P\\_id", "key": "P_id"},
                {"header": "Group", "key": "group"},
                {"header": "$\\Delta$ (pp)", "key": "delta_pp", "fmt": lambda value: fmt(value)},
                {"header": "Decision", "key": "decision"},
                {"header": "Note", "key": "note"},
            ],
            filter_rows,
            caption="Selector-consistency filter: deleted scenes in the analysis scene set.",
            label="tab:filter-deleted",
            note="P0 temp-delete + P1 decisions; CFF-L (unresolved = 0).",
        ),
    )

    # -- per-scene scores for downstream use ------------------------------
    scene_rows = []
    for arm in arm_list:
        for p_id in sorted(scores[arm]):
            score = scores[arm][p_id]
            scene_rows.append(
                {
                    "P_id": p_id,
                    "arm": arm,
                    "group": group_for(p_id, checklist, id_map),
                    "n_slots": score.n_slots,
                    "n_missing": score.n_missing,
                    "n_unresolved": score.n_unresolved,
                    "unresolved_rate": score.unresolved_rate,
                    "cff_l": score.cff_l,
                    "cff_u": score.cff_u,
                    "srf_l": score.srf_l,
                    "srf_u": score.srf_u,
                    "complete_l": score.complete_l,
                    "complete_u": score.complete_u,
                }
            )
    write_csv(
        out / "scene_scores.csv",
        [
            "P_id",
            "arm",
            "group",
            "n_slots",
            "n_missing",
            "n_unresolved",
            "unresolved_rate",
            "cff_l",
            "cff_u",
            "srf_l",
            "srf_u",
            "complete_l",
            "complete_u",
        ],
        scene_rows,
    )

    # -- stats json --------------------------------------------------------
    stats_payload = {
        "meta": main_payload["meta"],
        "main_table": [_arm_json_payload(metrics) for metrics in main_metrics],
        "all_scenes": [_arm_json_payload(metrics) for metrics in all_metrics],
        "contrasts": [result.to_dict() for result in contrasts],
        "contrasts_all_scenes": [result.to_dict() for result in contrasts_all],
        "mechanism": mechanism_summary,
        "scene_set_used": scene_set,
        "corrections": str(corrections) if corrections else "",
        "n_restored_by_aggregate": n_restored,
        "warnings": warnings,
        "group_tables": group_rows,
    }
    # ``all_scenes`` main metrics are written in their own JSON below.
    stats_payload["all_scenes"] = [_arm_json_payload(metrics) for metrics in all_metrics]
    write_json_atomic(out / "stats.json", stats_payload)
    write_json_atomic(
        out / "main_table_all_scenes.json",
        {
            "meta": {**main_payload["meta"], "scene_set": {"version": "all_judged", "path": ""}},
            "arms": [_arm_json_payload(metrics) for metrics in all_metrics],
        },
    )

    # -- summary report ----------------------------------------------------
    md_lines = [
        "# GCAG main experiment -- offline evaluation aggregate",
        "",
        f"- Judge dir: `{results.judge_dir}`",
        f"- Checklist items sha256: `{getattr(checklist, 'items_sha256', '')[:16]}...`",
        f"- Analysis scene set: **{scene_meta.get('version')}** ({len(analysis_scenes)} scenes; deleted {scene_meta.get('n_deleted')}, restored {scene_meta.get('n_restored')})",
        f"- Bootstrap: {bootstrap}x scene-cluster; permutation: {permutations}x; seed: {seed}; k=1",
        f"- Policy: {policy}; arms: {', '.join(arm_list)}",
        "",
        "## Main table (final scene set)",
        "",
        markdown_table(
            ["Model", "CFF-L (95% CI, pp)", "CFF-U (pp)", "SRF-L (pp)", "Complete Entity (pp)", "Unresolved (pp)", "N"],
            [
                [
                    row["label"],
                    row["cff_l_display"],
                    row["cff_u_display"],
                    row["srf_l_display"],
                    row["complete_display"],
                    row["unresolved_display"],
                    row["n_scenes"],
                ]
                for row in main_rows
            ],
            aligns=["l", "r", "r", "r", "r", "r", "r"],
        ),
        "",
        "## Preregistered contrasts (final scene set)",
        "",
        markdown_table(
            ["Contrast", "CFF-L effect (pp)", "95% CI (pp)", "CFF-L/U bound (pp)", "p", "q (BH)", "N"],
            [
                [
                    row["contrast"],
                    fmt(row["effect_pp"]),
                    f"[{fmt(row['effect_ci_low_pp'])}, {fmt(row['effect_ci_high_pp'])}]",
                    f"[{fmt(row['cff_bound_low_pp'])}, {fmt(row['cff_bound_high_pp'])}]",
                    fmt(row["p_value"], 4),
                    fmt(row["q_value"], 4),
                    row["n_pairs"],
                ]
                for row in contrast_rows(contrasts, "final")
            ],
            aligns=["l", "r", "l", "l", "r", "r", "r"],
        ),
        "",
        "## Mechanism",
        "",
        markdown_table(
            ["Mechanism metric", "Value"],
            [
                [key, fmt(value, 4) if isinstance(value, float) else value]
                for key, value in mechanism_summary.items()
                if key != "note"
            ],
            aligns=["l", "r"],
        ),
        "",
        f"_Warnings: {len(warnings)}_",
    ]
    for warning in warnings:
        md_lines.append(f"\n> {warning}")
    if mechanism_summary.get("note"):
        md_lines.append(f"\n> {mechanism_summary['note']}")
    markdown = "\n".join(md_lines) + "\n"
    if report:
        report_path = Path(report)
        if report_path.suffix.lower() in {".md", ".markdown"}:
            write_lines(report_path, markdown)
            report_path = report_path
        else:
            ensure_dir(report_path)
            report_path = report_path / "aggregate_summary.md"
            write_lines(report_path, markdown)
    else:
        report_path = out / "aggregate_summary.md"
        write_lines(report_path, markdown)

    return {
        "main_table_csv": str(out / "main_table.csv"),
        "main_table_tex": str(out / "main_table.tex"),
        "main_table_json": str(out / "main_table.json"),
        "main_table_all_scenes_csv": str(out / "main_table_all_scenes.csv"),
        "contrasts_csv": str(out / "contrasts.csv"),
        "contrasts_tex": str(out / "contrasts.tex"),
        "mechanism_scenes_csv": str(out / "mechanism_scenes.csv"),
        "mechanism_table_csv": str(out / "mechanism_table.csv"),
        "group_tables_csv": str(out / "group_tables.csv"),
        "filter_table_csv": str(out / "filter_table.csv"),
        "scene_scores_csv": str(out / "scene_scores.csv"),
        "stats_json": str(out / "stats.json"),
        "summary": str(report_path),
        "n_analysis_scenes": len(analysis_scenes),
        "n_all_scenes": len(all_scenes),
        "main": [metrics.to_dict() for metrics in main_metrics],
        "contrasts": [result.to_dict() for result in contrasts],
        "mechanism": mechanism_summary,
        "scene_set": scene_meta,
        "warnings": warnings,
    }
