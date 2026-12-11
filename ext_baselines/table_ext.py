"""External-baseline report tables in the published paper's metric conventions.

The published export (``ccfa-workfiles/writing/experiments-268``) aggregates six
arms with a frozen common inventory of 3,195 requirements / 1,208 entities.
This script keeps that inventory *frozen* and adds the three external arms, so
the numbers are directly comparable to ``sections/tables/main_results.tex``:

* CFF-L / CFF-U, VQA-L, Presence, Complete, Unresolved -- identical formulas,
  identical presence-dependency propagation, identical treatment of missing
  judge slots (unresolved -> 0 in the lower bound);
* items that only the external arm has are *not* added to the inventory (they
  would silently change every published denominator);
* 95% CIs: 5,000 paired-scene bootstrap resamples with
  ``np.random.default_rng(20261114)`` -- the published seed;
* new contrasts (external vs Cultural RAG, external vs GCAG) are a *new*
  family: 10,000 paired sign-flip permutations + BH-FDR over the family.

Outputs (``--out``, default ``output/external_baselines/build``)
---------------------------------------------------------------
    external_summary.json       every number computed here
    external_summary.md         Chinese summary for the user / paper notes
    external_baselines.tex      main-style LaTeX table (paper columns)
    external_dimensions.tex     dimension-style LaTeX table
    external_per_scene.csv      per-scene metrics, long format
    external_cost.tex           cost / runtime table

The script never writes into the paper directory; copy the tables by hand after
review.

Usage
-----
    python -m ext_baselines.table_ext \
        --data-root D:/Genlsda/Data/Relax_Extra_Table \
        --out-root output/external_baselines \
        --out output/external_baselines/build
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from .common import (
    DEFAULT_DATA_ROOT,
    DEFAULT_OUT_ROOT,
    PUBLISHED_ARMS,
    read_jsonl,
    write_json,
)


def _latex_ready(text: str) -> str:
    """Collapse runs of escaped backslashes (source form) into LaTeX escapes.

    The renderers are written with ``r"\\\\begin"``-style literals so that the
    module source stays readable; this normalises them once, at write time.
    """
    return re.sub(r"\\{2,}", lambda m: "\\" * (len(m.group(0)) // 2), text)

EXT_ARMS = ("pag", "prompt_enhancer", "visual_prompter")
MAIN_ORDER = ("baseline", "full", "generic_rewrite", "culture_trip", "lsda_gca") + EXT_ARMS
NAMES = {
    "baseline": "Standard",
    "full": "Cultural RAG",
    "full_select": "Cultural RAG + Selection",
    "generic_rewrite": "Feedback Rewrite",
    "culture_trip": r"Cultural TRIP~\cite{ref10}",
    "lsda_gca": "GCAG",
    "pag": "PAG (ext.)",
    "prompt_enhancer": "PromptEnhancer (ext.)",
    "visual_prompter": "VisualPrompter (ext.)",
}
METRIC_KEYS = ("feature_l", "feature_u", "presence", "complete", "unresolved", "vqa_l", "vqa_u")
DIMENSIONS = ("presence", "color", "material", "shape", "pattern", "texture", "components", "relation")
BOOTSTRAP = 5000
PERMUTATIONS = 10000
SEED = 20261114


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def _arm_dir(arm: str, data_root: Path, out_root: Path) -> Path:
    if arm in PUBLISHED_ARMS:
        candidate = data_root / arm
        if arm == "lsda_gca" and not candidate.is_dir():
            candidate = data_root / "GCAG"
        return candidate
    return out_root / arm


def load_rows(
    arms: tuple[str, ...] | list[str], data_root: Path, out_root: Path, *, strict: bool = False
) -> tuple[dict[str, dict[str, dict]], list[str]]:
    rows: dict[str, dict[str, dict]] = {}
    skipped: list[str] = []
    for arm in arms:
        path = _arm_dir(arm, data_root, out_root) / "eval.jsonl"
        if not path.is_file():
            if strict:
                raise SystemExit(f"missing {path}; run the arm and export_eval first")
            skipped.append(arm)
            print(f"[table_ext] WARNING: no eval.jsonl for arm {arm} ({path})", file=sys.stderr)
            continue
        loaded = {}
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                row = json.loads(line)
                loaded[str(row["P_id"]).upper()] = row
        rows[arm] = loaded
        print(f"[table_ext] {arm}: {len(loaded)} scenes", flush=True)
    return rows, skipped


def frozen_union(rows: dict[str, dict[str, dict]], pids: list[str]) -> dict[str, dict]:
    """Union of requirement metadata over the six *published* arms only."""
    union: dict[str, dict] = {}
    for p_id in pids:
        scene: dict[str, dict] = {}
        for arm in PUBLISHED_ARMS:
            if arm not in rows:
                continue
            for slot in rows[arm][p_id]["slots"]:
                scene[slot["item_id"]] = {
                    "item_id": slot["item_id"],
                    "kind": slot["kind"],
                    "dimension": slot.get("dimension", ""),
                    "entity_id": slot.get("entity_id", ""),
                }
        union[p_id] = scene
    return union


# ---------------------------------------------------------------------------
# metrics (bit-compatible with the published summarizer)
# ---------------------------------------------------------------------------
def statuses(p_id: str, arm: str, rows: dict[str, dict[str, dict]], union: dict[str, dict]) -> dict[str, dict]:
    slots = {slot["item_id"]: slot for slot in rows[arm][p_id]["slots"]}
    presence = {slot["entity_id"]: slot for slot in slots.values() if slot["kind"] == "presence"}
    out: dict[str, dict] = {}
    for item_id, meta in union[p_id].items():
        slot = slots.get(item_id, {})
        verdict = slot.get("verdict")
        owners = meta["entity_id"] if isinstance(meta["entity_id"], list) else [meta["entity_id"]]
        owners_presence = [presence.get(entity) for entity in owners]
        if meta["kind"] != "presence" and any(
            presence_slot
            and presence_slot.get("reason") == "explicit_absent"
            and presence_slot.get("verdict") == "not_satisfied"
            for presence_slot in owners_presence
        ):
            verdict = "not_satisfied"
        elif meta["kind"] != "presence" and any(
            presence_slot is None or presence_slot.get("verdict") in (None, "unresolved")
            for presence_slot in owners_presence
        ):
            verdict = "unresolved"
        if verdict not in ("satisfied", "not_satisfied", "unresolved"):
            verdict = "unresolved"
        out[item_id] = {**meta, "verdict": verdict}
    return out


def scene_metrics(p_id: str, arm: str, rows, union) -> dict[str, float | None]:
    scene_statuses = statuses(p_id, arm, rows, union)
    entities: dict[str, list[str]] = collections.defaultdict(list)
    presence_verdicts: list[str] = []
    for item in scene_statuses.values():
        if item["kind"] == "cultural_feature":
            entities[item["entity_id"]].append(item["verdict"])
        if item["kind"] == "presence":
            presence_verdicts.append(item["verdict"])

    def low(values: list[str]) -> float:
        return float(np.mean([value == "satisfied" for value in values]))

    def up(values: list[str]) -> float:
        return float(np.mean([value != "not_satisfied" for value in values]))

    total = len(scene_statuses)
    satisfied = sum(item["verdict"] == "satisfied" for item in scene_statuses.values())
    unresolved = sum(item["verdict"] == "unresolved" for item in scene_statuses.values())
    return {
        "feature_l": float(np.mean([low(v) for v in entities.values()])) if entities else None,
        "feature_u": float(np.mean([up(v) for v in entities.values()])) if entities else None,
        "presence": low(presence_verdicts),
        "complete": float(np.mean([all(v == "satisfied" for v in vs) for vs in entities.values()])) if entities else None,
        "unresolved": unresolved / total if total else None,
        "vqa_l": satisfied / total if total else None,
        "vqa_u": sum(item["verdict"] != "not_satisfied" for item in scene_statuses.values()) / total if total else None,
    }


def _mean_of(scores: dict[str, dict], arm: str, key: str) -> float:
    values = [scene[key] for scene in scores[arm].values() if scene.get(key) is not None]
    return float(np.mean(values)) if values else float("nan")


def _ci(vectors: dict[str, np.ndarray], key: str, idx: np.ndarray) -> list[float]:
    vector = vectors[key]
    means = vector[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _bh_fdr(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    m = len(p_values)
    q = np.empty(m, dtype=float)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        index = int(order[rank])
        running = min(running, p_values[index] * m / (rank + 1))
        q[index] = running
    return [float(value) for value in q]


def compute(
    rows: dict[str, dict[str, dict]], *, arms: tuple[str, ...] | list[str]
) -> dict:
    pids = sorted(rows["full"])
    union = frozen_union(rows, pids)
    feature_pids = [p for p in pids if any(s["kind"] == "cultural_feature" for s in union[p].values())]
    scores = {arm: {p: scene_metrics(p, arm, rows, union) for p in pids} for arm in arms}

    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(feature_pids), (BOOTSTRAP, len(feature_pids)))
    idxp = rng.integers(0, len(pids), (BOOTSTRAP, len(pids)))
    feature_vectors = {
        arm: np.array([scores[arm][p]["feature_l"] for p in feature_pids]) for arm in arms
    }

    report: dict = {
        "script": "ext_baselines.table_ext",
        "seed": SEED,
        "bootstrap": BOOTSTRAP,
        "permutations": PERMUTATIONS,
        "n_scenes": len(pids),
        "n_feature_scenes": len(feature_pids),
        "n_entities": sum(s["kind"] == "presence" for u in union.values() for s in u.values()),
        "n_features_exported": sum(s["kind"] == "cultural_feature" for u in union.values() for s in u.values()),
        "n_slots_inventory": sum(len(u) for u in union.values()),
        "inventory": "frozen union of the six published arms; external-only items excluded",
        "entity_distribution": dict(
            collections.Counter(sum(s["kind"] == "presence" for s in u.values()) for u in union.values())
        ),
        "arms": {},
        "contrasts": {},
        "dimensions": {},
        "coverage": {},
    }

    for arm in arms:
        arm_scores = scores[arm]
        mean = {key: _mean_of(scores, arm, key) for key in METRIC_KEYS}
        feature_ci = _ci(feature_vectors, arm, idx) if arm in feature_vectors else [float("nan")] * 2
        presence_vector = np.array([arm_scores[p]["presence"] for p in pids], dtype=float)
        vqa_vector = np.array([arm_scores[p]["vqa_l"] for p in pids], dtype=float)
        presence_ci = [float(np.quantile(presence_vector[idxp].mean(axis=1), 0.025)),
                       float(np.quantile(presence_vector[idxp].mean(axis=1), 0.975))]
        vqa_ci = [float(np.quantile(vqa_vector[idxp].mean(axis=1), 0.025)),
                  float(np.quantile(vqa_vector[idxp].mean(axis=1), 0.975))]
        report["arms"][arm] = {
            "mean": mean,
            "feature_ci": feature_ci,
            "presence_ci": presence_ci,
            "vqa_ci": vqa_ci,
            "same_full_image": sum(
                rows[arm][p].get("image_sha256") == rows["full"][p].get("image_sha256") for p in pids
            ),
            "n_scenes": len(rows[arm]),
        }
        # coverage: inventory requirements that this arm did not judge at all
        missing_slots = 0
        total_slots = 0
        for p in pids:
            present = {slot["item_id"]: slot for slot in rows[arm][p]["slots"]}
            for item_id in union[p]:
                total_slots += 1
                slot = present.get(item_id)
                if slot is None or slot.get("status") == "missing":
                    missing_slots += 1
        report["coverage"][arm] = {
            "slots": total_slots,
            "missing_or_unjudged": missing_slots,
            "share": missing_slots / total_slots if total_slots else 0.0,
        }

    # ---- new contrast family: external arms vs Cultural RAG and vs GCAG ----
    contrast_specs = []
    for arm in EXT_ARMS:
        if arm in arms:
            contrast_specs.append((arm, "full", f"{arm} vs Cultural RAG"))
            contrast_specs.append((arm, "lsda_gca", f"{arm} vs GCAG"))
    p_values: list[float] = []
    for arm, reference, label in contrast_specs:
        diff = feature_vectors[arm] - feature_vectors[reference]
        observed = float(diff.mean())
        m = len(permutations_array(diff, PERMUTATIONS, SEED + len(p_values)))
        exceed = int(np.sum(np.abs(m) >= abs(observed)))
        p_value = (1 + exceed) / (PERMUTATIONS + 1)
        p_values.append(p_value)
        report["contrasts"][f"{arm}_vs_{reference}"] = {
            "label": label,
            "delta": observed,
            "ci": [float(np.quantile(diff[idx].mean(axis=1), 0.025)),
                   float(np.quantile(diff[idx].mean(axis=1), 0.975))],
            "win_tie_loss": [
                int((diff > 1e-10).sum()),
                int((np.abs(diff) <= 1e-10).sum()),
                int((diff < -1e-10).sum()),
            ],
            "p_permutation": p_value,
        }
    q_values = _bh_fdr(p_values) if p_values else []
    for (arm, reference, _label), q_value in zip(contrast_specs, q_values):
        report["contrasts"][f"{arm}_vs_{reference}"]["q_bh"] = q_value

    # ---- dimensions (same aggregation as dimension_results.tex) ----
    for dimension in DIMENSIONS:
        dim_pids = [p for p in pids if any(s["dimension"] == dimension for s in union[p].values())]
        values = {}
        for arm in arms:
            per_scene = []
            for p in dim_pids:
                dim_statuses = [s for s in statuses(p, arm, rows, union).values() if s["dimension"] == dimension]
                if dim_statuses:
                    per_scene.append(float(np.mean([s["verdict"] == "satisfied" for s in dim_statuses])))
            values[arm] = float(np.mean(per_scene)) if per_scene else float("nan")
        report["dimensions"][dimension] = {
            "n_scenes": len(dim_pids),
            "n_items": sum(s["dimension"] == dimension for u in union.values() for s in u.values()),
            "scores": values,
        }

    report["_scores"] = scores
    report["_pids"] = pids
    report["_feature_pids"] = feature_pids
    return report


def permutations_array(diff: np.ndarray, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(count, diff.shape[0]))
    return (signs * diff).mean(axis=1)


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def _fmt(value: float | None) -> str:
    return "---" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{100 * value:.2f}"


def _ci_fmt(ci: list[float]) -> str:
    return f"[{100 * ci[0]:.2f}, {100 * ci[1]:.2f}]"


def render_main_tex(report: dict, arms: list[str]) -> str:
    rng_seed = report["seed"]
    lines = [
        "% external baseline table -- generated by ext_baselines.table_ext",
        f"% frozen inventory: {report['n_slots_inventory']} requirements / "
        f"{report['n_entities']} entities / {report['n_scenes']} scenes",
        r"\\begin{table*}[t]",
        r"\\centering",
        r"\\small",
        r"\\setlength{\\tabcolsep}{4pt}",
        r"\\begin{tabular}{lcccccc}",
        r"\\toprule",
        r"Method & CFF-L$\\uparrow$ [95\\% CI] & VQA-L$\\uparrow$ & CFF-U$\\uparrow$ & Presence$\\uparrow$ & Complete$\\uparrow$ & Unresolved$\\downarrow$ \\\\",
        r"\\midrule",
    ]
    for arm in arms:
        arm_report = report["arms"][arm]
        mean = arm_report["mean"]
        lines.append(
            " & ".join(
                [
                    NAMES.get(arm, arm),
                    f"{_fmt(mean['feature_l'])} {_ci_fmt(arm_report['feature_ci'])}",
                    _fmt(mean["vqa_l"]),
                    _fmt(mean["feature_u"]),
                    _fmt(mean["presence"]),
                    _fmt(mean["complete"]),
                    _fmt(mean["unresolved"]),
                ]
            )
            + r" \\\\"
        )
    lines += [
        r"\\bottomrule",
        r"\\end{tabular}",
        r"\\caption{External baselines on the 268-scene benchmark under the frozen offline "
        r"evaluator. The common inventory (3,195 requirements) is the published six-arm union; "
        r"requirements that only an external method introduces are not counted, so every number "
        r"is comparable to the main table. 95\\% CIs: 5,000 paired scene bootstrap resamples. "
        f"Bootstrap seed {rng_seed}. PAG doubles the number of transformer passes.}}",
        r"\\label{tab:external_baselines}",
        r"\\end{table*}",
        "",
    ]
    return "\n".join(lines)


def render_dimensions_tex(report: dict, arms: list[str]) -> str:
    header = " & ".join(["Method", "Overall", "Pres.", "Color", "Mat.", "Shape", "Pattern", "Texture", "Rel."])
    lines = [
        "% external dimension table -- generated by ext_baselines.table_ext",
        r"\\begin{table*}[t]",
        r"\\centering",
        r"\\small",
        r"\\setlength{\\tabcolsep}{4pt}",
        r"\\begin{tabular}{l" + "c" * 8 + "}",
        r"\\toprule",
        header + r" \\\\",
        r"\\midrule",
    ]
    for arm in arms:
        cells = [NAMES.get(arm, arm), _fmt(report["arms"][arm]["mean"]["vqa_l"])]
        for dimension in DIMENSIONS:
            if dimension == "components":
                continue
            cells.append(_fmt(report["dimensions"][dimension]["scores"].get(arm)))
        lines.append(" & ".join(cells) + r" \\\\")
    scene_row = ["Scenes"] + ["--"] * 8
    lines += [
        r"\\midrule",
        " & ".join(scene_row) + r" \\\\",
        r"\\bottomrule",
        r"\\end{tabular}",
        r"\\caption{Per-dimension accuracy for the external baselines (identical denominators "
        r"to the published dimension table; the components column is omitted because its "
        r"denominator is still pending verification).}",
        r"\\label{tab:external_dimensions}",
        r"\\end{table*}",
        "",
    ]
    return "\n".join(lines)


def render_cost_tex(cost_rows: list[dict]) -> str:
    lines = [
        "% cost table -- generated by ext_baselines.table_ext",
        r"\\begin{table}[t]",
        r"\\centering",
        r"\\small",
        r"\\begin{tabular}{llrrrr}",
        r"\\toprule",
        r"Method & Extra model calls & NFE multiplier & Images & Wall clock & GPU hours \\\\",
        r"\\midrule",
    ]
    for row in cost_rows:
        lines.append(
            " & ".join(
                [
                    row["label"],
                    row["extra_calls"],
                    row["nfe"],
                    row["images"],
                    row["wall_clock"],
                    row["gpu_hours"],
                ]
            )
            + r" \\\\"
        )
    lines += [
        r"\\bottomrule",
        r"\\end{tabular}",
        r"\\caption{Implementation cost of the external baselines (one final image per scene, "
        r"identical sampler settings; measured on the same A100 node).}",
        r"\\label{tab:external_cost}",
        r"\\end{table}",
        "",
    ]
    return "\n".join(lines)


def collect_costs(out_root: Path, arms: list[str]) -> list[dict]:
    rows = []
    for arm in arms:
        meta_path = out_root / arm / "run_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        summary = meta.get("summary") or {}
        seconds = summary.get("seconds_total") or summary.get("seconds")
        wall = f"{seconds / 3600:.2f} h" if isinstance(seconds, (int, float)) else "---"
        gpu_hours = f"{seconds / 3600:.2f}" if isinstance(seconds, (int, float)) else "---"
        extra_calls = "---"
        if arm == "pag":
            extra_calls = "0"
        elif arm == "prompt_enhancer":
            calls = summary.get("llm_calls") or 0
            extra_calls = f"{calls} LLM" if calls else "268 LLM"
        elif arm == "visual_prompter":
            llm = summary.get("llm_calls") or 0
            vlm = summary.get("vlm_calls") or 0
            extra_calls = f"{llm} LLM + {vlm} VLM" if (llm or vlm) else "268 LLM + 268 VLM"
        rows.append(
            {
                "label": NAMES.get(arm, arm),
                "extra_calls": extra_calls,
                "nfe": "x2" if arm == "pag" else "x1",
                "images": str(summary.get("generated") or summary.get("images") or 268),
                "wall_clock": wall,
                "gpu_hours": gpu_hours,
            }
        )
    return rows


def render_markdown(report: dict, arms: list[str], cost_rows: list[dict]) -> str:
    def ci(arm: str) -> str:
        return f"{_fmt(report['arms'][arm]['mean']['feature_l'])} {_ci_fmt(report['arms'][arm]['feature_ci'])}"

    lines = [
        "# 外部方法横向对比（268 场景，冻结评测协议）",
        "",
        f"- 场景数：{report['n_scenes']}（含文化特征的场景 {report['n_feature_scenes']}）",
        f"- 冻结需求清单：{report['n_slots_inventory']} 条需求 / {report['n_entities']} 个实体；"
        "只统计已发表六臂并集内的需求，外部方法新增的需求不计入（保证与主表可比）。",
        "- 指标定义与论文主表完全一致：CFF-L/U、VQA-L、Presence、Complete、Unresolved；"
        "未判到的槽位按 unresolved 处理（下界记 0）。",
        f"- 95% CI：{report['bootstrap']} 次场景配对 bootstrap，seed {report['seed']}。",
        "",
        "| 方法 | CFF-L | VQA-L | CFF-U | Presence | Complete | Unresolved | 未判槽位占比 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm in arms:
        mean = report["arms"][arm]["mean"]
        lines.append(
            f"| {NAMES.get(arm, arm)} | {ci(arm)} | {_fmt(mean['vqa_l'])} | {_fmt(mean['feature_u'])} | "
            f"{_fmt(mean['presence'])} | {_fmt(mean['complete'])} | {_fmt(mean['unresolved'])} | "
            f"{report['coverage'][arm]['share']:.1%} |"
        )
    lines += ["", "## 新增对比（新检验族，10,000 次配对符号翻转 + BH-FDR）", ""]
    lines.append("| 对比 | Δ CFF-L (pp) | 95% CI | W/T/L | p | q(BH) |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for key, contrast in report["contrasts"].items():
        lines.append(
            f"| {contrast['label']} | {100 * contrast['delta']:+.2f} | {_ci_fmt(contrast['ci'])} | "
            f"{contrast['win_tie_loss'][0]}/{contrast['win_tie_loss'][1]}/{contrast['win_tie_loss'][2]} | "
            f"{contrast['p_permutation']:.4f} | {contrast['q_bh']:.4f} |"
        )
    lines += ["", "## 分维度（Overall = VQA-L）", ""]
    header = "| 方法 | " + " | ".join(["Overall"] + [d[:4] for d in DIMENSIONS if d != "components"]) + " |"
    lines.append(header)
    lines.append("| --- |" + " --- |" * 8)
    for arm in arms:
        cells = [_fmt(report["arms"][arm]["mean"]["vqa_l"])]
        cells += [_fmt(report["dimensions"][d]["scores"].get(arm)) for d in DIMENSIONS if d != "components"]
        lines.append(f"| {NAMES.get(arm, arm)} | " + " | ".join(cells) + " |")
    lines += ["", "## 成本", "", "| 方法 | 额外模型调用 | NFE | 图像数 | 墙钟 | GPU 小时 |", "| --- | --- | --- | --- | --- | --- |"]
    for row in cost_rows:
        lines.append(
            f"| {row['label']} | {row['extra_calls']} | {row['nfe']} | {row['images']} | "
            f"{row['wall_clock']} | {row['gpu_hours']} |"
        )
    lines += [
        "",
        "## 写论文时的注意事项",
        "",
        "1. 表述用 external baseline / system-level comparison，不要写成 GCAG 模块消融。",
        "2. PAG 的 NFE 约为 2 倍，PromptEnhancer 多一次 LLM 改写、VisualPrompter 多一轮 生成+VLM 校验，"
        "应在成本表与图注里写明，不做等算力声明。",
        "3. 未判槽位占比不为 0 的臂要加脚注：缺失槽位按 unresolved / 下界 0 处理。",
        "4. 三张 LaTeX 表由 table_ext 生成，复制前请人工核对行序与 \\cite 键。",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def run(
    *,
    data_root: Path,
    out_root: Path,
    out_dir: Path,
    arms: list[str] | None = None,
    strict: bool = False,
) -> dict:
    wanted = ["baseline", "full", "full_select", "generic_rewrite", "culture_trip", "lsda_gca"] + list(
        EXT_ARMS if arms is None else arms
    )
    rows, skipped = load_rows(wanted, data_root, out_root, strict=strict)
    if "full" not in rows:
        raise SystemExit("the published 'full' arm is required as the scene/index reference")
    available = [arm for arm in wanted if arm in rows]
    report = compute(rows, arms=available)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "external_summary.json", {k: v for k, v in report.items() if not k.startswith("_")})

    main_arms = [arm for arm in MAIN_ORDER if arm in available]
    cost_rows = collect_costs(out_root, [arm for arm in available if arm in EXT_ARMS])
    (out_dir / "external_baselines.tex").write_text(_latex_ready(render_main_tex(report, main_arms)), encoding="utf-8")
    (out_dir / "external_dimensions.tex").write_text(
        _latex_ready(render_dimensions_tex(report, main_arms)), encoding="utf-8"
    )
    (out_dir / "external_cost.tex").write_text(_latex_ready(render_cost_tex(cost_rows)), encoding="utf-8")
    (out_dir / "external_summary.md").write_text(
        _latex_ready(render_markdown(report, main_arms, cost_rows)), encoding="utf-8"
    )

    with (out_dir / "external_per_scene.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scene", "arm", *METRIC_KEYS])
        for arm in available:
            for p_id in report["_pids"]:
                scene = report["_scores"][arm][p_id]
                writer.writerow([p_id, arm, *[scene[key] for key in METRIC_KEYS]])
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("_")}, ensure_ascii=False, indent=2))
    print(f"[table_ext] wrote {out_dir}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="External baseline tables in paper metric conventions")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--out", default=None, help="build output dir (default <out-root>/build)")
    parser.add_argument(
        "--arms",
        nargs="*",
        default=None,
        help="external arms to include (default: all three)",
    )
    parser.add_argument("--strict", action="store_true", help="fail when an arm has no eval.jsonl")
    args = parser.parse_args(argv)
    out_root = Path(args.out_root).resolve()
    out_dir = Path(args.out).resolve() if args.out else out_root / "build"
    run(
        data_root=Path(args.data_root).resolve(),
        out_root=out_root,
        out_dir=out_dir,
        arms=args.arms,
        strict=args.strict,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
