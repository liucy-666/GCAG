"""Arm ``visual_prompter``: VisualPrompter (ICLR 2026) on SD 3.5 Large.

Why this arm
------------
VisualPrompter is the *visual-feedback prompt optimisation* baseline: it closes
the loop generate -> verify visually -> revise prompt -> regenerate, which is
the closest published analogue to what GCAG does online, but without any
region-level repair or attention/trajectory intervention.

What is re-implemented and what is reused
-----------------------------------------
The official repository (github.com/teheperinko541/VisualPrompter) is a runner
around a *pre-built DSG benchmark CSV* and only ships SD1.5 / SD2.1 / FLUX /
Janus-Pro generators, so it cannot be pointed at SD 3.5 Large as-is.  We keep
the method, the backbones and the two modules, and re-implement the loop:

* SERE: an LLM decomposes the prompt into atomic concepts with yes/no
  questions and dependencies; the VLM answers them on the draft image;
  dependent concepts are pruned when their prerequisite is absent;
* TSPO: the LLM expands ONLY the concepts verified as missing, preserving the
  rest of the prompt (``decorating`` is OFF, i.e. no aesthetic decoration);
* generation uses the frozen SD 3.5 Large protocol (fp16, 1024px, 28 steps,
  guidance 4.5, max_sequence_length 512, seed 201).

Deliberate deviations (also written to ``run_meta.json``)
----------------------------------------------------------
1. concepts are generated from the prompt text only - never from the frozen
   checklist (feeding checklist items would leak the evaluation answers into a
   baseline);
2. all yes/no questions for one image are asked in a single VLM call (the paper
   asks per concept);
3. ``--decorating`` defaults to off;
4. when SERE finds nothing missing the draft image is kept as the final image
   instead of burning a second identical sampling pass (the frozen sampler is
   deterministic given prompt + seed).

Stages (all resumable, intermediates in ``work/``)
--------------------------------------------------
    --stage draft        SD3.5 draft images for the original prompts
    --stage decompose    LLM: atomic concepts per prompt
    --stage vqa          VLM: yes/no answers on the draft images
    --stage rewrite      LLM: TSPO rewrite of the missing concepts
    --stage final        SD3.5 final images from the rewritten prompts
    --stage all          draft -> decompose -> vqa -> rewrite -> final
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

# torch 2.13+ ships "native" Triton bmm overrides that JIT-compile a CUDA helper
# against the Python headers; on hosts without python3.12-dev that build fails
# with "fatal error: Python.h: No such file or directory" inside Qwen generate.
# Disabling the native JIT falls back to the stock ATen kernels (same math).
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

from .common import (
    DEFAULT_CONFIG,
    DEFAULT_DATA_ROOT,
    DEFAULT_OUT_ROOT,
    load_config,
    load_prompt_records,
    manifest_row,
    normalized_prompt,
    parse_shard,
    prepare_arm_dir,
    protocol_summary,
    read_jsonl,
    register_ext_arms,
    select_shard,
    sha256_file,
    sha256_text,
    write_jsonl,
    write_prompts,
    write_run_meta,
)

ARM = "visual_prompter"
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
REWRITE_GUARD = 1.25  # TSPO: at most +25% words vs the original prompt


# ---------------------------------------------------------------------------
# tiny model wrappers (lazy imports: --stage draft never touches transformers)
# ---------------------------------------------------------------------------
class LocalLLM:
    def __init__(self, model_id: str, device_map: str = "auto") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map=device_map
        )
        self.model.eval()
        self.model_id = model_id

    def chat(self, system: str, user: str, *, max_new_tokens: int = 768) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class LocalVLM:
    def __init__(self, model_id: str, device_map: str = "auto") -> None:
        import torch
        from transformers import AutoProcessor

        self.torch = torch
        self.model_id = model_id
        # Qwen2-VL ships its own conditional-generation class; keep the import
        # local so `--stage draft` works without the vision extras installed.
        from transformers import Qwen2VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map=device_map
        )
        self.model.eval()

    def ask(self, image_path: str, question: str, *, max_new_tokens: int = 384) -> str:
        from qwen_vl_utils import process_vision_info

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{Path(image_path).resolve()}"},
                    {"type": "text", "text": question},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, generated)]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()


# ---------------------------------------------------------------------------
# json helpers
# ---------------------------------------------------------------------------
def parse_json_object(text: str) -> dict:
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in model output: {text[:200]!r}")
    return json.loads(cleaned[start : end + 1])


def parse_json_tolerant(text: str) -> dict:
    """parse_json_object, then repair the usual small-model JSON slips.

    Smaller local LLMs occasionally emit a trailing comma, a smart quote or a
    stray newline inside the object; those are cheap to repair and a failed
    parse would otherwise cost the whole scene (empty concept list -> no VQA ->
    draft kept -> the arm silently becomes a worse FULL).
    """
    try:
        return parse_json_object(text)
    except Exception:  # noqa: BLE001 - fall through to the repairs below
        pass
    raw = str(text or "")
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in model output: {text[:200]!r}")
    body = raw[start : end + 1]
    for old, new in (("\u201c", '"'), ("\u201d", '"'), ("\u2018", "'"), ("\u2019", "'")):
        body = body.replace(old, new)
    body = re.sub(r",(\s*[}\]])", r"\1", body)
    return json.loads(body)


def _read_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# deterministic mocks (plumbing test without any model download)
# ---------------------------------------------------------------------------
def mock_concepts(prompt: str, max_concepts: int) -> dict:
    words = [w for w in " ".join(prompt.split()).split(" ") if len(w) > 3][: max_concepts - 1]
    concepts = [{"id": "c1", "text": "the main subject of the prompt", "question": "Is the main subject visible?", "depends_on": []}]
    for index, word in enumerate(words[: max(1, max_concepts - 1)], start=2):
        concepts.append(
            {
                "id": f"c{index}",
                "text": f"an element described as {word}",
                "question": f"Is an element described as {word} visible?",
                "depends_on": ["c1"],
            }
        )
    return {"concepts": concepts}


def mock_answers(concepts: list[dict]) -> dict:
    answers = {concept["id"]: "yes" for concept in concepts}
    if concepts:
        answers[concepts[-1]["id"]] = "no"
    return answers


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------
def stage_draft(args, config, records) -> None:
    from . import sd3gen

    paths = prepare_arm_dir(args.out_root, ARM)
    drafts = paths["work"] / "drafts"
    drafts.mkdir(parents=True, exist_ok=True)
    seed = int(config["seeds"][0])
    pipe = None
    done = 0
    for index, record in enumerate(records, start=1):
        p_id = record["P_id"]
        target = drafts / f"{p_id}.png"
        if target.is_file() and not args.force:
            continue
        if pipe is None:
            pipe = sd3gen.load_pipeline(config)
        prompt = normalized_prompt(record["prompt"])
        begin = time.time()
        sd3gen.generate_image(pipe, prompt, config, seed=seed, image_path=target)
        done += 1
        print(f"[visual_prompter] draft {index}/{len(records)} {p_id} {time.time() - begin:.1f}s", flush=True)
    print(f"[visual_prompter] drafts written: {done}", flush=True)


def stage_decompose(args, records) -> None:
    paths = prepare_arm_dir(args.out_root, ARM)
    out_path = paths["work"] / "concepts.jsonl"
    cached = {row["P_id"]: row for row in read_jsonl(out_path)}
    system = _read_prompt("sere_decompose.md").replace("{max_concepts}", str(args.max_concepts))
    llm = None if args.mock_llm else LocalLLM(args.llm_model, args.device_map)
    rows: list[dict] = []
    for index, record in enumerate(records, start=1):
        p_id = record["P_id"]
        old = cached.get(p_id)
        if old and old.get("concepts") and not args.force:
            rows.append(old)
            continue
        prompt = normalized_prompt(record["prompt"])
        try:
            if args.mock_llm:
                payload = mock_concepts(prompt, args.max_concepts)
            else:
                request = json.dumps({"prompt": prompt}, ensure_ascii=False)
                try:
                    payload = parse_json_tolerant(llm.chat(system, request))
                except Exception:  # noqa: BLE001 - one stricter retry
                    payload = parse_json_tolerant(
                        llm.chat(
                            system,
                            request + "\n\nReturn ONLY one JSON object. No prose, no markdown.",
                        )
                    )
            concepts = payload.get("concepts") or []
            if not isinstance(concepts, list) or not concepts:
                raise ValueError("empty concept list")
            concepts = concepts[: args.max_concepts]
        except Exception as exc:  # noqa: BLE001
            print(f"[visual_prompter] {p_id} decompose failed: {exc}", file=sys.stderr, flush=True)
            rows.append({"P_id": p_id, "concepts": [], "error": repr(exc)})
            write_jsonl(out_path, rows)
            continue
        rows.append(
            {
                "P_id": p_id,
                "input_sha256": sha256_text(prompt),
                "concepts": concepts,
                "model": "mock" if args.mock_llm else args.llm_model,
            }
        )
        write_jsonl(out_path, rows)
        print(f"[visual_prompter] decompose {index}/{len(records)} {p_id} {len(concepts)} concepts", flush=True)
    write_jsonl(out_path, rows)


def _vqa_question(concepts) -> str:
    return (
        "Look at the image and answer each question about it with exactly one word: "
        "yes, no, or unsure.\n\n"
        + "\n".join(f"{i}. {c['question']}" for i, c in enumerate(concepts, start=1))
        + "\n\nReply with JSON only and no prose. Every id below must appear exactly once:\n"
        '{"answers": [{"id": "c1", "answer": "yes"}, {"id": "c2", "answer": "no"}, '
        '{"id": "c3", "answer": "unsure"}]}\n'
        "Use these ids: "
        + ", ".join(f"{i}={c['id']}" for i, c in enumerate(concepts, start=1))
    )


_VQA_STRICT_SUFFIX = (
    "\n\nYour previous reply was invalid. Replace every answer with the literal word "
    'yes, no or unsure (lowercase). Do not copy any placeholder text.'
)


def _normalize_answer(value) -> str:
    text = re.sub(r"[^a-z]", "", str(value or "").strip().lower())
    if text in {"yes", "y", "true", "visible", "present"}:
        return "yes"
    if text in {"no", "n", "false", "absent", "missing"}:
        return "no"
    return "unsure"


def _ask_answers(vlm, image, concepts, suffix: str = "") -> dict:
    payload = parse_json_tolerant(vlm.ask(str(image), _vqa_question(concepts) + suffix))
    answers: dict[str, str] = {}
    for item in payload.get("answers", []) or []:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("id") or "").strip()
        if cid:
            answers[cid] = _normalize_answer(item.get("answer"))
    return answers


def stage_vqa(args, records) -> None:
    paths = prepare_arm_dir(args.out_root, ARM)
    drafts = paths["work"] / "drafts"
    concepts_by_pid = {row["P_id"]: row for row in read_jsonl(paths["work"] / "concepts.jsonl")}
    out_path = paths["work"] / "answers.jsonl"
    cached = {row["P_id"]: row for row in read_jsonl(out_path)}
    vlm = None if args.mock_vlm else LocalVLM(args.vlm_model, args.device_map)
    rows: list[dict] = []
    for index, record in enumerate(records, start=1):
        p_id = record["P_id"]
        old = cached.get(p_id)
        if old and old.get("answers") and not args.force:
            rows.append(old)
            continue
        concept_row = concepts_by_pid.get(p_id) or {}
        concepts = concept_row.get("concepts") or []
        image = drafts / f"{p_id}.png"
        if not concepts or not image.is_file():
            rows.append({"P_id": p_id, "answers": {}, "missing": [], "status": "no_input"})
            write_jsonl(out_path, rows)
            continue
        question = (
            "For each numbered yes/no question, answer strictly from what is visible in "
            "the image. If you cannot tell, answer \"unsure\".\n\nQuestions:\n"
            + "\n".join(f"{i}. {c['question']}" for i, c in enumerate(concepts, start=1))
            + "\n\nReturn JSON only: {\"answers\": [{\"id\": \"c1\", \"answer\": \"yes|no|unsure\"}]} "
            "where ids follow this mapping: "
            + ", ".join(f"{i}={c['id']}" for i, c in enumerate(concepts, start=1))
        )
        try:
            if args.mock_vlm:
                answers = mock_answers(concepts)
            else:
                answers = _ask_answers(vlm, image, concepts)
                expected = [concept["id"] for concept in concepts]
                if any(cid not in answers for cid in expected):
                    retry = _ask_answers(vlm, image, concepts, _VQA_STRICT_SUFFIX)
                    for cid in expected:
                        if cid in retry:
                            answers[cid] = retry[cid]
                answers = {cid: answers.get(cid, "unsure") for cid in expected}
        except Exception as exc:  # noqa: BLE001
            print(f"[visual_prompter] {p_id} vqa failed: {exc}", file=sys.stderr, flush=True)
            rows.append({"P_id": p_id, "answers": {}, "missing": [], "status": "error", "error": repr(exc)})
            write_jsonl(out_path, rows)
            continue
        by_id = {concept["id"]: concept for concept in concepts}
        pruned: list[str] = []
        missing: list[str] = []
        for concept in concepts:
            answer = answers.get(concept["id"], "unsure")
            dependency_ok = all(
                answers.get(dep, "unsure") == "yes" for dep in (concept.get("depends_on") or [])
            )
            if not dependency_ok:
                pruned.append(concept["id"])
                continue
            if answer == "no":
                missing.append(concept["id"])
        row = {
            "P_id": p_id,
            "answers": answers,
            "missing": missing,
            "pruned": pruned,
            "missing_texts": [by_id[cid]["text"] for cid in missing],
            "status": "ok",
            "stats": {
                verdict: sum(1 for value in answers.values() if value == verdict)
                for verdict in ("yes", "no", "unsure")
            },
        }
        rows.append(row)
        write_jsonl(out_path, rows)
        print(
            f"[visual_prompter] vqa {index}/{len(records)} {p_id} "
            f"missing={len(missing)} pruned={len(pruned)}",
            flush=True,
        )
    write_jsonl(out_path, rows)


def stage_rewrite(args, records) -> None:
    paths = prepare_arm_dir(args.out_root, ARM)
    answers_by_pid = {row["P_id"]: row for row in read_jsonl(paths["work"] / "answers.jsonl")}
    concepts_by_pid = {row["P_id"]: row for row in read_jsonl(paths["work"] / "concepts.jsonl")}
    out_path = paths["work"] / "rewrites.jsonl"
    cached = {row["P_id"]: row for row in read_jsonl(out_path)}
    system = _read_prompt("sere_rewrite.md")
    llm = None if args.mock_llm else LocalLLM(args.llm_model, args.device_map)
    rows: list[dict] = []
    stats = {"rewritten": 0, "draft_kept": 0, "keyword_guard": 0, "error": 0}
    for index, record in enumerate(records, start=1):
        p_id = record["P_id"]
        old = cached.get(p_id)
        if old and old.get("mode") and not args.force:
            rows.append(old)
            stats["rewritten" if old["mode"] != "draft_kept" else "draft_kept"] += 1
            continue
        original = normalized_prompt(record["prompt"])
        answer_row = answers_by_pid.get(p_id) or {}
        missing = answer_row.get("missing") or []
        if not missing:
            row = {
                "P_id": p_id,
                "input": original,
                "missing": [],
                "output": original,
                "mode": "draft_kept",
                "output_sha256": sha256_text(original),
            }
            rows.append(row)
            stats["draft_kept"] += 1
            write_jsonl(out_path, rows)
            continue
        concept_row = concepts_by_pid.get(p_id) or {}
        by_id = {concept["id"]: concept for concept in concept_row.get("concepts") or []}
        payload = {
            "original_prompt": original,
            "missing_concepts": [
                {
                    "id": missing_id,
                    "text": by_id.get(missing_id, {}).get("text", ""),
                    "question": by_id.get(missing_id, {}).get("question", ""),
                }
                for missing_id in missing
            ],
        }
        try:
            if args.mock_llm:
                added = ", ".join(item["text"] for item in payload["missing_concepts"] if item["text"])
                output = f"{original} The image explicitly shows {added}."
            else:
                request = json.dumps(payload, ensure_ascii=False)
                try:
                    output = normalized_prompt(parse_json_tolerant(llm.chat(system, request)).get("prompt") or "")
                except Exception:  # noqa: BLE001 - one stricter retry
                    output = normalized_prompt(
                        parse_json_tolerant(
                            llm.chat(system, request + "\n\nReturn ONLY one JSON object. No prose.")
                        ).get("prompt")
                        or ""
                    )
            if not output:
                raise ValueError("empty rewrite")
            original_words = max(1, len(original.split()))
            if len(output.split()) > original_words * REWRITE_GUARD:
                stats["keyword_guard"] += 1
                print(f"[visual_prompter] {p_id} rewrite too long, using original", file=sys.stderr)
                output = original
                mode = "draft_kept"
            else:
                mode = "rewritten"
        except Exception as exc:  # noqa: BLE001
            print(f"[visual_prompter] {p_id} rewrite failed: {exc}", file=sys.stderr, flush=True)
            rows.append({"P_id": p_id, "input": original, "missing": missing, "output": original, "mode": "error", "error": repr(exc)})
            stats["error"] += 1
            write_jsonl(out_path, rows)
            continue
        rows.append(
            {
                "P_id": p_id,
                "input": original,
                "missing": missing,
                "missing_texts": answer_row.get("missing_texts") or [],
                "output": output,
                "mode": mode,
                "output_sha256": sha256_text(output),
            }
        )
        stats["rewritten" if mode == "rewritten" else "draft_kept"] += 1
        write_jsonl(out_path, rows)
        print(f"[visual_prompter] rewrite {index}/{len(records)} {p_id} mode={mode}", flush=True)
    write_jsonl(out_path, rows)
    print(f"[visual_prompter] rewrite stats: {stats}", flush=True)


def stage_final(args, config, records) -> int:
    from . import sd3gen

    paths = prepare_arm_dir(args.out_root, ARM)
    drafts = paths["work"] / "drafts"
    rewrites = {row["P_id"]: row for row in read_jsonl(paths["work"] / "rewrites.jsonl")}
    write_prompts(paths, ARM, records)
    seed = int(config["seeds"][0])
    pipe = None
    manifest: list[dict] = []
    scene_records: list[dict] = []
    generated = kept = 0
    for index, record in enumerate(records, start=1):
        p_id = record["P_id"]
        rewrite = rewrites.get(p_id) or {}
        mode = rewrite.get("mode") or "draft_kept"
        prompt = normalized_prompt(rewrite.get("output") or record["prompt"])
        target = paths["images"] / f"{p_id}.png"
        previous = read_jsonl(paths["manifest"])
        previous_sha = {row["p_id"]: row["sha256"] for row in previous}
        if target.is_file() and not args.force:
            manifest.append(
                manifest_row(
                    p_id=p_id,
                    scene_id=record.get("scene_id", ""),
                    arm=ARM,
                    image_path=target,
                    image_sha256=previous_sha.get(p_id, ""),
                    seed=seed,
                    resolution=int(config["resolution"]),
                )
            )
            scene_records.append({"p_id": p_id, "status": "skipped_existing", "mode": mode})
            continue
        begin = time.time()
        if mode == "draft_kept" and (drafts / f"{p_id}.png").is_file():
            shutil.copyfile(drafts / f"{p_id}.png", target)
            kept += 1
            image_sha = sha256_file(target)
        else:
            if pipe is None:
                pipe = sd3gen.load_pipeline(config)
            result = sd3gen.generate_image(pipe, prompt, config, seed=seed, image_path=target)
            image_sha = result["image_sha256"]
            generated += 1
        manifest.append(
            manifest_row(
                p_id=p_id,
                scene_id=record.get("scene_id", ""),
                arm=ARM,
                image_path=target,
                image_sha256=image_sha,
                seed=seed,
                resolution=int(config["resolution"]),
                extra={"prompt_mode": mode, "final_prompt_sha256": sha256_text(prompt)},
            )
        )
        scene_records.append(
            {
                "p_id": p_id,
                "status": "ok",
                "mode": mode,
                "seconds": round(time.time() - begin, 2),
                "image_sha256": image_sha,
            }
        )
        write_jsonl(paths["manifest"], manifest)
        print(f"[visual_prompter] final {index}/{len(records)} {p_id} mode={mode}", flush=True)

    write_jsonl(paths["manifest"], manifest)
    write_run_meta(
        paths,
        arm=ARM,
        protocol=protocol_summary(config),
        deviations=[
            "SERE/TSPO re-implemented around the frozen SD3.5 pipeline: the official repo "
            "needs a pre-built DSG CSV and ships no SD3/3.5 generator",
            "Backbones as in the paper: Qwen2.5-14B-Instruct (concepts + rewriting), "
            "Qwen2-VL-7B-Instruct (visual yes/no verification)",
            "Concepts are derived from the prompt only, never from the frozen checklist",
            "All questions of one image are answered in a single VLM call",
            "Decorating (aesthetic decoration) is OFF; TSPO only expands missing concepts",
            "If no concept is missing the deterministic draft is kept as the final image",
            f"TSPO length guard: rewrites longer than {int(REWRITE_GUARD * 100)}% of the "
            "original are rejected and the original prompt is kept",
        ],
        records=scene_records,
        summary={"generated": generated, "draft_kept": kept},
    )
    print(f"[visual_prompter] final done: generated={generated} draft_kept={kept}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VisualPrompter external baseline arm")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument(
        "--stage",
        choices=["draft", "decompose", "vqa", "rewrite", "final", "all"],
        default="all",
    )
    parser.add_argument("--llm-model", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--vlm-model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--max-concepts", type=int, default=10)
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--mock-vlm", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard", default=None, help="run one shard, e.g. 0/3 (disjoint P_id split)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    register_ext_arms()
    config = load_config(args.config)
    records = load_prompt_records(args.data_root)
    if args.limit:
        records = records[: args.limit]
    records = select_shard(records, parse_shard(args.shard))
    print(f"[visual_prompter] shard={args.shard or 'all'} scenes={len(records)}", flush=True)

    if args.stage in {"draft", "all"}:
        stage_draft(args, config, records)
    if args.stage in {"decompose", "all"}:
        stage_decompose(args, records)
    if args.stage in {"vqa", "all"}:
        stage_vqa(args, records)
    if args.stage in {"rewrite", "all"}:
        stage_rewrite(args, records)
    if args.stage in {"final", "all"}:
        return stage_final(args, config, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
