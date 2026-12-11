"""Export the paper's matched test split from its frozen inputs and scoring roster."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lsda_gca.io_utils import file_hash, read_json, write_json
from offline_eval.checklist import Checklist

ITEM_COUNTS = {"presence": 2426, "cultural_feature": 3447, "relation": 863}


def export_benchmark(prompts_path, baseline_path, checklist_path, roster_path, out):
    scores = defaultdict(Counter)
    with roster_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            scores[row["arm"]][row["pid"]] += 1
    ids = set(scores["full"])
    if len(scores) != 9 or len(ids) != 537 or any(
        set(counts) != ids or max(counts.values()) != 1 for counts in scores.values()
    ):
        raise ValueError("Expected nine methods covering the same 537 unique scene IDs")

    prompts = [p for p in read_json(prompts_path) if p["id"] in ids]
    if len(prompts) != len(ids) or {p["id"] for p in prompts} != ids:
        raise ValueError("Prompt coverage differs from the matched test split")
    baseline = []
    with baseline_path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row["P_id"] in ids:
                    baseline.append({"id": row["P_id"], "prompt": row["prompt"]})
    if len(baseline) != len(ids) or {p["id"] for p in baseline} != ids:
        raise ValueError("Baseline prompts differ from the matched test split")
    original = read_json(checklist_path)
    # source_ids point to internal files. Keep the scoring and annotation fields.
    items = [
        {key: value for key, value in item.items() if key != "source_ids"}
        for item in original["items"]
        if item["p_id"] in ids
    ]
    presence = Counter(item["p_id"] for item in items if item["kind"] == "presence")
    if (
        Counter(item["kind"] for item in items) != ITEM_COUNTS
        or set(presence) != ids
        or Counter(presence.values()) != {4: 259, 5: 278}
        or len({item["p_id"] for item in items if item["kind"] == "cultural_feature"}) != 537
        or len({(item["p_id"], item["entity_id"]) for item in items
                if item["kind"] == "cultural_feature"}) != 2215
    ):
        raise ValueError("Checklist counts differ from Section 4.2 of the paper")
    payload = {
        "meta": {
            "release": "gcag-test-537-v1",
            "schema_version": original["meta"]["schema_version"],
            "scene_count": len(ids),
            "counts_by_kind": ITEM_COUNTS,
            "parent_checklist_sha256": file_hash(checklist_path),
        },
        "items": items,
    }
    checklist = Checklist.from_payload(payload)
    if len(checklist.items) != len(items) or checklist.warnings:
        raise ValueError(f"Checklist validation failed: {checklist.warnings}")
    write_json(out / "prompts.json", prompts)
    write_json(out / "baseline-prompts.json", sorted(baseline, key=lambda row: row["id"]))
    write_json(out / "checklist.json", payload)
    names = ("prompts.json", "baseline-prompts.json", "checklist.json")
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_hash(out / name)}  {name}\n" for name in names),
        encoding="ascii",
        newline="\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--baseline-prompts", required=True, type=Path)
    parser.add_argument("--checklist", required=True, type=Path)
    parser.add_argument("--roster", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    export_benchmark(args.prompts, args.baseline_prompts, args.checklist, args.roster, args.out)


if __name__ == "__main__":
    main()
