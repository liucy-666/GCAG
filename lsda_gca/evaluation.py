"""Independent VLM VQA over the control campaign.

For each scene under --out: judge the selected image of every arm
(baseline / full / lsda_gca) with the VLM reviewer, grade with the scene
questions, and aggregate per-arm metrics. k independent repetitions per image
(majority vote) to mirror the independent-judging protocol.

usage:
  python tools/vqa_eval.py --out runs/quick10_sd3 --config config_sd3.json \
      [--sids scene_s0001,scene_s0002] [--k 1] [--workers 6] [--tag sd3]
"""
import argparse
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .io_utils import write_json

ARMS = ("baseline", "full", "lsda_gca", "full_select", "generic_rewrite",
        "culture_trip", "sld_adapter")
# The paired primary table stays on the three arms that run on every scene; the
# extended arms are reported from whatever subset they were generated on.
CORE_ARMS = ("baseline", "full", "lsda_gca")
ARM_FILE = {"baseline": "baseline/baseline.json",
            "full": "full/full.json",
            "lsda_gca": "lsda_gca/summary.json",
            "full_select": "full_select/full_select.json",
            "generic_rewrite": "generic_rewrite/generic_rewrite.json",
            "culture_trip": "culture_trip/culture_trip.json",
            "sld_adapter": "sld_adapter/sld_adapter.json"}


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return cfg


def make_reviewer(config, out_root):
    from .clients import configured_client
    from .review import VLMReviewer
    return VLMReviewer(configured_client(config, backoff_path=Path(out_root) / 'api-backoff.json'))


def image_of(out_root, sid, arm):
    path = out_root / sid / ARM_FILE[arm]
    if not path.exists():
        return None
    rec = json.loads(path.read_text(encoding="utf-8"))
    return rec.get("selected_image") or rec.get("image")


def judge_one(job):
    """job = (config, out_root, sid, arm, image, scene, k)"""
    config, out_root, sid, arm, image, scene, k = job
    from .core import grade
    votes, errors = [], []
    for rep in range(k):
        for attempt in range(3):
            try:
                reviewer = make_reviewer(config, out_root)
                reviewed = reviewer(scene, {"image_path": image})
                votes.append(reviewed)
                break
            except Exception as exc:  # transient API issues
                errors.append("%s: %s" % (type(exc).__name__, str(exc)[:160]))
                time.sleep(10 + 20 * attempt)
    if not votes:
        return {"scene_id": sid, "arm": arm, "image": image,
                "ok": False, "errors": errors[-3:]}
    ans = {}
    qids = [q["id"] for q in scene["questions"]]
    for qid in qids:
        yes = sum(1 for v in votes if v.get("answers", {}).get(qid) == "yes")
        ans[qid] = "yes" if yes * 2 > len(votes) else "no"
    score = grade(scene, ans)
    structure = [bool(v.get("structure_ok")) for v in votes]
    return {"scene_id": sid, "arm": arm, "image": image, "ok": len(votes) == k,
            "k": len(votes), "requested_k": k, "votes": votes, "errors": errors, "answers": ans,
            "rate": score["rate"], "all_pass": score["all_pass"],
            "per_entity": score["entities"], "relations": score["relations"],
            "structure_ok": sum(structure) * 2 > len(structure)}


def aggregate_results(rows):
    """Primary means compare the same completed scenes across all three arms."""
    complete = {a: {r['scene_id'] for r in rows if r['arm'] == a and r['ok']}
                for a in CORE_ARMS}
    paired = set.intersection(*(complete[a] for a in CORE_ARMS))
    def collect(scope):
        result = {}
        for arm in ARMS:
            selected = [r for r in rows if r['arm'] == arm and r['ok']
                        and (scope is None or r['scene_id'] in scope)]
            if not selected:
                result[arm] = {'n': 0}
                continue
            result[arm] = {
                'n': len(selected), 'mean_rate': sum(r['rate'] for r in selected) / len(selected),
                'all_pass_rate': sum(r['all_pass'] for r in selected) / len(selected),
                'structure_ok_rate': sum(r['structure_ok'] for r in selected) / len(selected),
                'per_scene': {r['scene_id']: {k: r[k] for k in ('rate','all_pass','structure_ok')}
                              for r in selected}}
        return result
    return {'aggregate': collect(paired), 'available_aggregate': collect(None),
            'paired_scenes': sorted(paired), 'paired_n': len(paired)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--sids", default=None)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.k < 1 or args.k % 2 == 0:
        ap.error('k must be a positive odd integer')

    out_root = Path(args.out).resolve()
    config = load_config(args.config)
    if args.sids:
        sids = [s.strip() for s in args.sids.split(",") if s.strip()]
    else:
        sids = sorted({p.parent.name for p in out_root.glob("*/scene.json")})

    jobs = []
    for sid in sids:
        scene_path = out_root / sid / "scene.json"
        if not scene_path.exists():
            print(json.dumps({"skip": sid, "why": "no scene.json"}), flush=True)
            continue
        scene = json.loads(scene_path.read_text(encoding="utf-8"))
        for arm in ARMS:
            image = image_of(out_root, sid, arm)
            if image is None or not Path(image).exists():
                print(json.dumps({"skip": sid + "/" + arm, "why": "no image"}), flush=True)
                continue
            jobs.append((config, out_root, sid, arm, image, scene, args.k))

    print(json.dumps({"vqa_jobs": len(jobs), "sids": len(sids),
                      "k": args.k, "workers": args.workers}), flush=True)
    rows, failed = [], 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(judge_one, job): job for job in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                row = fut.result()
            except Exception:
                traceback.print_exc()
                failed += 1
                continue
            rows.append(row)
            print(json.dumps({"vqa": row["scene_id"] + "/" + row["arm"],
                              "ok": row["ok"],
                              "rate": None if not row["ok"] else round(row["rate"], 3)}),
                  flush=True)

    aggregates = aggregate_results(rows)
    agg = aggregates['aggregate']
    expected = {(sid, arm) for sid in sids for arm in CORE_ARMS}
    completed = {(r['scene_id'], r['arm']) for r in rows if r['ok']}
    incomplete = sorted(expected - completed)
    payload = {"version": "vqa-control-v2-complete-repetitions", "tag": args.tag,
               "out": str(out_root), "config": args.config,
               "k": args.k, "scenes": sids,
               "aggregate": agg, "available_aggregate": aggregates["available_aggregate"],
               "paired_scenes": aggregates["paired_scenes"], "paired_n": aggregates["paired_n"], "rows": rows,
               "failed": len(incomplete), "incomplete_scene_arms": incomplete, "worker_exceptions": failed,
               "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(out_root / "vqa_eval.v2.json", payload)

    print("== SUMMARY ==")
    for arm in ARMS:
        a = agg[arm]
        print(json.dumps({"arm": arm,
                          "n": a.get("n"),
                          "mean_rate": None if not a.get("n") else round(a["mean_rate"], 4),
                          "all_pass_rate": None if not a.get("n") else round(a["all_pass_rate"], 4),
                          "structure_ok_rate": None if not a.get("n") else round(a["structure_ok_rate"], 4)}))
    return 1 if payload["failed"] else 0


