"""Recompute the two headline runs from their final EMA, queue, control traces and video PTS."""

import csv
import json
from collections import defaultdict

from analyze_rt_wam import load_ema
from report_effect import checked_training
from verify_semantic_eval import verify

from nomoswam.config import BENCH, ROOT, RUNS, config, digest, read
from nomoswam.data.manifest import load_manifest
from nomoswam.evaluation.metrics import task_rate
from nomoswam.orchestration import store
from nomoswam.semantic.rt_wam import file_sha256

OUTPUT = ROOT / "docs/data"


def collect(bench):
    recipe = config("experiment/" + ("effect" if bench == "libero" else "robotwin_wam"))
    folder = RUNS / "experiments" / recipe["name"]
    doc = load_manifest(bench, 100)
    meta = read(folder / "progress.json")
    tag = read(folder / "selection.json")["id"]
    jid = read(folder / "full.json")[tag]
    job = store.job(jid)
    registered, export = store.models()[tag]
    if (
        registered != meta
        or meta["manifest"] != doc["hash"]
        or job["checkpoints"] != [tag]
        or job["benchmark"] != bench
        or job["seed"] != 42
        or job["instruction"] != "unseen"
    ):
        raise ValueError(f"Incorrect selection or protocol for {tag}")
    if bench == "libero":
        if checked_training(recipe) != jid:
            raise ValueError("LIBERO selection changed")
    else:
        _, checked = load_ema(doc, False)
        if checked["checkpoint"] != tag or meta["wam_policy"]["release"] != recipe["release"]:
            raise ValueError("RoboTwin selection changed")
    audit = verify(jid)
    rows = store.episodes(jid)
    report = read(RUNS / "evaluations" / jid / "summary.json")
    stats = report["models"]["A"]
    groups = defaultdict(list)
    for r in rows:
        groups[r["suite"], r["task"]].append(r["success"])
    counts = []
    for (suite, task), group in sorted(groups.items()):
        if len(group) != job["trials"]:
            raise ValueError("Unbalanced task counts")
        counts.append((bench, suite, task, sum(group), len(group)))
    suites = {}
    for suite in BENCH[bench]["suites"]:
        group = [r for r in rows if r["suite"] == suite]
        suites[suite] = {**task_rate(group, "success"), "successes": sum(r["success"] for r in group)}
    if bench == "robotwin" and stats["suites"] != suites:
        raise ValueError("Suite totals disagree")
    total = sum(r["success"] for r in rows)
    if abs(stats["success"] - total / len(rows)) > 1e-10:
        raise ValueError("Rollouts and summary disagree")
    return {
        "checkpoint": tag,
        "policy_sha256": file_sha256(export / "policy.pt"),
        "train_episodes": len(doc["train"]),
        "manifest": doc["hash"],
        "evaluation_seed": job["seed"],
        "job": jid,
        "episodes_sha256": digest(rows),
        "successes": total,
        "episodes": len(rows),
        "rate": total / len(rows),
        "task_ci": stats["ci"],
        "suites": suites,
        "steps": audit["steps"],
        "video_frames": audit["video_frames"],
        "expert_restarts": audit.get("expert_restarts", 0),
        "p50_ms": stats["p50"],
        "p95_ms": stats["p95"],
    }, counts


def main():
    results, tasks = {}, []
    for bench in ("libero", "robotwin"):
        results[bench], rows = collect(bench)
        tasks.extend(rows)
        print(bench, results[bench]["successes"], results[bench]["episodes"], flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "benchmarks.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    with (OUTPUT / "benchmark_tasks.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("benchmark", "suite", "task", "successes", "trials"))
        writer.writerows(tasks)


if __name__ == "__main__":
    main()
