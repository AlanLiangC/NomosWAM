"""Verify one full Semantic Alignment run without any reference model or historical ledger."""

import csv

import torch

from nomoswam.config import EVAL, RUNS, atomic, config, digest, read
from nomoswam.data.manifest import load_manifest, task_labels
from nomoswam.orchestration import store
from nomoswam.semantic.data import TASKS, partition
from nomoswam.semantic.paired import BOWLS, SCENES, summary

if __package__:
    from .verify_semantic_eval import verify
else:
    from verify_semantic_eval import verify


def checked_training(cfg):
    doc = load_manifest("libero", 100)
    folder = RUNS / "experiments" / cfg["name"]
    status = read(folder / "status.json")
    record = read(folder / "progress.json")
    _, steps = partition(doc["train"], cfg["gpus"], cfg["batch"] // cfg["gpus"])
    expected = steps * cfg["epochs"]
    if status["state"] != "completed" or record["step"] != record["total"] or record["step"] != expected:
        raise ValueError("Training or evaluation not complete")
    ckpt = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
    if ckpt["config"] != cfg or ckpt["manifest"] != doc["hash"] or ckpt["step"] != expected:
        raise ValueError("Inconsistent training artifact")
    tag = record["id"]
    meta, path = store.models()[tag]
    if meta["step"] != expected or meta["manifest"] != doc["hash"] or status["checkpoint"] != tag:
        raise ValueError("Wrong selected checkpoint")
    policy = torch.load(path / "policy.pt", map_location="cpu", weights_only=True)
    if set(policy) != {k.removeprefix("policy.") for k in ckpt["ema"] if k.startswith("policy.")}:
        raise ValueError("Invalid policy export")
    if not all(
        torch.equal(x, ckpt["ema"]["policy." + k]) and torch.isfinite(x).all() for k, x in policy.items()
    ):
        raise ValueError("Export differs from training EMA")
    if read(folder / "selection.json")["id"] != tag or read(folder / "full.json")[tag] != status["job"]:
        raise ValueError("Inconsistent evaluation ledger")
    if store.job(status["job"])["checkpoints"] != [tag]:
        raise ValueError("Wrong policy in evaluation")
    return status["job"]


def matched(root):
    scenes = [read(root / f"scene-{i}.json") for i in range(SCENES)]
    expected = {(task, k) for task in BOWLS for k in range(2)}
    if len({rows[0]["seed"] for rows in scenes if rows}) != SCENES:
        raise ValueError("Missing or duplicated matched scene")
    for rows in scenes:
        if (
            len(rows) != 6
            or {(r["task"], r["noise"]) for r in rows} != expected
            or len({r["seed"] for r in rows}) != 1
            or any(r["render_size"] != EVAL["libero"]["render_size"] for r in rows)
            or any(not all(r[k] for k in ("hash", "layout_hash", "observation_hash")) for r in rows)
        ):
            raise ValueError("Incomplete matched check")
    report = summary(scenes)
    if report != read(root / "summary.json"):
        raise ValueError("Inconsistent matched scores")
    report["individual_successes"] = sum(r["success"] for scene in scenes for r in scene)
    return report


def check_recovery(folder, jid, rows):
    attempt = folder / "attempt-1"
    if not (attempt / "manifest.json").is_file():
        return None
    log = read(attempt / "manifest.json")
    saved = set(log["committed_ids"])
    original = [r for r in rows.values() if r["id"] in saved]
    if log["jid"] != jid or digest(original) != log["row_hash"]:
        raise ValueError("The original committed trials changed on restart")
    pending = set(log["pending"])
    if pending.intersection(saved) or not pending.issubset({r["id"] for r in rows.values()}):
        raise ValueError("Invalid recovery set")
    matched_traces = 0
    differences = []
    for eid, files in log["pending"].items():
        if "trace.json" in files:
            before = read(attempt / eid / "trace.json")
            after = read(RUNS / "evaluations" / jid / eid / "trace.json")
            if all(before[k] == after[k] for k in ("actions", "states", "video_steps")):
                matched_traces += 1
            else:
                differences.append(eid)
    return {
        "preserved": len(saved),
        "pending_archived": len(pending),
        "identical_replays": matched_traces,
        "different_replays": differences,
    }


def main():
    cfg = config("experiment/effect")
    jid = checked_training(cfg)
    verification = verify(jid)
    folder = RUNS / "reports" / cfg["name"]
    folder.mkdir(exist_ok=True, parents=True)
    rows = {(r["task"], r["trial"]): r for r in store.episodes(jid)}
    trials = EVAL["libero"]["full_trials"]
    expected = {(task, trial) for task in TASKS for trial in range(trials)}
    if rows.keys() != expected or any(r["arm"] != "A" for r in rows.values()):
        raise ValueError("Incomplete single-policy 40-task protocol")
    checks = matched(RUNS / "evaluations" / jid / "matched")
    recovery = check_recovery(folder, jid, rows)
    labels = task_labels("libero")
    counts = {t: sum(rows[t, i]["success"] for i in range(trials)) for t in TASKS}
    suites = {
        suite: sum(n for t, n in counts.items() if t.split("/")[0] == suite)
        for suite in verification["successes"]
    }
    if suites != {k: v["A"] for k, v in verification["successes"].items()}:
        raise ValueError("Suite totals disagree")
    with (folder / "tasks.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["任务", "指令", "成功", "总数", "成功率"])
        for task, count in counts.items():
            w.writerow([task, labels[task], count, trials, f"{count / trials:.2%}"])
    result = {
        "experiment": cfg["name"],
        "checkpoint": store.job(jid)["checkpoints"][0],
        "verification": verification,
        "recovery": recovery,
        "successes": sum(counts.values()),
        "trials": len(rows),
        "matched": checks,
        "suites": suites,
        "tasks": counts,
    }
    atomic(folder / "results.json", result)
    print(f"{sum(counts.values())}/{len(rows)} ({sum(counts.values()) / len(rows):.2%})", suites)
    print(checks)
    print("Recovery", recovery)


if __name__ == "__main__":
    main()
