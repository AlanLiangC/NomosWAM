"""Only compare fully covered RoboTwin rounds, including both policies on every start."""

import argparse
import time
from collections import defaultdict

from nomoswam.config import BENCH, RUNS, atomic, config, read
from nomoswam.data.manifest import tasks
from nomoswam.evaluation.metrics import compare
from nomoswam.orchestration import store
from nomoswam.semantic.rt_pairs import TASKS


def covered_rounds(job, rows):
    if (
        job["benchmark"] != "robotwin"
        or job["preset"] != "full"
        or len(job["checkpoints"]) != 2
        or job["cases"] != [[s, t] for s in BENCH["robotwin"]["suites"] for t in tasks("robotwin")]
    ):
        raise ValueError("Expected full RoboTwin A/B")
    expected = {(s, t, a) for s, t in job["cases"] for a in "AB"}
    by_trial = defaultdict(dict)
    for r in rows:
        key = (r["suite"], r["task"], r["arm"])
        group = by_trial[r["trial"]]
        if (
            key in group
            or key not in expected
            or not 0 <= r["trial"] < job["trials"]
            or not 0 < r["steps"] <= r["limit"]
            or (not r["success"] and r["steps"] != r["limit"])
            or not r["initial_hash"]
            or not r["instruction"]
            or type(r["success"]) is not bool
            or not 0 <= r["scene_seed"] - (job["seed"] + 1) * 100000 - r["trial"] * 100 < 100
        ):
            raise ValueError("Invalid formal episode")
        group[key] = r
    covered = []
    for i in range(job["trials"]):
        if by_trial[i].keys() != expected:
            break
        covered.extend(by_trial[i].values())
    return covered


def summarize(job, rows):
    complete = covered_rounds(job, rows)
    if not complete:
        return None
    summary = compare(complete)
    by_key = {(r["suite"], r["task"], r["trial"], r["arm"]): r for r in complete}
    outcomes = defaultdict(list)
    panels = defaultdict(list)
    for (suite, task, trial, arm), a in by_key.items():
        if arm != "A":
            continue
        b = by_key[suite, task, trial, "B"]
        if a["limit"] != b["limit"]:
            raise ValueError("Mismatched A/B time limits")
        result = int(a["success"]), int(b["success"])
        outcomes[suite].append(result)
        panels["pilot" if task in TASKS else "other"].append(result)

    def counts(pairs):
        diffs = [b - a for a, b in pairs]
        return {
            "count": len(pairs),
            "successes": {arm: sum(pair[idx] for pair in pairs) for idx, arm in enumerate("AB")},
            "wins": diffs.count(1),
            "losses": diffs.count(-1),
            "ties": diffs.count(0),
        }

    for suite, pairs in outcomes.items():
        summary["suites"][suite].update(counts(pairs))
    stats = summary["paired"]
    stats.update(counts([pair for pairs in outcomes.values() for pair in pairs]))
    if job["state"] != "completed":
        stats.pop("meets_targets")
    return {
        "job": job["id"],
        "checkpoints": job["checkpoints"],
        "observed": len(rows),
        "rounds": len(complete) // (2 * len(job["cases"])),
        "total_rounds": job["trials"],
        "paired": stats,
        "suites": summary["suites"],
        "task_groups": {name: counts(pairs) for name, pairs in panels.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job")
    p.add_argument("--watch", action="store_true", help="Refresh until the evaluation stops")
    args = p.parse_args()
    if args.job:
        jid = args.job
    else:
        experiment = RUNS / "experiments" / config("experiment/robotwin_recovery")["name"]
        jid = read(experiment / "full.json")[read(experiment / "selection.json")["id"]]
    previous = 0
    while True:
        job = store.job(jid)
        active = job["state"] in ("queued", "running")
        if active and previous and job["done"] < (previous + 1) * len(job["cases"]) * 2:
            time.sleep(60)
            continue
        report = summarize(job, store.episodes(jid))
        if not report:
            print(f"Waiting for round 1. {job['done']} / {job['total']} episodes recorded.")
        elif report["rounds"] != previous or not active:
            previous = report["rounds"]
            atomic(RUNS / "evaluations" / jid / "covered.json", report)
            print(f"{jid} · 完整轮次 {previous}/{job['trials']} · 已记录 {report['observed']} 局")
            for name, stats in [*report["suites"].items(), ("合计", report["paired"])]:
                a, b = (stats["successes"][arm] for arm in "AB")
                low, high = stats["ci"]
                print(
                    f"{name} · A {a}/{stats['count']} · B {b}/{stats['count']} · "
                    f"新增 {stats['wins']} 胜，丢失 {stats['losses']} 胜 · "
                    f"差值 {stats['gain'] * 100:+.2f} 个百分点，"
                    f"95% 区间 [{low * 100:+.2f}, {high * 100:+.2f}]"
                )
            for key, label in (("pilot", "短测覆盖的 12 项"), ("other", "其余 38 项")):
                group = report["task_groups"][key]
                a, b = (group["successes"][arm] for arm in "AB")
                print(f"{label} · A {a}/{group['count']} · B {b}/{group['count']}")
        if not active and job["state"] != "completed":
            raise SystemExit(f"Evaluation {jid} stopped ({job['state']}). {job['error']}")
        if not args.watch or not active:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
