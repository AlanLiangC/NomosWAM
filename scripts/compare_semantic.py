"""Compare two stored LIBERO finals, without running new simulation or loading weights."""

import argparse
import json
import os
import time
from pathlib import Path

from nomoswam.config import RUNS, atomic, read
from nomoswam.data.manifest import tasks
from nomoswam.evaluation.metrics import compare
from nomoswam.orchestration import store


def completed(name, wait=False):
    root = RUNS / "experiments" / name
    while True:
        status = read(root / "status.json")
        if status["state"] == "completed":
            break
        if not wait or status["state"] not in ("training", "preparing", "evaluating"):
            raise RuntimeError(f"{name} has no completed final evaluation: {status['state']}")
        os.kill(status["pid"], 0)  # Stop waiting if the training supervisor has exited.
        time.sleep(30)
    cfg = read(root / "config.json")
    final = read(root / "progress.json")
    job = store.job(status["job"])
    if (
        job["state"] != "completed"
        or job["preset"] != "full"
        or job["checkpoints"] != [final["id"]]
        or final["step"] != final["total"]
        or cfg["benchmark"] != "libero"
    ):
        raise ValueError("Expected the full evaluation of one final LIBERO policy")
    rows = store.episodes(job["id"])
    expected = {(t, k) for t in tasks("libero") for k in range(50)}
    if (
        len(rows) != len(expected)
        or {(r["task"], r["trial"]) for r in rows} != expected
        or not all(r["initial_hash"] and r["success"] is not None for r in rows)
    ):
        raise ValueError("Missing, incomplete or duplicate official scenes")
    folder = RUNS / "evaluations" / job["id"] / "matched"
    matched = [r for f in sorted(folder.glob("scene-*.json")) for r in read(f)]
    keys = {
        (r["task"], r["seed"], r["noise"], r["hash"], r.get("layout_hash"), r.get("observation_hash"))
        for r in matched
    }
    if len(keys) != 48 or len(matched) != 48:
        raise ValueError("Missing or duplicate matched trials")
    return {
        "model": final["id"],
        "job": job["id"],
        "rows": rows,
        "protocol": (
            cfg["manifest"],
            job["seed"],
            job["instruction"],
            job["trials"],
            job["render_size"],
        ),
        "matched": read(folder / "summary.json"),
        "keys": keys,
    }


def pair(a, b):
    if a["protocol"] != b["protocol"] or a["keys"] != b["keys"]:
        raise ValueError("Manifest, evaluation protocol or matched initial states differ")
    rows = [dict(r, arm=arm) for arm, data in zip("AB", (a, b)) for r in data["rows"]]
    # compare also verifies scene seeds, text and initial-state hashes for each official trial.
    stats = compare(rows)
    if stats["paired"]["count"] != 2000:
        raise ValueError("All 2,000 official trials must be paired")
    stats["paired"].pop("meets_targets", None)  # The legacy efficiency target is unrelated.
    for arm, data in zip("AB", (a, b)):
        stats["models"][arm].update(model=data["model"], job=data["job"], matched=data["matched"])
        for suite, result in stats["suites"].items():
            outcomes = [r["success"] for r in data["rows"] if r["suite"] == suite]
            result[arm] = sum(outcomes) / len(outcomes)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.baseline == args.candidate:
        parser.error("Supply distinct experiment names")
    candidate = completed(args.candidate, args.wait)
    report = pair(completed(args.baseline), candidate)
    atomic(args.out, report)
    print(json.dumps({k: report[k] for k in ("paired", "suites")}, indent=2))
