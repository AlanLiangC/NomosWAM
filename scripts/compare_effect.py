"""Paired comparisons. Bootstrap tasks, keeping all resets and training seeds together."""

import argparse
from collections import defaultdict

import numpy as np

from nomoswam.config import RUNS, atomic, read


def pair(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("Missing or unpaired trials")
    diffs = defaultdict(list)
    gains = losses = 0
    for key, before in a.items():
        after = b[key]
        if before["identity"] != after["identity"] or before["noise"] != after["noise"]:
            raise ValueError(f"Unmatched inputs {key}")
        change = int(after["success"]) - int(before["success"])
        diffs[key[0]].append(change)
        gains += int(change > 0)
        losses += int(change < 0)
    x = np.array([[sum(r), len(r)] for r in diffs.values()])
    draw = np.random.default_rng(627).choice(len(x), size=(5000, len(x)))
    resampled = x[draw].sum(1)
    return {
        "count": len(a),
        "wins": gains,
        "losses": losses,
        "gain_pp": 100 * (gains - losses) / len(a),
        "task_ci": np.quantile(100 * resampled[:, 0] / resampled[:, 1], [0.025, 0.975]).tolist(),
    }


def compare(folder):
    plan = read(folder / "plan.json")
    excluded = {tuple(row) for row in read(folder / "excluded.json")}
    summary = read(folder / "summary.json")
    trials = defaultdict(dict)
    seeds = defaultdict(dict)
    baseline = None
    for cfg in plan:
        arm, seed = cfg["arm"], cfg["seed"]
        tag = f"{arm}-{seed}"
        if cfg["semantic"] == 0 and cfg["endpoint"]:
            baseline = arm
        for file in (folder / tag / "rollouts").glob("*.json"):
            item = read(file)
            key = (item["task"], item["trial"])
            if key not in excluded:
                trials[arm][(*key, seed)] = item
        seeds[arm][seed] = summary[tag]["success"]
    if baseline is None:
        raise ValueError("Missing endpoint control")
    report = {}
    for arm, rows in trials.items():
        total = sum(r["success"] for r in rows.values())
        if total != sum(seeds[arm].values()):
            raise ValueError("Stored totals disagree")
        report[arm] = {
            "n": len(rows),
            "success": total,
            "rate": total / len(rows),
            "seeds": seeds[arm],
            "vs": baseline,
            **pair(trials[baseline], rows),
        }
    atomic(folder / "contrasts.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("screen")
    args = parser.parse_args()
    for arm, row in compare(RUNS / "reports" / args.screen).items():
        print(arm, row)
