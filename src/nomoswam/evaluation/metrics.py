from collections import defaultdict

import numpy as np

from nomoswam.config import EVAL, TRAIN


def interval(values, seed=2026):
    """Cluster bootstrap. Input is one equally weighted observation per task."""
    values = np.array(values, dtype=float)
    if len(values) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (5000, len(values)), replace=True).mean(axis=1)
    return np.round(np.quantile(means, [0.025, 0.975]), 6).tolist()


def gate(rows):
    out = {}
    for key in ("action_win", "prompt_win"):
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["task"]].append(row[key])
        scores = [np.mean(v) for v in grouped.values()]
        low, high = interval(scores)
        rate = float(np.mean(scores))
        out[key] = {
            "rate": rate,
            "ci": [low, high],
            "pass": bool(low is not None and low > 0.5 and rate >= TRAIN["min_gate"]),
        }
    out["passed"] = all(x["pass"] for x in out.values())
    return out


def task_rate(rows, field):
    groups = defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            groups[row["task"]].append(float(row[field]))
    means = [np.mean(v) for v in groups.values()]
    return {
        "tasks": len(groups),
        "n": sum(map(len, groups.values())),
        "rate": float(np.mean(means)) if means else None,
        "ci": interval(means),
    }


def semantic_gate(rows):
    stats = task_rate(rows, "semantic_win")
    low = stats["ci"][0]
    stats["passed"] = low is not None and low > 0.5 and stats["rate"] >= TRAIN["min_gate"]
    return stats


def compare(rows):
    """Missing arms are never failures. Only paired rows enter the A/B delta."""
    table = defaultdict(dict)
    for r in rows:
        group = table[(r["suite"], r["task"], r["trial"])]
        if r["arm"] in group:
            raise ValueError("Duplicate result for the same trial and arm")
        group[r["arm"]] = r
    perf = defaultdict(list)
    latencies = defaultdict(list)
    pairs = defaultdict(list)
    paired_outcomes = defaultdict(list)
    by_suite = defaultdict(lambda: defaultdict(list))
    for (suite, task, _), group in table.items():
        for arm, row in group.items():
            perf[(arm, suite, task)].append(row["success"])
            latencies[arm].extend(row.get("latency", []))
        if "A" in group and "B" in group:
            a, b = group["A"], group["B"]
            if a.get("render_size") != b.get("render_size"):
                raise ValueError("Mismatched A/B rendering resolution")
            if any(
                a.get(k) != b.get(k)
                for k in ("scene_seed", "instruction", "initial_hash", "layout_hash", "observation_hash")
            ):
                raise ValueError("Mismatched A/B initial state or instruction")
            delta = int(b["success"]) - int(a["success"])
            pairs[task].append(delta)
            paired_outcomes[task].append((a["success"], b["success"]))
            by_suite[suite][task].append(delta)
    scores = {}
    for arm in latencies:
        task_means = defaultdict(list)
        for (side, _, task), v in perf.items():
            if side == arm:
                task_means[task].append(np.mean(v))
        vals = [np.mean(v) for v in task_means.values()]
        timing = latencies[arm]
        side_rows = [r for r in rows if r["arm"] == arm]
        rough = [r["roughness"] for r in side_rows if r.get("roughness") is not None]
        # Average pairwise squared distance in standardized state space, in O(n).
        successful = defaultdict(list)
        for r in side_rows:
            if r["success"] and r.get("path"):
                successful[(r["suite"], r["task"])].append(r["path"])
        distances = [
            float(np.sqrt(2 * np.var(v, axis=0, ddof=1).mean()))
            for v in successful.values()
            if len(v) > 1
        ]
        scores[arm] = {
            "roughness": float(np.mean(rough)) if rough else None,
            "success_diversity": float(np.mean(distances)) if distances else None,
            "diversity_tasks": len(distances),
            "success": float(np.mean(vals)),
            "ci": interval(vals),
            "p50": float(np.median(timing)) if timing else None,
            "p95": float(np.percentile(timing, 95)) if timing else None,
        }

    def paired(d):
        vals = [np.mean(v) for v in d.values()]
        return {
            "count": sum(map(len, d.values())),
            "gain": float(np.mean(vals)) if vals else None,
            "ci": interval(vals),
        }

    stats = paired(pairs)
    if stats["count"]:
        # A lane can finish one model first. Compute both rates on exactly the paired trials.
        rates = np.mean([np.mean(group, axis=0) for group in paired_outcomes.values()], axis=0)
        stats.update(A=float(rates[0]), B=float(rates[1]))
        ratio = (
            scores["B"]["p95"] / scores["A"]["p95"]
            if scores["A"]["p95"] and scores["B"]["p95"]
            else None
        )
        stats["p95_ratio"] = ratio
        stats["meets_targets"] = bool(
            stats["gain"] >= EVAL["primary_gain_pp"] / 100
            and stats["ci"][0] is not None
            and stats["ci"][0] > 0
            and ratio
            and ratio <= EVAL["max_latency_ratio"]
        )
    return {
        "models": scores,
        "paired": stats,
        "suites": {k: paired(v) for k, v in by_suite.items()},
        "tasks": [
            {"arm": k[0], "suite": k[1], "task": k[2], "n": len(v), "success": float(np.mean(v))}
            for k, v in sorted(perf.items())
        ],
    }
