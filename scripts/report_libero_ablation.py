"""Rebuild matched outcomes, scores and training diagnostics from the registered experiments."""

import argparse
import csv
import json

import numpy as np

from nomoswam.config import BENCH, EVAL, ROOT, RUNS, atomic, config, digest, read
from nomoswam.orchestration import store
from nomoswam.semantic.ablation import IDENTITY, contrast, index_episodes, paired_outcomes, recipe
from nomoswam.semantic.paired import SCENES
from nomoswam.semantic.rt_wam import file_sha256

if __package__:
    from .report_effect import checked_training, matched
    from .verify_semantic_eval import verify
else:
    from report_effect import checked_training, matched
    from verify_semantic_eval import verify


def training_diagnostics(folder, cfg):
    points = {}
    for line in (folder / "metrics.jsonl").read_text().splitlines():
        item = json.loads(line)
        if item["semantic_weight"] != cfg["semantic"] or item["candidates"] != cfg["candidates"]:
            raise ValueError("Training recipe changed")
        # Retries rewind to a saved step. Never double count earlier attempts.
        if points and item["step"] <= next(reversed(points)):
            points = {s: p for s, p in points.items() if s < item["step"]}
        points[item["step"]] = item
    if not points or min(points) != 1 or max(points) != 49700:
        raise ValueError("Incomplete training curve")
    steps = np.array(list(points))
    weights = np.diff(steps, prepend=0)
    if weights.max() > cfg["log_every"] or weights.min() < 1:
        raise ValueError("Missing training interval")
    active = np.array([p["semantic_active"] for p in points.values()])
    if not np.all((active >= 0) & (active <= 1)):
        raise ValueError("Invalid activation rate")
    return {
        "below_threshold": float(np.average(active, weights=weights)),
        "first_1000_steps": float(
            np.average(active, weights=np.diff(np.minimum(steps, 1000), prepend=0))
        ),
        "last_interval": float(active[-1]),
        "train_gpu_hours": sum(
            float(r.split()[-1]) for r in (folder / "compute.tsv").read_text().splitlines()
        ),
    }


def matched_inputs(root):
    keys = ("task", "seed", "noise", "hash", "layout_hash", "observation_hash", "render_size")
    return digest(
        sorted(tuple(r[k] for k in keys) for i in range(SCENES) for r in read(root / f"scene-{i}.json"))
    )


def summarize(plan, arms, suites):
    full = arms["full"]
    result = {}
    for arm, array in arms.items():
        rates = array.mean((1, 2, 3))
        result[arm] = {
            "successes": int(array.sum()),
            "n": array.size,
            "mean": float(rates.mean()),
            "sample_sd": float(rates.std(ddof=1)),
            "suites": {s: float(array[:, i].mean()) for i, s in enumerate(suites)},
        }
    diffs = {arm: contrast(full, values, plan, suites) for arm, values in arms.items() if arm != "full"}
    return {"conditions": result, "full_minus_control": diffs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partial", action="store_true", help="Audit completed runs without publishing final results"
    )
    args = parser.parse_args()
    plan = config("experiment/libero_ablation")
    output = RUNS / "reports/libero-ablation"
    reference = store.job(plan["reference"])
    suites = BENCH["libero"]["suites"]
    cases = sorted(reference["cases"], key=lambda c: (suites.index(c[0]), c[1]))
    trials = EVAL["libero"]["full_trials"]
    if (len(cases), trials, reference["state"], reference["seed"]) != (
        40,
        50,
        "completed",
        plan["eval_seed"],
    ):
        raise ValueError("Expected the fixed 40-task panel")
    if any(sum(s == suite for s, _ in cases) != 10 for suite in suites):
        raise ValueError("Expected ten tasks per suite")
    ref_rows = index_episodes(store.episodes(reference["id"]))
    starts = digest([[*k, *(r[field] for field in IDENTITY)] for k, r in sorted(ref_rows.items())])
    ref_bowls = matched_inputs(RUNS / "evaluations" / reference["id"] / "matched")
    raw = {arm: [] for arm in plan["arms"]}
    records, table = [], []
    for seed in plan["seeds"]:
        for arm in plan["arms"]:
            cfg = recipe(arm, seed)
            folder = RUNS / "experiments" / cfg["name"]
            if args.partial and (
                not (folder / "status.json").exists()
                or read(folder / "status.json")["state"] != "completed"
            ):
                continue
            jid = checked_training(cfg)
            job = store.job(jid)
            if jid != reference["id"] and job.get("reference") != reference["id"]:
                raise ValueError("Unregistered reset source")
            if job["cases"] != reference["cases"] or any(
                job[k] != reference[k]
                for k in (
                    "benchmark",
                    "preset",
                    "trials",
                    "seed",
                    "instruction",
                    "video_stride",
                    "render_size",
                )
            ):
                raise ValueError("Evaluation protocol differs")
            if any(r["job"] == jid for r in records):
                raise ValueError("An evaluation cannot fill multiple cells")
            audit = verify(jid)
            episodes = store.episodes(jid)
            rows = index_episodes(episodes)
            values = paired_outcomes(ref_rows, rows, cases, trials)
            raw[arm].append(values.reshape(len(suites), 10, trials))
            bowls = RUNS / "evaluations" / jid / "matched"
            extra = matched(bowls)
            meta, export = store.models()[job["checkpoints"][0]]
            if meta["seed"] != seed or meta["manifest"] != read(folder / "config.json")["manifest"]:
                raise ValueError("Seed or data mismatch")
            for (suite, task), successes in zip(cases, values, strict=True):
                table.append(
                    (
                        arm,
                        seed,
                        suite,
                        task,
                        int(successes.sum()),
                        trials,
                        " ".join(map(str, np.flatnonzero(~successes))),
                    )
                )
            row = {
                "arm": arm,
                "seed": seed,
                "job": jid,
                "checkpoint": meta["id"],
                "policy_sha256": file_sha256(export / "policy.pt"),
                "config_sha256": digest(cfg),
                "manifest": meta["manifest"],
                "successes": int(values.sum()),
                "n": values.size,
                "episodes_sha256": digest(episodes),
                "steps": audit["steps"],
                "video_frames": audit["video_frames"],
                "suites": {s: n["A"] for s, n in audit["successes"].items()},
                "bowl_triples": extra["all_destinations"],
                "bowl_trials": extra["triples"],
                "bowl_starts_match": matched_inputs(bowls) == ref_bowls,
                "bowl_individual": extra["individual_successes"],
                "bowl_both_succeed": extra["two_successes"],
                "bowl_distinct_paths": extra["distinct_successful_paths"],
                "reset_retries": audit["reset_retries"],
                "training": training_diagnostics(folder, cfg),
            }
            records.append(row)
            atomic(output / (cfg["name"] + ".json"), row)
            print(arm, seed, jid, row["successes"], row["suites"], flush=True)
    report = {"plan": plan, "starts_sha256": starts, "runs": records}
    if args.partial:
        atomic(output / "partial.json", report)
        return
    if len({r["manifest"] for r in records}) != 1 or len({r["policy_sha256"] for r in records}) != len(
        records
    ):
        raise ValueError("Different training data or duplicate policy")
    report.update(summarize(plan, {arm: np.stack(v) for arm, v in raw.items()}, suites))
    atomic(output / "report.json", report)
    dest = ROOT / "docs/data"
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "libero_ablation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (dest / "libero_ablation_tasks.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            (
                "condition",
                "train_seed",
                "suite",
                "task",
                "successes",
                "trials",
                "failed_trials_zero_based",
            )
        )
        writer.writerows(table)
    print(json.dumps(report["full_minus_control"], indent=2))


if __name__ == "__main__":
    main()
