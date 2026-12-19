"""Replay the first 100 archived formal starts, without modifying the formal job."""

import argparse
import math
import os
import subprocess
import sys
from collections import defaultdict
from types import SimpleNamespace

from nomoswam.config import RUNS, atomic, digest, read
from nomoswam.evaluation.metrics import interval
from nomoswam.orchestration import store
from nomoswam.semantic.rt_pairs import BASE, arm_id, panel, path, run
from nomoswam.semantic.rt_pairs import ROOT as DEVELOPMENT
from nomoswam.semantic.rt_wam import REFERENCE, REPLAN
from nomoswam.semantic.rt_wam_train import location, settings

SOURCE = "2d72074c81754a1a"
ROOT = RUNS / "reports/robotwin-v3/round-42-0"
# Pinned against the old ledger before retiring it. Never reselect scenes by outcome.
STARTS_SHA256 = "e31fb704ef07aef6e956172cb32b7fc3a973df310b4365bfa4441b385f4334f8"


def starts():
    expected = {(t, s, 0) for t, s, _ in panel(True)}
    try:
        job = store.job(SOURCE)
    except KeyError:
        refs = {k: read(path(ROOT / BASE, k)) for k in expected}
        if digest([refs[k] for k in sorted(refs)]) != STARTS_SHA256:
            raise ValueError("Archived first-round identities changed") from None
        return refs
    if (job["benchmark"], job["preset"], job["seed"], job["instruction"], job["checkpoints"][0]) != (
        "robotwin",
        "full",
        42,
        "unseen",
        BASE,
    ):
        raise ValueError("Unexpected reference protocol")
    refs = {}
    for r in store.episodes(SOURCE):
        if r["arm"] != "A" or r["trial"] != 0:
            continue
        key = r["task"], r["suite"], 0
        if (
            key in refs
            or key not in expected
            or not 4300000 <= r["scene_seed"] < 4300100
            or not r["initial_hash"]
            or not r["instruction"]
            or type(r["success"]) is not bool
            or not 0 < r["steps"] <= r["limit"]
            or (not r["success"] and r["steps"] != r["limit"])
        ):
            raise ValueError(f"Invalid reference {key}")
        row = {k: r[k] for k in ("task", "suite", "trial", "success", "steps", "limit")}
        row.update(
            identity={k: r[k] for k in ("scene_seed", "initial_hash", "instruction")},
            source=r["id"],
            seed=42,
            checkpoint=BASE,
        )
        refs[key] = row
    if refs.keys() != expected or digest([refs[k] for k in sorted(refs)]) != STARTS_SHA256:
        raise ValueError("Need the entire first round")
    return refs


def summarize(root, seed, cases, reference, selected):
    arms = [arm_id(model, REPLAN) for model in (reference, selected)]
    pairs = []
    for case in cases:
        source = read(path(root / BASE, case))
        start = (seed + 1 + (0 if seed == 42 else 10000)) * 100000 + case[2] * 100
        identity = source["identity"]
        if (
            (source["task"], source["suite"], source["trial"]) != tuple(case)
            or source["seed"] != seed
            or not start <= identity["scene_seed"] < start + 100
            or not identity["initial_hash"]
            or not identity["instruction"]
        ):
            raise ValueError(f"Invalid source scene for {case}")
        rows = [read(path(root / arm, case)) for arm in arms]
        for arm, r in zip(arms, rows, strict=True):
            if (
                (r["task"], r["suite"], r["trial"]) != tuple(case)
                or r["identity"] != source["identity"]
                or r["limit"] != source["limit"]
                or r["seed"] != seed
                or r["checkpoint"] != arm
                or type(r["success"]) is not bool
                or not 0 < r["steps"] <= r["limit"]
                or (not r["success"] and r["steps"] != r["limit"])
                or len(r["latency_ms"]) != math.ceil(r["steps"] / REPLAN)
                or not all(0 < ms < math.inf for ms in r["latency_ms"])
            ):
                raise ValueError(f"Incomplete or mismatched rollout for {arm} {case}")
        pairs.append((case[0], case[1], *(int(r["success"]) for r in rows)))

    def stats(rows):
        by_task = defaultdict(list)
        for task, _, a, b in rows:
            by_task[task].append(b - a)
        return {
            "pairs": len(rows),
            "reference": sum(a for _, _, a, _ in rows),
            "full": sum(b for _, _, _, b in rows),
            "gained": [f"{t}/{s}" for t, s, a, b in rows if b > a],
            "lost": [f"{t}/{s}" for t, s, a, b in rows if b < a],
            "both_failed": [f"{t}/{s}" for t, s, a, b in rows if not (a or b)],
            "ci": interval([sum(x) / len(x) for x in by_task.values()]),
        }

    return {
        "arms": arms,
        "seed": seed,
        "overall": stats(pairs),
        "suites": {s: stats([r for r in pairs if r[1] == s]) for s in sorted({r[1] for r in pairs})},
    }


def report(selected):
    check = read(ROOT / "plan.json")
    archived = starts()
    if (
        check["candidate"] != selected
        or check["source"] != SOURCE
        or check["reference"] != REFERENCE
        or len(check["cases"]) != 100
        or {tuple(c) for c in check["cases"]} != archived.keys()
        or any(read(path(ROOT / BASE, case)) != row for case, row in archived.items())
    ):
        raise ValueError("Invalid confirmation panel")
    summary = {"confirmation": summarize(ROOT, 42, check["cases"], REFERENCE, selected)}
    seed = settings(False)["panel"]["seed"]
    pilot = read(location(settings(True)) / "selection.json")["id"]
    for name, model in [("development", REFERENCE), ("development_vs_pilot", pilot)]:
        summary[name] = summarize(DEVELOPMENT / str(seed), seed, panel(True), model, selected)
    atomic(ROOT.parent / "final-pairs.json", summary)
    for name, result in summary.items():
        print(name, result["overall"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=range(8))
    parser.add_argument("--report", action="store_true", help="Only verify and summarize existing pairs")
    args = parser.parse_args()
    folder = location(settings(False))
    selected = read(folder / "selection.json")["id"]
    if selected != read(folder / "heldout.json")["checkpoint"]:
        raise ValueError("Missing final validation")
    if args.report:
        return report(selected)
    plan = ROOT / "plan.json"
    if args.rank is not None:
        spec = read(plan)
        if selected != spec["candidate"]:
            raise ValueError("Model changed during replay")
        model = REFERENCE if args.rank < 4 else selected
        assigned = spec["cases"][args.rank % 4 :: 4]
        opts = SimpleNamespace(checkpoint=model, replan=REPLAN, seed=42, blend=False)
        run(opts, args.rank, root=ROOT, assigned=assigned, preset="full")
        return

    refs = starts()
    # Alternate long and short groups across the 12 lanes in each arm.
    ordered = sorted(refs, key=lambda k: (-refs[k]["limit"], k))
    cases = []
    for i in range(0, len(ordered), 12):
        group = ordered[i : i + 12]
        cases.extend(group if i % 24 == 0 else reversed(group))
    spec = {
        "candidate": selected,
        "source": SOURCE,
        "reference": REFERENCE,
        "cases": [list(c) for c in cases],
    }
    with store.lease():
        if plan.exists() and read(plan) != spec:
            raise ValueError("Other results occupy this directory")
        atomic(plan, spec)
        for case, row in refs.items():
            target = path(ROOT / BASE, case)
            if target.exists() and read(target) != row:
                raise ValueError("Reference changed")
            atomic(target, row)
        jobs = [
            subprocess.Popen(
                [sys.executable, "-u", __file__, "--rank", str(rank)],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(rank)},
            )
            for rank in range(8)
        ]
        codes = [job.wait() for job in jobs]
        if any(codes):
            raise RuntimeError(codes)
    report(selected)


if __name__ == "__main__":
    main()
