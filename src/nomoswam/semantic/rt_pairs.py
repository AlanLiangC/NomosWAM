"""Small, restartable real-scene comparison before committing to a full RoboTwin run."""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Lock

import numpy as np

from nomoswam.config import BENCH, RUNS, atomic, config, read
from nomoswam.data.manifest import tasks as benchmark_tasks
from nomoswam.orchestration import store

BASE = "robotwin-semantic-effect-seed42-s1-0086420"
ROOT = RUNS / "reports/robotwin-v3/development"
TASKS = (
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "stack_blocks_two",
    "handover_block",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "beat_block_hammer",
    "lift_pot",
    "press_stapler",
    "adjust_bottle",
    "click_alarmclock",
)


def registered(checkpoint):
    """The historical gate policy is kept for replay, outside the active model catalog."""
    models = store.models()
    if checkpoint == BASE and checkpoint not in models:
        directory = ROOT / "reference"
        meta = read(directory / "meta.json")
        if meta["id"] != BASE or not (directory / "policy.pt").is_file():
            raise ValueError("Invalid reference policy for the RoboTwin development panel")
        return meta, directory
    return models[checkpoint]


def panel(all_tasks=False):
    if all_tasks:
        names = benchmark_tasks("robotwin")
        if len(set(names)) != 50 or len(names) != 50 or not set(TASKS).issubset(names):
            raise ValueError("Expected the complete 50-task RoboTwin suite")
        return [(t, s, i) for i, t in enumerate(names) for s in BENCH["robotwin"]["suites"]]
    return [
        (task, suite, i * 2 + j)
        for i, task in enumerate(TASKS)
        for suite in BENCH["robotwin"]["suites"]
        for j in range(2)
    ]


def path(folder, case):
    task, suite, trial = case
    return folder / f"{task}-{suite}-{trial}.json"


def arm_id(model, replan, blend=False):
    if blend:
        if replan != 10:
            raise ValueError("Smoothing requires a 10-tick overlap")
        return f"{model}-overlap"
    return model if replan == 20 else f"{model}-replan{replan}"


def run(args, rank, *, root=None, assigned=None, preset="dev"):
    """Evaluate assigned paired starts, or the default development shard."""
    import torch

    from nomoswam.evaluation.client import Simulator, scene
    from nomoswam.evaluation.worker import Policy, Text, checked_reset

    torch.set_num_threads(1)
    root = ROOT / str(args.seed) if root is None else root
    ref_dir = root / BASE
    arm = arm_id(args.checkpoint, args.replan, args.blend)
    if assigned is None:
        assigned = panel(args.all_tasks)[rank::8]
    pending = [case for case in assigned if not path(root / arm, case).exists()]
    if not pending:
        return
    from .rt_wam import REFERENCE, Deployment

    policy = (
        Deployment("cuda:0") if args.checkpoint == REFERENCE else Policy(registered(args.checkpoint))
    )
    text, lock = Text("cuda"), Lock()
    config = {"benchmark": "robotwin", "seed": args.seed, "instruction": "unseen", "preset": preset}

    def lane(cases):
        if not cases:
            return
        with closing(Simulator("robotwin")) as sim:
            for case in cases:
                task, suite, trial = case
                cfg = scene(config, suite, task, trial)
                ref = None
                if arm != BASE:
                    ref = read(path(ref_dir, case))["identity"]
                    cfg.update(scene_seed=ref["scene_seed"], fixed_prompt=ref["instruction"])
                begin = time.monotonic()
                obs, ident, _ = checked_reset(sim, cfg, ref)
                with lock:
                    ctx = text("robotwin", ident["instruction"])
                t, limit = 0, int(obs["limit"])
                q = [obs["state"]]
                previous = None
                calls = []
                while t < limit:
                    if args.replan == 24:
                        # CUDA graph buffers are shared by all lanes on the device.
                        with lock:
                            start = time.monotonic()
                            full = policy(
                                obs["images"], obs["state"], ctx, ident["scene_seed"] + t, history=q
                            )
                            calls.append(time.monotonic() - start)
                    else:
                        full = policy(
                            obs["images"], obs["state"], ctx, ident["scene_seed"] + t, history=q
                        )
                    if args.blend:
                        from .rt_policy import overlapping

                        a = overlapping(full, previous)
                        previous = full
                    else:
                        a = full[: args.replan]
                    a = a[: limit - t]
                    obs = sim.request("advance", {"actions": a, "stride": len(a)})
                    t += obs["executed"]
                    if not np.isfinite(obs["states"]).all() or not obs["executed"]:
                        raise ValueError("Invalid simulator state")
                    q.extend(obs["states"])
                    if obs["done"]:
                        break
                if not obs["done"] or (not obs["success"] and t != limit):
                    raise ValueError("Incomplete rollout")
                close = np.diff((np.array(q)[:, [6, 13]] < 0.5).astype(int), axis=0)
                row = {
                    "task": task,
                    "suite": suite,
                    "trial": trial,
                    "seed": args.seed,
                    "identity": ident,
                    "checkpoint": arm,
                    "success": bool(obs["success"]),
                    "steps": t,
                    "limit": limit,
                    "closures": int((close > 0).sum()),
                    "elapsed": time.monotonic() - begin,
                    **({"latency_ms": [1000 * x for x in calls]} if calls else {}),
                }
                atomic(path(root / arm, case), row)
                print(rank, task, suite, trial, t, row["success"], round(row["elapsed"], 1), flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lane, (pending[i::3] for i in range(3))))


def compare(root, checkpoint, spec):
    """Only completed pairs enter the decision. Compare both suite totals separately."""
    rows = []
    for task, suite, trial in panel(spec.get("all_tasks", False)):
        key = (task, suite, trial)
        a, b = [read(path(root / model, key)) for model in (BASE, checkpoint)]
        for r, model in zip((a, b), (BASE, checkpoint)):
            if (
                (r["task"], r["suite"], r["trial"]) != key
                or r["seed"] != spec["seed"]
                or r["checkpoint"] != model
                or type(r["success"]) is not bool
                or not 0 < r["steps"] <= r["limit"]
                or (not r["success"] and r["steps"] != r["limit"])
            ):
                raise ValueError(f"Invalid result for {model} {key}")
        start = (spec["seed"] + 10001) * 100000 + 100 * trial
        ident = a["identity"]
        if (
            a["limit"] != b["limit"]
            or ident != b["identity"]
            or not ident["initial_hash"]
            or not ident["instruction"]
            or not start <= ident["scene_seed"] < start + 100
        ):
            raise ValueError(f"Mismatched scene {key}")
        rows.append((suite, task, int(a["success"]), int(b["success"])))

    def summary(records):
        wins = sum(y > x for _, _, x, y in records)
        losses = sum(y < x for _, _, x, y in records)
        return {
            "pairs": len(records),
            "original": sum(x for _, _, x, _ in records),
            "candidate": sum(y for _, _, _, y in records),
            "wins": wins,
            "losses": losses,
            "net": wins - losses,
        }

    overall = summary(rows)
    suites = {s: summary([r for r in rows if r[0] == s]) for s in BENCH["robotwin"]["suites"]}
    tasks = {t: summary([r for r in rows if r[1] == t]) for t in sorted({r[1] for r in rows})}
    passed = (
        overall["net"] >= spec["min_net_wins"]
        and min(s["net"] for s in suites.values()) >= -spec["max_suite_loss"]
    )
    return {
        "source": BASE,
        "checkpoint": checkpoint,
        "protocol": spec,
        "overall": overall,
        "suites": suites,
        "tasks": tasks,
        "passed": passed,
    }


def gate(cfg, manifest, spec, execution):
    folder = RUNS / "experiments" / cfg["name"]
    actual = read(folder / "config.json")
    progress = read(folder / "progress.json")
    if (
        any(actual[k] != v for k, v in cfg.items())
        or actual["manifest"] != manifest
        or progress["manifest"] != manifest
        or progress["step"] != progress["total"]
        or progress["experiment"] != cfg["name"]
        or store.models()[progress["id"]][0] != progress
    ):
        raise ValueError("Pilot provenance mismatch")
    if execution != "overlap":
        raise ValueError("Unknown deployment controller")
    arm = arm_id(progress["id"], 10, True)
    result = compare(ROOT / str(spec["seed"]), arm, spec)
    if not result["passed"]:
        raise ValueError(f"Paired pilot failed, full training disabled: {result['overall']}")
    return result


def reuse_original(job):
    """Under the supervisor lease, link verified, completed A rows into the paired job."""
    if job["checkpoints"][0] != BASE or len(job["checkpoints"]) != 2 or job["preset"] != "full":
        raise ValueError("Expected the original and candidate in that order")
    _, src = store.models()[BASE]
    ledger = src.parents[1] / "full.json"
    if not ledger.exists():
        return
    old = store.job(read(ledger)[BASE])
    if old["checkpoints"] != [BASE] or any(
        old[k] != job[k]
        for k in ("benchmark", "preset", "cases", "trials", "seed", "instruction", "video_stride")
    ):
        raise ValueError("Source evaluation protocol changed")
    existing = {r["id"] for r in store.episodes(job["id"])}
    root = RUNS / "evaluations"
    count = 0
    for row in store.episodes(old["id"]):
        idx = int(row["id"].split("-")[-1])
        suite, task = job["cases"][idx // job["trials"]]
        eid = f"{job['id']}-{idx * 2:05d}"
        if eid in existing:
            continue
        start = (job["seed"] + 1) * 100000 + row["trial"] * 100
        if (
            row["arm"] != "A"
            or row["task"] != task
            or row["suite"] != suite
            or row["trial"] != idx % job["trials"]
            or not row["initial_hash"]
            or not row["instruction"]
            or not start <= row["scene_seed"] < start + 100
            or row["video_stride"] != job["video_stride"]
            or not 0 < row["steps"] <= row["limit"]
            or (not row["success"] and row["steps"] != row["limit"])
        ):
            raise ValueError(f"Invalid reference rollout {row['id']}")
        origin = root / old["id"] / row["id"]
        target = root / job["id"] / eid
        target.mkdir(parents=True, exist_ok=True)
        for name in ("video.mp4", "trace.json"):
            dest = target / name
            if not dest.exists():
                os.link(origin / name, dest)
            if not dest.samefile(origin / name) or not dest.stat().st_size:
                raise ValueError("Missing reference artifact or conflicting destination")
        store.record(job["id"], idx * 2, dict(row, id=eid, job=job["id"], reused_from=row["id"]))
        count += 1
    print(f"Reused {count} original episodes from {old['id']}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=BASE)
    p.add_argument("--seed", type=int)
    p.add_argument("--all-tasks", action="store_true", help="Use the independent 100-pair panel")
    p.add_argument("--replan", type=int, choices=(10, 20, 24), default=20)
    p.add_argument("--blend", action="store_true")
    p.add_argument("--rank", type=int)
    args = p.parse_args()
    spec = config("experiment/robotwin_recovery")["pilot"]
    if args.all_tasks and args.replan == 24:
        spec = config("experiment/robotwin_wam")["panel"]
    elif args.all_tasks:
        spec = dict(spec, all_tasks=True, seed=1850)
    if args.seed is not None and args.seed != spec["seed"]:
        p.error(f"Use seed {spec['seed']} for this panel")
    args.seed = spec["seed"]
    arm = arm_id(args.checkpoint, args.replan, args.blend)
    if args.rank is not None:
        run(args, args.rank)
        return
    from .rt_wam import REFERENCE

    if args.checkpoint != REFERENCE:
        meta = registered(args.checkpoint)[0]
        if meta["benchmark"] != "robotwin":
            raise ValueError("Expected a RoboTwin policy")
        wam = "wam_policy" in meta
    else:
        wam = True
    if wam != (args.replan == 24):
        p.error("Use --replan 24 for the FastWAM policy and its adapters only")
    with store.lease():
        folder = ROOT / str(args.seed)
        if arm != BASE and any(
            not path(folder / BASE, case).is_file() for case in panel(args.all_tasks)
        ):
            raise ValueError("Run the original policy on all panel starts before testing candidates")
        # A completed panel only needs revalidation and a fresh summary.
        missing = {
            i % 8
            for i, case in enumerate(panel(args.all_tasks))
            if not path(folder / arm, case).is_file()
        }
        procs = [
            subprocess.Popen(
                [sys.executable, "-u", "-m", __spec__.name, *sys.argv[1:], "--rank", str(i)],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)},
            )
            for i in sorted(missing)
        ]
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(codes)
        if arm != BASE:
            result = compare(folder, arm, spec)
            atomic(folder / f"{arm}.json", result)
            print(result, flush=True)


if __name__ == "__main__":
    main()
