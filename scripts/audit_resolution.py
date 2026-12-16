"""Paired rendering diagnostic, no changes to training or official evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

SUITES = ("libero_object", "libero_spatial", "libero_goal", "libero_10")


def worker(job):
    import numpy as np

    from nomoswam.config import PROMPT, RUNS, atomic, read
    from nomoswam.data.manifest import task_labels
    from nomoswam.data.samples import compose, context
    from nomoswam.evaluation.client import Simulator
    from nomoswam.evaluation.worker import Policy, initial
    from nomoswam.semantic.feedback import reset_config
    from nomoswam.semantic.frames import HORIZON

    suite, i, gpu, run, out, count = job

    task = f"{suite}/{i}"
    language = task_labels("libero")[task]
    ctx = context("libero", PROMPT.format(task=language))
    root = RUNS / "experiments" / run
    final = read(root / "progress.json")
    if final["step"] != final["total"]:
        raise ValueError("Requires a finished policy")
    folder = root / "checkpoints" / final["tag"]
    model = Policy((read(folder / "meta.json"), folder), device=f"cuda:{gpu}")
    rows = []
    with closing(Simulator("libero", gpu=gpu)) as sim:
        for size in [256, 512]:
            for j in range(count):
                seed = 3071000000 + SUITES.index(suite) * 10000 + i * 100 + j
                cfg = reset_config(task, language, seed)
                if not cfg["dev"]:
                    raise ValueError("Only independent development scenes are permitted")
                obs = sim.request("reset", dict(cfg, render_size=size))
                layout = obs["layout_hash"]
                key = initial(obs)
                if size == 512 and (rows[j]["hash"], rows[j]["layout_hash"]) != (key, layout):
                    raise RuntimeError("Different initial physics state")
                if obs["instruction"] != language or any(
                    v.shape[:2] != (size, size) for v in obs["images"]
                ):
                    raise RuntimeError("Unexpected simulator condition")
                moves = []
                for step in range(0, cfg["limit"], HORIZON):
                    a = model(compose(obs["images"], "libero"), obs["state"], ctx, seed + step)
                    obs = sim.request("chunk", a)
                    moves.extend(a[: obs["executed"]])
                    if obs["done"]:
                        break
                moves = np.asarray(moves)
                grip = moves[:, 6] > 0
                rows.append(
                    {
                        "seed": seed,
                        "size": size,
                        "task": task,
                        "hash": key,
                        "layout_hash": layout,
                        "steps": len(moves),
                        "success": obs["success"],
                        "closed_first100": float(grip[:100].mean()),
                        "start_speed": float(np.abs(moves[:10, :3]).mean()),
                    }
                )
                atomic(out / f"{i}.json", rows)
            print(task, size, sum(r["success"] for r in rows if r["size"] == size), flush=True)
    return rows


def audit():
    from nomoswam.config import atomic
    from nomoswam.orchestration import store

    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--suites", nargs="+", choices=SUITES, default=["libero_object"])
    args = p.parse_args()
    with store.lease(False) as got:
        if not got:
            raise RuntimeError("Busy GPU lease")
        if not 1 <= args.trials <= 100 or len(set(args.suites)) != len(args.suites):
            raise ValueError("Expected distinct suites and 1 to 100 scenes per task")
        jobs = [
            (
                suite,
                i,
                (10 * k + i) % 8,
                args.run,
                args.out if len(args.suites) == 1 else args.out / suite,
                args.trials,
            )
            for k, suite in enumerate(args.suites)
            for i in range(10)
        ]
        with ThreadPoolExecutor(16) as pool:
            data = [r for task in pool.map(worker, jobs) for r in task]
        result = {}
        for size in [256, 512]:
            g = [v for v in data if v["size"] == size]
            result[str(size)] = {
                "n": len(g),
                "success": sum(v["success"] for v in g),
                "closed_first100": sum(v["closed_first100"] for v in g) / len(g),
            }
        pairs = {k: {v["seed"]: v["success"] for v in data if str(v["size"]) == k} for k in result}
        result["gained"] = sum(y and not pairs["256"][seed] for seed, y in pairs["512"].items())
        result["lost"] = sum(not y and pairs["256"][seed] for seed, y in pairs["512"].items())
        result["by_suite"] = {
            suite: {
                str(size): sum(
                    v["success"] for v in data if v["size"] == size and v["task"].split("/")[0] == suite
                )
                for size in (256, 512)
            }
            for suite in args.suites
        }
        print(result)
        atomic(args.out / "summary.json", dict(result, run=args.run))


if __name__ == "__main__":
    audit()
