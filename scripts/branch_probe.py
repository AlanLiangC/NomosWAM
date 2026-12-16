"""Create a reusable, evaluation-only panel of paired LIBERO interventions."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from nomoswam.config import RUNS, atomic, config, read
from nomoswam.orchestration import store
from nomoswam.semantic.branches import FROZEN, MODES, TRIALS, directory, inventory


def worker(rank, base, proposer):
    import hashlib

    import numpy as np
    import torch

    from nomoswam.data.manifest import task_labels
    from nomoswam.data.samples import compose, normalize
    from nomoswam.evaluation.client import Simulator
    from nomoswam.evaluation.worker import Policy, Text, checked_reset
    from nomoswam.semantic.data import TASKS
    from nomoswam.semantic.feedback import reset_config

    torch.set_num_threads(1)
    policy = Policy(store.models()[proposer])
    labels = task_labels("libero")
    texts = {k: Text()("libero", labels[k]) for k in TASKS[rank::8]}

    def digest(obs):
        return hashlib.sha256(
            obs["state"].tobytes() + b"".join(x.tobytes() for x in obs["images"])
        ).hexdigest()

    def run(task):
        with closing(Simulator("libero")) as sim:
            for trial in range(TRIALS):
                key = f"{task.replace('/', '-')}-{trial}"
                dest = base / f"{key}.npz"
                if dest.is_file():
                    continue
                seed = 3530000000 + 100 * TASKS.index(task) + trial
                cfg = dict(reset_config(task, labels[task], seed), trial=trial)
                obs, identity, _ = checked_reset(sim, cfg, None)
                noise = 42000 + trial
                actions, hashes = [], []
                for step in range(0, cfg["limit"], 10):
                    hashes.append(digest(obs))
                    action = policy(
                        compose(obs["images"], "libero"), obs["state"], texts[task], noise + step
                    )
                    actions.append(action)
                    obs = sim.request("chunk", action)
                    if obs["done"]:
                        break
                first = bool(obs["success"])
                length = step + obs["executed"]
                # Intervene at the first sustained close command, independently of success.
                cut = next(
                    (i for i, a in enumerate(actions) if (a[:, 6] > 0).sum() >= 4),
                    min(5, len(actions) - 1),
                )
                replay, _, _ = checked_reset(sim, cfg, identity)
                if cut:
                    replay = sim.request("chunk", np.concatenate(actions[:cut]))
                if digest(replay) != hashes[cut] or replay.get("done"):
                    raise ValueError(f"Prefix replay diverged at {key}")
                image = compose(replay["images"], "libero")
                state = replay["state"]
                a = actions[cut]
                b = a.copy()
                mode = MODES[trial % len(MODES)]
                if mode == "open":
                    b[:, 6] = -1.0
                elif mode == "side":
                    b[:, 0] = np.clip(b[:, 0] + (0.47 if trial < 3 else -0.47), -1, 1)
                else:
                    b = policy(image, state, texts[task], noise + cut * 10 + 200000)
                for t in range(10 * cut, cfg["limit"], 10):
                    command = (
                        b
                        if t == cut * 10
                        else policy(
                            compose(replay["images"], "libero"), replay["state"], texts[task], noise + t
                        )
                    )
                    replay = sim.request("chunk", command)
                    if replay["done"]:
                        break
                pair = np.stack([a, b])
                controls = normalize(pair, policy.stats["action"], "libero")
                controls[:, :, 6] = -pair[:, :, 6]
                row = {
                    "task": task,
                    "trial": trial,
                    "mode": mode,
                    "seed": seed,
                    "prefix": 10 * cut,
                    "outcomes": [first, bool(replay["success"])],
                    "lengths": [length, t + replay["executed"]],
                    "observation": hashes[cut],
                    "identity": identity,
                    "noise": noise,
                    "proposer": proposer,
                }
                atomic(dest.with_suffix(".json"), row)
                tmp = dest.with_suffix(".part")
                with tmp.open("wb") as f:
                    np.savez(
                        f,
                        rgb=np.stack(np.split(image, 2, 1)),
                        q=normalize(state, policy.stats["state"], "libero"),
                        a=controls,
                        h=cfg["limit"] - 10 * (cut + 1),
                        task=TASKS.index(task),
                        success=row["outcomes"],
                        mode=mode,
                    )
                tmp.replace(dest)
                print(key, mode, row["outcomes"], flush=True)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(run, TASKS[rank::8]))


def main():
    from nomoswam.semantic.data import TASKS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", default=FROZEN)
    parser.add_argument("--rank", type=int, choices=range(8), help=argparse.SUPPRESS)
    parser.add_argument("--proposer", help=argparse.SUPPRESS)
    args = parser.parse_args()
    base = directory(args.panel)
    rows, source = inventory(base, TASKS, allow_partial=args.panel != FROZEN)
    if len(rows) == len(TASKS) * TRIALS:
        print(f"{len(rows)} cached pairs from {source}")
        return
    if args.rank is not None:
        if not args.proposer or (source and args.proposer != source):
            raise ValueError("Proposer mismatch")
        worker(args.rank, base, args.proposer)
        return
    name = config("experiment/effect")["name"]
    proposer = read(RUNS / "experiments" / name / "selection.json")["id"]
    if source and source != proposer:
        raise ValueError("Use a new panel name for a different proposer")
    with store.lease(False) as got:
        if not got:
            raise RuntimeError("GPU busy")
        base.mkdir(exist_ok=True, parents=True)
        workers = []
        for i in range(8):
            with (base / f"gpu{i}.log").open("a") as f:
                workers.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(Path(__file__).resolve()),
                            "--panel",
                            args.panel,
                            "--rank",
                            str(i),
                            "--proposer",
                            proposer,
                        ],
                        env=dict(
                            os.environ,
                            CUDA_VISIBLE_DEVICES=str(i),
                            MUJOCO_EGL_DEVICE_ID=str(i),
                            OPENBLAS_NUM_THREADS="1",
                            OMP_NUM_THREADS="1",
                        ),
                        stdout=f,
                        stderr=f,
                    )
                )
        statuses = [p.wait() for p in workers]
        if any(statuses):
            raise RuntimeError(statuses)
        rows, source = inventory(base, TASKS)
        print(f"{len(rows)} pairs from {source}")


if __name__ == "__main__":
    main()
