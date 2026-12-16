"""Train the same architecture in parallel, then evaluate paired procedural resets."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from nomoswam.config import RUNS, atomic, config, read
from nomoswam.orchestration import store


def train(folder, cfg):
    import torch

    from nomoswam.data.manifest import load_manifest
    from nomoswam.semantic.effect_train import trial
    from nomoswam.semantic.frames import check_protocol

    check_protocol()
    doc = load_manifest("libero", 100)
    episodes = [
        ep
        for task in cfg["tasks"]
        for ep in [e for e in doc["train"] if e["task"] == task][: cfg["episodes_per_task"]]
    ]
    if len(episodes) != len(cfg["tasks"]) * cfg["episodes_per_task"]:
        raise ValueError("Insufficient demonstrations")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    start = time.monotonic()
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        net, history = trial(cfg, doc, episodes, device)
    torch.cuda.synchronize()
    torch.save({"cfg": cfg, "manifest": doc["hash"], "model": net.state_dict()}, folder / "model.tmp")
    (folder / "model.tmp").replace(folder / "model.pt")
    atomic(
        folder / "train.json",
        {
            "cfg": cfg,
            "manifest": doc["hash"],
            "episodes": episodes,
            "history": history,
            "seconds": time.monotonic() - start,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="quick_effect")
    parser.add_argument("--worker", type=int)
    parser.add_argument("--stage", choices=["train", "eval", "both"], default="both")
    args = parser.parse_args()
    opts = config("experiment/" + args.config)
    if opts["tasks"] == "all":
        from nomoswam.data.manifest import tasks

        opts["tasks"] = tasks("libero")
    base = RUNS / "reports" / opts["name"]
    arms = opts.pop("arms")
    seeds = opts.pop("seeds")
    jobs = [dict(opts, arm=name, seed=seed, **patch) for seed in seeds for name, patch in arms.items()]
    if len(jobs) > 8:
        raise ValueError("At most 8 simultaneous trials")
    if args.worker is not None:
        cfg = jobs[args.worker]
        folder = base / f"{cfg['arm']}-{cfg['seed']}"
        folder.mkdir(exist_ok=True, parents=True)
        if args.stage in ("both", "train") and not (folder / "train.json").is_file():
            train(folder, cfg)
        if read(folder / "train.json")["cfg"] != cfg:
            raise ValueError("Changed settings require a new screen name")
        if args.stage in ("both", "eval"):
            evaluate(folder, cfg)
        return
    with store.lease(True) as got:
        if not got:
            raise RuntimeError("GPU busy")
        base.mkdir(exist_ok=True, parents=True)
        if (base / "plan.json").exists() and read(base / "plan.json") != jobs:
            raise ValueError("Screen name already exists")
        atomic(base / "plan.json", jobs)
        started = time.monotonic()
        procs = []
        for i, cfg in enumerate(jobs):
            with (base / f"gpu{i}.log").open("a") as f:
                procs.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(Path(__file__).resolve()),
                            args.config,
                            "--stage",
                            args.stage,
                            "--worker",
                            str(i),
                        ],
                        env=dict(
                            os.environ,
                            CUDA_VISIBLE_DEVICES=str(i),
                            MUJOCO_EGL_DEVICE_ID=str(i),
                            OPENBLAS_NUM_THREADS="1",
                            OMP_NUM_THREADS="1",
                            MKL_NUM_THREADS="1",
                        ),
                        stdout=f,
                        stderr=f,
                    )
                )
        print([p.pid for p in procs], flush=True)
        statuses = [p.wait() for p in procs]
        if any(statuses):
            raise RuntimeError(statuses)
        if args.stage in ("both", "eval"):
            aggregate(base, jobs)
        print("Elapsed", time.monotonic() - started)


def evaluate(folder, cfg):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    from threading import Lock

    import numpy as np
    import torch

    from nomoswam.data.manifest import load_manifest, task_labels
    from nomoswam.data.samples import normalize
    from nomoswam.evaluation.client import Simulator
    from nomoswam.evaluation.worker import checked_reset
    from nomoswam.semantic.data import TASKS, text_table
    from nomoswam.semantic.effect import EffectModel
    from nomoswam.semantic.feedback import commands, reset_config
    from nomoswam.semantic.frames import render

    torch.set_num_threads(1)
    doc = load_manifest("libero", 100)
    payload = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    if payload["manifest"] != doc["hash"] or payload["cfg"] != cfg:
        raise ValueError("Screen model mismatch")
    model = EffectModel(cfg)
    model.load_state_dict(payload["model"])
    model = model.to("cuda", memory_format=torch.channels_last).eval()
    table = text_table("cuda")
    labels = task_labels("libero")
    torch.cuda.synchronize()
    lock = Lock()

    @torch.inference_mode()
    def rollout(task):
        tid = TASKS.index(task)
        with closing(Simulator("libero")) as sim:
            for trial in range(cfg["trials"]):
                file = folder / "rollouts" / f"{tid:02}-{trial:02}.json"
                if file.exists():
                    continue
                seed = cfg["scene_start"] + tid * 100 + trial
                conf = dict(reset_config(task, labels[task], seed), trial=trial)
                obs, key, _ = checked_reset(sim, conf, None)
                # Atomically publish the very first identity for this case. All peers
                # must reproduce it before their first action, never after a failure.
                canonical = folder.parent / "initial" / file.name
                temp = canonical.with_suffix(f".{os.getpid()}.pending")
                atomic(temp, key)
                try:
                    os.link(temp, canonical)
                except FileExistsError:
                    expected = read(canonical)
                    if expected != key:
                        obs, key, _ = checked_reset(sim, conf, expected)
                finally:
                    temp.unlink()
                noise_seed = 42 + 10000 * trial
                flips = 0
                grip = -1
                for step in range(0, conf["limit"], 10):
                    rgb = render(obs["images"])
                    q = normalize(obs["state"], doc["stats"]["state"], "libero")
                    with lock, torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        noise = torch.randn(
                            1,
                            10,
                            7,
                            device="cuda",
                            generator=torch.Generator("cuda").manual_seed(noise_seed + step),
                        )
                        a = (
                            model.policy(
                                torch.as_tensor(rgb, device="cuda")[None],
                                torch.as_tensor(q, device="cuda")[None],
                                table[tid, None],
                                noise,
                            )[0]
                            .float()
                            .cpu()
                            .numpy()
                        )
                    act = commands(a, doc["stats"])
                    obs = sim.request("chunk", act)
                    count = obs["executed"]
                    if not 1 <= count <= 10 or (count < 10 and not obs["done"]):
                        raise RuntimeError("Unexpected trajectory length")
                    g = act[:count, 6]
                    flips += int(np.count_nonzero(np.diff(np.r_[grip, g])))
                    grip = g[-1]
                    if obs["done"]:
                        break
                record = {
                    "task": task,
                    "trial": trial,
                    "identity": key,
                    "flips": flips,
                    "noise": noise_seed,
                    "success": bool(obs["success"]),
                    "steps": step + count,
                }
                atomic(file, record)
                print(task, trial, record["success"], record["steps"], flush=True)

    with ThreadPoolExecutor(min(10, len(cfg["tasks"]))) as pool:
        list(pool.map(rollout, sorted(cfg["tasks"], key=lambda t: not t.startswith("libero_10"))))


def aggregate(base, jobs):
    groups = {}
    reference = {}
    excluded = set()
    records = {}
    for cfg in jobs:
        tag = f"{cfg['arm']}-{cfg['seed']}"
        rows = [read(f) for f in sorted((base / tag / "rollouts").glob("*.json"))]
        indexes = {(x["task"], x["trial"]) for x in rows}
        if indexes != {(t, i) for t in cfg["tasks"] for i in range(cfg["trials"])} or len(rows) != len(
            indexes
        ):
            raise ValueError(f"Missing or duplicate cases for {tag}")
        for r in rows:
            k = (r["task"], r["trial"])
            identity = (r["identity"], r["noise"])
            if reference.setdefault(k, identity) != identity:
                if (
                    base.name != "effect-r1"
                    or any(
                        reference[k][0][v] != r["identity"][v]
                        for v in r["identity"]
                        if v != "observation_hash"
                    )
                    or reference[k][1] != r["noise"]
                ):
                    raise ValueError(f"Reset mismatch {tag} {k}")
                excluded.add(k)
        records[tag] = rows
    atomic(base / "excluded.json", sorted(excluded))
    for tag, rows in records.items():
        rows = [r for r in rows if (r["task"], r["trial"]) not in excluded]
        groups[tag] = {
            "success": sum(r["success"] for r in rows),
            "n": len(rows),
            "per_task": {k: sum(r["success"] for r in rows if r["task"] == k) for k in jobs[0]["tasks"]},
            "flips": sum(r["flips"] for r in rows),
        }
        print(tag, groups[tag])
    atomic(base / "summary.json", groups)


if __name__ == "__main__":
    main()
