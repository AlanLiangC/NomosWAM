"""Matched data/seed comparison of qpos encoding and action cadence on the same Effect model."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from nomoswam.config import RUNS, atomic, read
from nomoswam.orchestration import dispatch, store
from nomoswam.semantic.rt_config import plan

BASE = RUNS / "reports" / "robotwin-effect-screen"


def train(cfg, folder):
    import torch

    from nomoswam.data.manifest import load_manifest
    from nomoswam.semantic.effect_train import trial
    from nomoswam.semantic.rt_data import RoboTwinData
    from nomoswam.semantic.rt_frames import split_screen
    from nomoswam.semantic.rt_text import table

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda", 0)
    doc = load_manifest("robotwin", 100)
    eps = split_screen(doc, cfg)
    if len(eps) != cfg["episodes"] * len(cfg["tasks"]):
        raise ValueError("Screen split incomplete")
    out = folder / "model.pt"
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        z, lookup = table(doc, True, device)
        print("loading", len(eps), flush=True)
        demos = RoboTwinData(doc, eps, device, lookup, cfg)
        print("ready", len(demos.start), flush=True)
        model, history = trial(cfg, doc, eps, device, prepared=(z, demos))
        torch.cuda.synchronize()
        if not any(row["semantic_active"] > 0 for row in history):
            raise ValueError("No effect supervision")
        tmp = out.with_suffix(".tmp")
        torch.save({"cfg": cfg, "manifest": doc["hash"], "model": model.state_dict()}, tmp)
        tmp.replace(out)
        atomic(
            folder / "train.json",
            {"cfg": cfg, "manifest": doc["hash"], "history": history, "windows": len(demos.start)},
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int)
    parser.add_argument("--stage", choices=("train", "eval"), default="train")
    args = parser.parse_args()
    jobs = plan()
    if args.worker is not None:
        cfg = jobs[args.worker]
        folder = BASE / cfg["arm"]
        folder.mkdir(exist_ok=True, parents=True)
        if args.stage == "train":
            if not (folder / "train.json").exists():
                train(cfg, folder)
        else:
            from nomoswam.semantic.rt_screen import evaluate

            evaluate(BASE, jobs, args.worker)
        return
    with store.lease(False) as got:
        if not got:
            raise RuntimeError("Device lease busy")
        devices = dispatch.devices()
        BASE.mkdir(exist_ok=True, parents=True)
        if (BASE / "plan.json").exists() and read(BASE / "plan.json") != jobs:
            raise ValueError("Different plan in existing screen")
        atomic(BASE / "plan.json", jobs)
        for start in range(0, len(jobs), len(devices)):
            procs = []
            for i, card in zip(range(start, len(jobs)), devices):
                with (BASE / f"{args.stage}-{i}.log").open("a") as log:
                    procs.append(
                        subprocess.Popen(
                            [
                                sys.executable,
                                "-u",
                                str(Path(__file__).resolve()),
                                "--stage",
                                args.stage,
                                "--worker",
                                str(i),
                            ],
                            env=dict(
                                os.environ,
                                CUDA_VISIBLE_DEVICES=card,
                                OMP_NUM_THREADS="1",
                                OPENBLAS_NUM_THREADS="1",
                                MKL_NUM_THREADS="1",
                            ),
                            stdout=log,
                            stderr=log,
                        )
                    )
            if args.stage == "eval" and start == 0:
                with (BASE / "heldout.log").open("a") as log:
                    procs.append(
                        subprocess.Popen(
                            [sys.executable, "-u", "-m", "nomoswam.semantic.rt_validation"],
                            env=dict(
                                os.environ,
                                CUDA_VISIBLE_DEVICES=devices[0],
                                OMP_NUM_THREADS="1",
                                OPENBLAS_NUM_THREADS="1",
                            ),
                            stdout=log,
                            stderr=log,
                        )
                    )
            result = [p.wait() for p in procs]
            print(args.stage, result, flush=True)
            if any(result):
                raise RuntimeError(result)
        if args.stage == "eval":
            from nomoswam.semantic.rt_screen import aggregate

            aggregate(BASE, jobs)


if __name__ == "__main__":
    main()
