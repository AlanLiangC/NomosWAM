"""Hold the same device lease as the Web evaluator across the entire joint training run."""

import argparse
import os
import subprocess
import sys
import time

from nomoswam.config import EVAL, RUNS, atomic, config, read
from nomoswam.data.manifest import load_manifest
from nomoswam.orchestration import dispatch, store
from nomoswam.semantic.frames import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["semantic", "effect"], default="effect")
    experiment = parser.parse_args().experiment
    effect = experiment == "effect"
    cfg = config("experiment/" + experiment)
    folder = RUNS / "experiments" / cfg["name"]
    folder.mkdir(exist_ok=True, parents=True)
    doc = load_manifest("libero", 100)
    run = dict(
        cfg,
        benchmark="libero",
        variant="Semantic",
        protocol="libero-effect-v4" if effect else "libero-joint-v3-reachability",
        render_size=EVAL["libero"]["render_size"],
        percent=100,
        manifest=doc["hash"],
        smoke=False,
    )

    if (folder / "config.json").exists():
        if read(folder / "config.json") != run:
            raise RuntimeError("Existing run with different config. Use a distinct run name")
        if (folder / "status.json").exists():
            previous = read(folder / "status.json")
            if previous["state"] == "completed":
                jid, tag = previous["job"], previous["checkpoint"]
                job = store.job(jid)
                if (
                    job["state"] != "completed"
                    or job["checkpoints"] != [tag]
                    or tag not in store.models()
                    or read(folder / "full.json").get(tag) != jid
                    or read(folder / "selection.json")["id"] != tag
                ):
                    raise RuntimeError("Inconsistent completed run. Inspect the evaluation ledger.")
                print(f"Already completed {tag} / {jid}. Use a new run name to retrain.")
                return
    if cfg["batch"] % cfg["gpus"] or len(dispatch.devices()) < cfg["gpus"]:
        raise ValueError("Expected a divisible global batch and enough GPUs")
    if not effect and not 0 < cfg["gpus"] * cfg["actors_per_gpu"] <= 40:
        raise ValueError("Each actor requires at least one task")

    def status(state, **extra):
        row = dict(experiment=folder.name, state=state, time=time.time(), pid=os.getpid(), **extra)
        atomic(folder / "status.json", row)
        atomic(RUNS / "active.json", row)

    with store.lease(False) as acquired:
        if not acquired:
            raise RuntimeError("GPU lease held by a running job")
        if (folder / "config.json").exists() and read(folder / "config.json") != run:
            raise RuntimeError("Existing run with different config. Use a distinct run name")
        atomic(folder / "config.json", run)
        try:
            status("preparing")
            prepare()
            status("training", stage=1)
            started = time.monotonic()
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc-per-node",
                        str(cfg["gpus"]),
                        "-m",
                        "nomoswam.semantic.effect_train" if effect else "nomoswam.semantic.train",
                    ],
                    check=True,
                )
            finally:
                dispatch.record_cost(folder, cfg["gpus"], started)
            progress = read(folder / "progress.json")
            if progress["step"] != progress["total"] or "id" not in progress:
                raise RuntimeError("Missing final checkpoint")
            selected = progress["id"]
            atomic(folder / "selection.json", {"id": selected})
            ledger = folder / "full.json"
            if not ledger.exists():
                job = store.submit([selected], preset="full", seed=cfg["seed"], auto=True)
                atomic(ledger, {selected: job["id"]})
            jid = read(ledger)[selected]
            status("evaluating", job=jid)
            if store.job(jid)["state"] == "running":
                store.recover()
            if store.job(jid)["state"] == "failed":
                store.transition(jid, "retry")
            dispatch.run(jid)
            if store.job(jid)["state"] != "completed":
                raise RuntimeError(f"Evaluation {jid} not completed")
            status("completed", checkpoint=selected, job=jid)
        except BaseException as exc:
            status("failed", error=str(exc))
            raise
        finally:
            (RUNS / "active.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
