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
    parser.add_argument(
        "--experiment",
        choices=["semantic", "effect", "robotwin_effect", "robotwin_pilot", "robotwin_recovery"],
        default="effect",
    )
    parser.add_argument("--ablation", choices=("full", "no_align", "zero_margin"))
    parser.add_argument("--train-seed", type=int)
    args = parser.parse_args()
    experiment = args.experiment
    if (args.ablation is None) != (args.train_seed is None) or (
        args.ablation and experiment != "effect"
    ):
        parser.error("--ablation and --train-seed are only used together with effect")
    rt = experiment.startswith("robotwin_")
    pilot = experiment == "robotwin_pilot"
    recovery = pilot or experiment == "robotwin_recovery"
    effect = experiment != "semantic"
    bench = "robotwin" if rt else "libero"
    doc = load_manifest(bench, 100)
    if rt:
        from . import rt_config

        cfg = rt_config.recovery_config(doc, pilot) if recovery else rt_config.selected_config(doc)
    elif args.ablation:
        from .ablation import recipe

        cfg = recipe(args.ablation, args.train_seed)
    else:
        cfg = config("experiment/" + experiment)
    baseline = [cfg["init_from"]] if recovery and not pilot else []
    folder = RUNS / "experiments" / cfg["name"]
    folder.mkdir(exist_ok=True, parents=True)
    run = dict(
        cfg,
        benchmark=bench,
        variant="Semantic",
        protocol=("robotwin-recovery-v2" if recovery else "robotwin-effect-v1")
        if rt
        else "libero-effect-v4"
        if effect
        else "libero-joint-v3-reachability",
        percent=100,
        manifest=doc["hash"],
        smoke=False,
    )

    if not rt:
        run["render_size"] = EVAL["libero"]["render_size"]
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
                    or job["checkpoints"] != baseline + [tag]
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
            if not rt:
                prepare()
            elif not pilot:
                rt_config.prepare(doc, cfg)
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
                        *(
                            ["--recovery", "pilot" if pilot else "full"]
                            if recovery
                            else ["--robotwin"]
                            if rt
                            else ["--ablation", args.ablation, "--train-seed", str(args.train_seed)]
                            if args.ablation
                            else []
                        ),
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
            if pilot:
                status("trained", checkpoint=selected)
                return
            if rt:
                status("validating", checkpoint=selected)
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "nomoswam.semantic.rt_validation",
                        "--full",
                        *(["--recovery"] if recovery else []),
                    ],
                    check=True,
                )
            ledger = folder / "full.json"
            if not ledger.exists():
                job = store.submit(
                    baseline + [selected],
                    preset="full",
                    seed=cfg.get("eval_seed", cfg["seed"]),
                    auto=True,
                    reference=cfg.get("reference"),
                )
                atomic(ledger, {selected: job["id"]})
            jid = read(ledger)[selected]
            if rt:
                expected = read(folder / "evaluation_plan.json")
                job = store.job(jid)
                if (
                    job["checkpoints"] != baseline + [selected]
                    or any(
                        expected[k] != job[k]
                        for k in ("total", "trials", "seed", "instruction", "preset", "benchmark")
                    )
                    or job["cases"] != [[s, t] for s in expected["suites"] for t in expected["tasks"]]
                ):
                    raise RuntimeError("Evaluation plan changed")
            if baseline and store.job(jid)["state"] == "queued":
                from .rt_pairs import reuse_original

                reuse_original(store.job(jid))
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
