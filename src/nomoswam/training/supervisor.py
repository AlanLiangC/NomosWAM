"""Schedule restartable training segments, development rollouts and final tests."""

import math
import os
import subprocess
import sys
import time

from nomoswam.config import BENCH, EVAL, INTENT, MODEL, RUNS, TRAIN, VARIANTS, atomic, digest, read
from nomoswam.data.manifest import load_manifest
from nomoswam.evaluation.metrics import semantic_gate
from nomoswam.orchestration import dispatch, store
from nomoswam.training.schedule import counts, offset, suffix


def experiments():
    return {f"{b}_{p}pct": (b, p) for b in BENCH for p in TRAIN["budgets"]}


def configuration(args):
    b, p = experiments()[args.experiment]
    doc = load_manifest(b, p)
    n = sum(e["length"] - 32 for e in doc["train"])
    if args.batch < 1:
        raise ValueError("Invalid batch")
    per = math.ceil(n / args.batch)
    schedule = args.schedule or ("early" if p == 100 else "legacy")
    if args.variant == "E1" and schedule != "intent":
        raise ValueError("E1 requires --schedule intent")
    extra = {}
    if schedule == "intent":
        if p != INTENT["common"]["annotation_percent"] or args.variant not in ("B2", "E1"):
            raise ValueError("The intent schedule compares B2 and E1 on 100% labelled episodes")
        extra = {"method": digest(VARIANTS[args.variant]), "deployment": "language"}
    semantic = args.variant.startswith("M6")
    every = args.feedback_every or (8 if semantic else 1)
    if not 1 <= args.gpus <= len(dispatch.devices()):
        raise ValueError("Not enough visible GPUs")
    if args.micro < 1 or args.batch % (args.gpus * args.micro):
        raise ValueError("Effective batch must be divisible by GPUs × microbatch")
    if args.workers < 0 or args.seed < 0:
        raise ValueError("Negative worker count or seed")
    totals = [per * k for k in BENCH[b]["epochs"]]
    if args.smoke:
        totals = [1, 0]
    return {
        "benchmark": b,
        "percent": p,
        "manifest": doc["hash"],
        "seed": args.seed,
        "stage": 1,
        "variant": args.variant,
        "schedule": schedule,
        "feedback_every": every,
        "semantic_gate": semantic or (schedule == "early" and args.variant == "B2"),
        "batch": args.batch,
        "micro": args.micro,
        "workers": args.workers,
        "steps_per_epoch": per,
        "totals": totals,
        "cache": args.cache,
        "zero": not args.no_zero,
        "smoke": args.smoke,
        "gpus": args.gpus,
        "protocol": (
            digest([BENCH, MODEL, TRAIN, EVAL, INTENT["common"]])
            if extra
            else digest([BENCH, MODEL, TRAIN, schedule])
        ),
        **extra,
    }


def status(run, state, **kw):
    value = dict(experiment=run.name, state=state, time=time.time(), pid=os.getpid(), **kw)
    atomic(run / "status.json", value)
    atomic(RUNS / "active.json", value)
    print(value, flush=True)


def segment(run, cfg, until_step=None):
    status(run, "training", stage=cfg["stage"])
    (run / "evaluate.flag").unlink(missing_ok=True)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        str(cfg["gpus"]),
        "-m",
        "nomoswam.training.worker",
        str(run),
    ]
    if until_step is not None:
        cmd.append(str(until_step))
    t = time.monotonic()
    try:
        subprocess.run(
            cmd,
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")},
        )
    finally:
        with (run / "compute.tsv").open("a") as f:
            f.write(f"{time.time()}\t{cfg['stage']}\t{cfg['gpus'] * (time.monotonic() - t) / 3600}\n")


def dev_point(run, cfg, prog, score):
    jid = read(run / "dev.json")[prog["id"]]
    semantic = semantic_gate(store.episodes(jid)) if cfg.get("semantic_gate") else None
    if "global_step" not in prog:
        return semantic
    path = run / "efficiency.json"
    points = read(path) if path.exists() else {}
    if prog["id"] not in points:
        used = sum(float(line.split()[-1]) for line in (run / "compute.tsv").read_text().splitlines())
        dev = read(RUNS / "evaluations" / jid / "summary.json")
        step = prog["global_step"]
        switch = offset(run, cfg) if cfg["stage"] == 2 else step
        cal = run / "margins.json"
        windows = len(read(cal)["samples"]) if cal.exists() else 0
        dev_cost = dev.get("gpu_hours", 0) + sum(v["dev_gpu_hours"] for v in points.values())
        preparation = run / "preparation.json"
        prep = read(preparation)["gpu_hours"] if preparation.is_file() else 0
        points[prog["id"]] = dict(
            step=step,
            stage=cfg["stage"],
            job=jid,
            success=score,
            train_hours=used / cfg["gpus"],
            gpu_hours=used,
            dev_gpu_hours=dev.get("gpu_hours", 0),
            total_gpu_hours=used + dev_cost + prep,
            preparation_gpu_hours=prep,
            semantic=semantic,
            **counts(cfg, step, switch, windows),
        )
        atomic(path, points)
    return semantic


def evaluate(run, checkpoint, preset):
    ledger = run / f"{preset}.json"
    records = read(ledger) if ledger.exists() else {}
    if checkpoint not in records:
        j = store.submit([checkpoint], preset=preset, auto=True)
        records[checkpoint] = j["id"]
        atomic(ledger, records)
    jid = records[checkpoint]
    status(run, "evaluating", job=jid)
    if store.job(jid)["state"] in ("failed", "cancelled"):
        store.transition(jid, "retry")
    dispatch.drain()
    job = store.job(jid)
    if job["state"] != "completed":
        raise RuntimeError(f"Evaluation {jid}: {job['error'] or job['state']}")
    return read(RUNS / "evaluations" / jid / "summary.json")["models"]["A"]["success"]


def train(args):
    name = (
        f"{args.experiment}-{args.variant}-seed{args.seed}"
        + suffix(
            args.experiment,
            args.variant,
            getattr(args, "schedule", None),
            getattr(args, "feedback_every", None),
        )
        + ("-smoke" if args.smoke else "")
    )
    run = RUNS / "experiments" / name
    with store.lease():
        store.recover()
        cfg = configuration(args)
        until_step = getattr(args, "until_step", None)
        if until_step is not None and (cfg["smoke"] or not 0 < until_step < sum(cfg["totals"])):
            raise ValueError("--until-step requires a positive, non-final step of a regular run")

        def advance():
            if until_step is None:
                segment(run, cfg)
            else:
                segment(run, cfg, until_step)

        run.mkdir(exist_ok=True, parents=True)
        if (run / "config.json").exists():
            prev = read(run / "config.json")
            if cfg != {**prev, "stage": 1}:
                raise ValueError(
                    f"Run configuration changed for {name}. Use a new NOMOS_RUNS directory."
                )
            cfg = prev
        else:
            atomic(run / "config.json", cfg)
        try:
            while True:
                stage = cfg["stage"]
                prog = read(run / "progress.json") if (run / "progress.json").exists() else {}
                if until_step is not None and prog.get("global_step", 0) >= until_step:
                    existing = run / "status.json"
                    if existing.exists() and read(existing)["state"] in ("completed", "gate_failed"):
                        return
                    if prog["stage"] == stage and prog.get("dev_due"):
                        score = evaluate(run, prog["id"], "dev")
                        dev_point(run, cfg, prog, score)
                    status(run, "paused", checkpoint=prog["id"], global_step=prog["global_step"])
                    return
                if prog.get("stage") != stage:
                    advance()
                    continue
                # An interrupted epoch-end evaluation is part of the saved segment.
                # Finish it before advancing the training cursor.
                status(run, "window")
                due = prog.get("dev_due", prog["epoch_end"])
                semantic = None
                if not cfg["smoke"] and due:
                    score = evaluate(run, prog["id"], "dev")
                    semantic = dev_point(run, cfg, prog, score)
                dispatch.drain()
                passed = prog["validation"].get("gate", {}).get("passed", False)
                passed = passed and (
                    not cfg.get("semantic_gate") or bool(semantic and semantic["passed"])
                )
                switch = stage == 1 and cfg.get("schedule") == "early" and due and passed
                total = cfg["totals"][0] if stage == 1 else sum(cfg["totals"]) - offset(run, cfg)
                if not switch and prog["step"] < total:
                    advance()
                    continue
                if cfg["smoke"]:
                    status(run, "smoke_completed", checkpoint=prog["id"])
                    return
                if stage == 1:
                    if cfg["variant"].startswith("M") and not passed:
                        status(run, "gate_failed", gate=prog["validation"]["gate"], semantic=semantic)
                        return
                    atomic(
                        run / "switch.json",
                        {"step": prog["step"], "id": prog["id"], "semantic": semantic},
                    )
                    cfg["stage"] = 2
                    atomic(run / "config.json", cfg)
                    continue
                # Select only within the second stage so the main arm cannot fall back to B2.
                ids = [k for k in read(run / "dev.json") if k.startswith(name + "-s2-")]
                if (run / "selection.json").exists():
                    chosen = read(run / "selection.json")["id"]
                else:
                    scores = {k: evaluate(run, k, "dev") for k in ids}
                    chosen = max(scores, key=scores.get)
                    atomic(run / "selection.json", {"id": chosen, "dev_scores": scores})
                success = evaluate(run, chosen, "full")
                status(run, "completed", checkpoint=chosen, success=success)
                return
        except BaseException as exc:
            status(
                run, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc)
            )
            raise
        finally:
            (RUNS / "active.json").unlink(missing_ok=True)
