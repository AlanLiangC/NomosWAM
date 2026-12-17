"""The process holding gpus.lock is the only process allowed to schedule work."""

import os
import signal
import subprocess
import sys
import time
import traceback

from nomoswam.config import EVAL, RUNS, atomic, read
from nomoswam.evaluation.client import missing
from nomoswam.evaluation.metrics import compare

from . import store


def devices():
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is None:
        try:
            count = len(subprocess.check_output(["nvidia-smi", "-L"], text=True).splitlines())
        except (OSError, subprocess.CalledProcessError):
            count = 0
        return list(map(str, range(count)))
    return [x.strip() for x in visible.split(",") if x.strip() and x != "-1"]


def robotwin_lanes(wam_policies):
    # Leave space for the text encoder and renderer on the 48 GiB cards.
    lanes = EVAL["robotwin"]["envs_per_gpu"]
    return min(lanes, 3 - wam_policies) if wam_policies else lanes


def signal_training():
    f = RUNS / "active.json"
    try:
        info = read(f)
    except FileNotFoundError:
        return
    if info.get("state") == "training":
        (RUNS / "experiments" / info["experiment"] / "evaluate.flag").touch()


def record_cost(path, world, started):
    """Keep GPU allocation time across attempts, including interrupted dev rollouts."""
    ledger = path / "compute.tsv"
    cost = world * (time.monotonic() - started) / 3600
    with ledger.open("a") as f:
        f.write(f"{time.time()}\t{world}\t{cost}\n")
    return sum(float(line.split()[-1]) for line in ledger.read_text().splitlines())


def run(jid, stop=None):
    job = store.job(jid)
    if job["state"] != "queued":
        return
    path = RUNS / "evaluations" / jid
    path.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    accounted = False
    processes = []
    world = 0
    try:
        if not store.claim(jid):
            return
        missing_files = missing(job["benchmark"], [s for s, t in job["cases"]])
        if missing_files:
            raise RuntimeError(
                f"运行 scripts/setup_sim.sh {job['benchmark']}，缺少 {', '.join(missing_files)}"
            )
        cards = devices()
        if not cards:
            raise RuntimeError("未找到可用的 CUDA 设备")
        world = min(len(cards), len(job["cases"]) * job["trials"])
        models = store.models()
        fast = all(models[c][0].get("variant") == "Semantic" for c in job["checkpoints"])
        if fast and job["benchmark"] == "libero":
            from nomoswam.semantic.frames import check_protocol

            check_protocol()
        for rank in range(world):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": cards[rank], "OMP_NUM_THREADS": "4"}
            if fast:
                env.update(
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    NUMEXPR_NUM_THREADS="1",
                )
            if cards[rank].isdigit():
                env["MUJOCO_EGL_DEVICE_ID"] = cards[rank]
            log = path / f"worker-{rank}.log"
            with log.open("ab") as f:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "nomoswam.evaluation.worker",
                        jid,
                        str(rank),
                        str(world),
                    ],
                    env=env,
                    stdout=f,
                    stderr=f,
                    start_new_session=True,
                )
            processes.append((proc, log))
        while True:
            if stop and stop.is_set():
                store.finish(jid, "queued")
                return
            if store.job(jid)["state"] != "running":
                return
            if all(p.poll() == 0 for p, _ in processes):
                break
            for p, log in processes:
                if p.poll() not in (None, 0):
                    raise RuntimeError(f"{log.name}\n" + log.read_text(errors="replace")[-1200:])
            time.sleep(0.5)
        current = store.job(jid)
        if current["done"] != current["total"]:
            raise RuntimeError("Incomplete simulation output")
        rows = store.episodes(jid)
        report = compare(rows)
        if job["benchmark"] == "libero":
            if any(row.get("render_size", 256) != job["render_size"] for row in rows):
                raise RuntimeError("Mixed LIBERO camera resolutions")
            report.update(render_size=job["render_size"], video_stride=job["video_stride"])
        if len(job["checkpoints"]) == 2 and report["paired"]["count"] * 2 != current["total"]:
            raise RuntimeError("Incomplete A/B pairs")
        if job["benchmark"] == "robotwin":
            from nomoswam.evaluation.metrics import task_rate

            for arm, stats in report["models"].items():
                stats["suites"] = {}
                for suite in sorted({s for s, _ in job["cases"]}):
                    group = [r for r in rows if r["suite"] == suite and r["arm"] == arm]
                    stats["suites"][suite] = {
                        **task_rate(group, "success"),
                        "successes": sum(int(r["success"]) for r in group),
                    }
            if fast:
                report.update(
                    video_stride=job.get("video_stride", 1),
                    envs_per_gpu=robotwin_lanes(
                        sum("wam_policy" in models[c][0] for c in job["checkpoints"])
                    ),
                )
        if fast and job["benchmark"] == "libero":
            report["envs_per_gpu"] = EVAL["libero"]["envs_per_gpu"]
            if job["preset"] == "full" and len(job["checkpoints"]) == 2:
                from nomoswam.semantic.paired import SCENES, summary

                reference = None
                for arm in "AB":
                    folder = path / "matched" / arm
                    groups = [read(folder / f"scene-{i}.json") for i in range(SCENES)]
                    keys = [
                        (
                            r["task"],
                            r["hash"],
                            r["noise"],
                            r["seed"],
                            r["render_size"],
                            r["layout_hash"],
                            r["observation_hash"],
                        )
                        for g in groups
                        for r in g
                    ]
                    if len(set(keys)) != SCENES * 6 or (reference is not None and keys != reference):
                        raise RuntimeError("Mismatched A/B diagnostic scenes")
                    reference = keys
                    report["models"][arm]["matched"] = summary(groups)
        report["last_attempt_s"] = time.monotonic() - started
        report["physics_steps"] = sum(row["steps"] for row in rows)
        report["gpu_hours"] = record_cost(path, world, started)
        accounted = True
        report["wall_s"] = sum(
            float(cost) * 3600 / int(devices)
            for _, devices, cost in (
                line.split() for line in (path / "compute.tsv").read_text().splitlines()
            )
        )
        atomic(path / "summary.json", report)
        store.finish(jid, "completed")
    except Exception as e:  # noqa: BLE001 - preserve worker failures for the job ledger
        traceback.print_exc()
        store.finish(jid, "failed", str(e))
    finally:
        for p, _ in processes:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                except ProcessLookupError:
                    pass
        if world and not accounted:
            record_cost(path, world, started)


def drain(stop=None):
    store.recover()
    for jid in store.queued():
        if stop and stop.is_set():
            break
        run(jid, stop)


def web_dispatch(stop):
    while not stop.is_set():
        try:
            with store.lease(False) as acquired:
                if acquired:
                    drain(stop)
                elif store.queued():
                    signal_training()
        except Exception:  # noqa: BLE001 - log the failure and keep the dispatcher alive
            traceback.print_exc()
        stop.wait(2)


def wait(jid):
    while store.job(jid)["state"] in ("queued", "running"):
        with store.lease(False) as acquired:
            if acquired:
                drain()
            else:
                signal_training()
        time.sleep(1)
    j = store.job(jid)
    if j["state"] != "completed":
        raise RuntimeError(j["error"] or j["state"])
    return read(RUNS / "evaluations" / jid / "summary.json")
