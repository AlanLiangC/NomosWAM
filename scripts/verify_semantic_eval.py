"""Verify formal LIBERO and three-camera RoboTwin runs from the ledger and files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import av
import numpy as np

from nomoswam.config import BENCH, EVAL, RUNS, atomic, read
from nomoswam.data.manifest import task_labels, tasks
from nomoswam.evaluation.metrics import compare
from nomoswam.orchestration import store


def check_trace(row, bench="libero"):
    spec = BENCH[bench]
    horizon = EVAL[bench]["replan"]
    root = RUNS / "evaluations" / row["job"] / row["id"]
    trace = read(root / "trace.json")
    n, stride = row["steps"], row["video_stride"]
    a = np.asarray(trace["actions"])
    q = np.asarray(trace["states"])
    ticks = [*range(0, n, stride), n]
    if not (
        0 < n <= row["limit"]
        and (row["success"] or n == row["limit"])
        and (bench != "libero" or trace["render_size"] == row["render_size"])
        and trace["fps"] == row["fps"] == spec["fps"]
        and trace["video_steps"] == ticks
        and len(trace["latency"]) == (n + horizon - 1) // horizon
        and trace["latency"] == row["latency"]
        and all(np.isfinite(t) and t > 0 for t in trace["latency"])
        and a.shape == (n, spec["action_dim"])
        and q.shape == (n + 1, spec["state_dim"])
        and np.isfinite(q).all()
        and np.isfinite(a).all()
        and (bench != "libero" or np.isin(a[:, 6], (-1.0, 1.0)).all())
        and np.array_equal(q[-1], row["final_state"])
    ):
        raise ValueError(f"Inconsistent control trace {row['id']}")
    with av.open(str(root / "video.mp4")) as video:
        stream = video.streams.video[0]
        # Check every packet timestamp without decoding a second copy of every pixel.
        times = [p.pts for p in video.demux(stream) if p.pts is not None]
        if (
            [stream.height, stream.width] != spec["size"]
            or len(times) != len(ticks)
            or any(pts * stream.time_base * trace["fps"] != tick for pts, tick in zip(times, ticks))
        ):
            raise ValueError(f"Incorrect video timestamps {row['id']}")
    return len(ticks)


def check_wam(job, rows):
    spec = EVAL["robotwin"]
    cases = [[s, t] for s in BENCH["robotwin"]["suites"] for t in tasks("robotwin")]
    if (
        len(job["checkpoints"]) != 1
        or "wam_policy" not in store.models()[job["checkpoints"][0]][0]
        or job["cases"] != cases
        or job["seed"] != 42
        or job["instruction"] != "unseen"
        or job["trials"] != spec["full_trials"]
        or len(rows) != len(cases) * job["trials"]
    ):
        raise ValueError("Expected a single full three-camera RoboTwin run")
    for i, r in enumerate(rows):
        case, trial = divmod(i, job["trials"])
        first = (job["seed"] + 1) * 100000 + trial * 100
        if not (
            r["job"] == job["id"]
            and r["id"] == f"{r['job']}-{i:05d}"
            and r["arm"] == "A"
            and [r["suite"], r["task"]] == cases[case]
            and r["trial"] == trial
            and first <= r["scene_seed"] < first + 100
            and r["initial_hash"]
            and r["instruction"]
            and r.get("expert_restarts", 0) in (0, 1)
            and r["replan"] == spec["replan"]
            and r["video_stride"] == job["video_stride"] == spec["full_video_stride"]
            and (r["action_mode"], r["execution"], r["spacing"]) == ("absolute", "chunk", 1)
        ):
            raise ValueError(f"Unexpected WAM episode {r['id']}")


def check_libero(job, rows, arms):
    jid = job["id"]
    spec = EVAL["libero"]
    labels = task_labels("libero")
    expected = {
        (task, trial, arm) for task in labels for trial in range(spec["full_trials"]) for arm in arms
    }
    if len(rows) != len(expected) or {(r["task"], r["trial"], r["arm"]) for r in rows} != expected:
        raise ValueError("Missing, duplicate or unexpected trial")
    for i, r in enumerate(rows):
        if not (
            r["id"] == f"{jid}-{i:05d}"
            and r["job"] == jid
            and r["scene_seed"] == job["seed"]
            and r["suite"] == r["task"].split("/")[0]
            and r["instruction"] == labels[r["task"]]
            and r["limit"] == spec["max_steps"][r["suite"]]
            and r["render_size"] == job["render_size"] == spec["render_size"]
            and r["video_stride"] == job["video_stride"]
            and all(r[k] for k in ("initial_hash", "observation_hash", "layout_hash"))
        ):
            raise ValueError(f"Unexpected episode metadata {r['id']}")


def verify(jid):
    job = store.job(jid)
    rows = store.episodes(jid)
    if (
        job["state"] != "completed"
        or job["preset"] != "full"
        or job["benchmark"] not in ("libero", "robotwin")
        or any(type(r["success"]) is not bool for r in rows)
        or len(job["checkpoints"]) not in (1, 2)
        or job["total"] != len(rows)
        or job["done"] != len(rows)
    ):
        raise ValueError("Expected a completed formal evaluation")
    arms = "AB"[: len(job["checkpoints"])]
    bench = job["benchmark"]
    if bench == "libero":
        check_libero(job, rows, arms)
    else:
        check_wam(job, rows)
    stats = compare(rows)
    report = read(RUNS / "evaluations" / jid / "summary.json")
    if (
        any(stats["paired"][key] != report["paired"][key] for key in ("count", "gain", "ci"))
        or stats["tasks"] != report["tasks"]
        or any(stats["models"][arm]["success"] != report["models"][arm]["success"] for arm in arms)
    ):
        raise ValueError("Summary differs from recorded results")
    with ThreadPoolExecutor(max_workers=8) as pool:
        frames = sum(pool.map(partial(check_trace, bench=bench), rows))
    steps = sum(r["steps"] for r in rows)
    if steps != report["physics_steps"]:
        raise ValueError("Step totals disagree")
    suites = {}
    for suite in BENCH[bench]["suites"]:
        group = [r for r in rows if r["suite"] == suite]
        suites[suite] = {arm: sum(r["success"] for r in group if r["arm"] == arm) for arm in arms}
    result = {
        "job": jid,
        "episodes": len(rows),
        "pairs": stats["paired"]["count"],
        "steps": steps,
        "video_frames": frames,
        "successes": suites,
        "reset_retries": sum(r["reset_retries"] for r in rows),
    }
    if bench == "robotwin":
        result["expert_restarts"] = sum(r.get("expert_restarts", 0) for r in rows)
    atomic(RUNS / "evaluations" / jid / "verification.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    print(verify(parser.parse_args().job))
