"""Verify a single or paired LIBERO run from the ledger and files, without loading either policy."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import av
import numpy as np

from nomoswam.config import BENCH, EVAL, RUNS, atomic, read
from nomoswam.data.manifest import task_labels
from nomoswam.evaluation.metrics import compare
from nomoswam.orchestration import store


def check_trace(row):
    root = RUNS / "evaluations" / row["job"] / row["id"]
    trace = read(root / "trace.json")
    n, stride = row["steps"], row["video_stride"]
    a = np.asarray(trace["actions"])
    q = np.asarray(trace["states"])
    ticks = [*range(0, n, stride), n]
    if not (
        0 < n <= row["limit"]
        and (row["success"] or n == row["limit"])
        and trace["render_size"] == row["render_size"]
        and trace["fps"] == row["fps"] == 20
        and trace["video_steps"] == ticks
        and len(trace["latency"]) == (n + 9) // 10
        and a.shape == (n, 7)
        and q.shape == (n + 1, 8)
        and np.isfinite(q).all()
        and np.isfinite(a).all()
        and np.isin(a[:, 6], (-1.0, 1.0)).all()
        and np.array_equal(q[-1], row["final_state"])
    ):
        raise ValueError(f"Inconsistent control trace {row['id']}")
    with av.open(str(root / "video.mp4")) as video:
        stream = video.streams.video[0]
        # Check every packet timestamp without decoding a second copy of every pixel.
        times = [p.pts for p in video.demux(stream) if p.pts is not None]
        if (
            [stream.height, stream.width] != BENCH["libero"]["size"]
            or len(times) != len(ticks)
            or any(pts * stream.time_base * trace["fps"] != tick for pts, tick in zip(times, ticks))
        ):
            raise ValueError(f"Incorrect video timestamps {row['id']}")
    return len(ticks)


def verify(jid):
    job = store.job(jid)
    rows = store.episodes(jid)
    if (
        job["state"] != "completed"
        or job["preset"] != "full"
        or job["benchmark"] != "libero"
        or len(job["checkpoints"]) not in (1, 2)
        or job["total"] != len(rows)
        or job["done"] != len(rows)
    ):
        raise ValueError("Expected a completed full LIBERO evaluation")
    arms = "AB"[: len(job["checkpoints"])]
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
    stats = compare(rows)
    report = read(RUNS / "evaluations" / jid / "summary.json")
    if (
        any(stats["paired"][key] != report["paired"][key] for key in ("count", "gain", "ci"))
        or stats["tasks"] != report["tasks"]
        or any(stats["models"][arm]["success"] != report["models"][arm]["success"] for arm in arms)
    ):
        raise ValueError("Summary differs from recorded results")
    with ThreadPoolExecutor(max_workers=8) as pool:
        frames = sum(pool.map(check_trace, rows))
    steps = sum(r["steps"] for r in rows)
    if steps != report["physics_steps"]:
        raise ValueError("Step totals disagree")
    suites = {}
    for suite in BENCH["libero"]["suites"]:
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
    atomic(RUNS / "evaluations" / jid / "verification.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    print(verify(parser.parse_args().job))
