"""Locate control failures in complete LIBERO Object traces, using CPU-only physics replay."""

import argparse
import json
import os
import sqlite3
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from replay_bowls import ROOT, replay


class ObjectProbe:
    def __init__(self, env):
        target = env.parsed_problem["goal_state"][0][1]
        others = [name for name in env.objects_dict if name not in (target, "basket_1")]
        self.ids = [env.obj_body_id[name] for name in (target, "basket_1", *others)]
        self.xyz = []
        self.update(env)

    def update(self, env):
        self.xyz.append(env.sim.data.body_xpos[self.ids].copy())

    def result(self, env, states, actions):
        xyz = np.array(self.xyz)
        dz = xyz[:, :, 2] - xyz[0, :, 2]
        xy = np.linalg.norm(states[:, :2] - xyz[:, 0, :2], axis=1)
        basket = np.linalg.norm(xyz[:, 0, :2] - xyz[:, 1, :2], axis=1)
        closed = actions[:, 6] > 0
        reaches = np.flatnonzero(closed)
        i = int(reaches[0]) if len(reaches) else None
        lifts = np.flatnonzero(dz[:, 0] > 0.05)
        lifted = int(lifts[0]) if len(lifts) else None
        return {
            "peak_lift": float(dz[:, 0].max()),
            "lift_step": lifted,
            "other_peak_lift": float(dz[:, 2:].max()),
            "closest_xy": float(xy.min()),
            "closest_basket_xy": float(basket.min()),
            "first_close": i,
            "first_close_xy": float(xy[i]) if i is not None else None,
            "first_close_dz": float(states[i, 2] - xyz[i, 0, 2]) if i is not None else None,
            "switches_first_100": int(np.count_nonzero(np.diff(closed[:100]))),
            "steps": len(closed),
        }


def retry(inputs):
    gpu, records = inputs
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu), PYOPENGL_PLATFORM="egl"
    )
    return [entry for row in records for entry in replay([row], probe=ObjectProbe, rendered=True)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=50)
    p.add_argument(
        "--retry-rendered",
        type=Path,
        help="Retry unverified episodes from this audit with cameras enabled",
    )
    opts = p.parse_args()
    groups = []
    with sqlite3.connect(f"file:{ROOT}/runs/queue.db?mode=ro", uri=True) as db:
        for job in opts.jobs:
            rows = [
                json.loads(x[0])
                for x in db.execute("select payload from episodes where job=? order by idx", (job,))
            ]
            for i in range(10):
                task = [r for r in rows if r["arm"] == "A" and r["task"] == f"libero_object/{i}"]
                if len(task) != 50 or any(r["success"] is None for r in task):
                    raise ValueError("Expected 50 final rollouts per object")
                groups.append(task)
    # Interleave tasks and jobs, writing partial results for long replay jobs.
    parts = [g[i::10] for i in range(10) for g in groups]
    opts.out.parent.mkdir(exist_ok=True, parents=True)
    records = []
    worker = partial(replay, probe=ObjectProbe)
    if opts.retry_rendered:
        previous = json.loads(opts.retry_rendered.read_text())
        lookup = {r["id"]: r for g in groups for r in g}
        if {r["id"] for r in previous} != set(lookup) or len(previous) != len(lookup):
            raise ValueError("Initial replay records must match the supplied jobs")
        records = [r for r in previous if r["verified"]]
        pending = [lookup[r["id"]] for r in previous if not r["verified"]]
        parts = [(i, pending[i :: opts.workers]) for i in range(opts.workers)]
        worker = retry
    with get_context("fork").Pool(min(opts.workers, len(parts))) as pool:
        for group in pool.imap_unordered(worker, parts):
            records.extend(group)
            if len(records) % 50 == 0 or len(records) == 5:
                print(
                    "episodes", len(records), "verified", sum(r["verified"] for r in records), flush=True
                )
                tmp = opts.out.with_suffix(".part")
                tmp.write_text(json.dumps(records))
                tmp.replace(opts.out)
    if len(records) != len(groups) * 50 or not all(x["verified"] for x in records):
        raise RuntimeError("Some replays diverged")
