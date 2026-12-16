"""Matched-language and matched-scene checks embedded in the final LIBERO evaluation."""

import numpy as np

from nomoswam.config import RUNS, atomic, read
from nomoswam.data.manifest import task_labels

from .feedback import reset_config
from .frames import HORIZON, render

BOWLS = ("libero_goal/3", "libero_goal/4", "libero_goal/5")
SCENES = 8


def resample(xyz, count=32):
    """Match paths in arc length so waiting or moving faster doesn't create a new route."""
    xyz = np.asarray(xyz)
    s = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=1).cumsum()]
    return np.stack([np.interp(np.linspace(0, s[-1], count), s, v) for v in xyz.T], axis=1)


def summary(scenes):
    matched = [
        s
        for s in scenes
        if len({(r["hash"], r.get("layout_hash"), r.get("observation_hash")) for r in s}) == 1
    ]
    triples = distinct = both = 0
    for rows in matched:
        for noise in range(2):
            triples += int(all(r["success"] for r in rows if r["noise"] == noise))
        for task in BOWLS:
            a, b = [r for r in rows if r["task"] == task]
            if a["success"] and b["success"]:
                both += 1
                d = np.linalg.norm(resample(a["xyz"]) - resample(b["xyz"]), axis=-1).mean()
                distinct += int(d >= 0.03)
    return {
        "matched_scenes": len(matched),
        "excluded_scenes": len(scenes) - len(matched),
        "all_destinations": triples,
        "triples": len(matched) * 2,
        "distinct_successful_paths": distinct,
        "two_successes": both,
        "pairs": len(matched) * 3,
        "mean_path_distance_threshold_m": 0.03,
    }


def run_checks(job, rank, world, sim, policy, text, initial, arm=None):
    # Official initial states differ between the three tasks. Never mix these additional
    # matched procedural checks with the denominator of the 2,000 official trials.
    folder = RUNS / "evaluations" / job["id"] / "matched"
    if arm is not None:
        folder = folder / arm
    folder.mkdir(parents=True, exist_ok=True)
    labels = task_labels("libero")
    files = [folder / f"scene-{i}.json" for i in range(SCENES)]
    for i in range(rank, SCENES, world):
        if files[i].exists():
            continue
        seed = 2_100_000_000 + job["seed"] * 1000 + i
        rows = []
        for task in BOWLS:
            cfg = reset_config(task, labels[task], seed)
            cfg["render_size"] = job.get("render_size", cfg["render_size"])
            ctx = text("libero", labels[task])
            for k in range(2):
                obs = sim.request("reset", cfg)
                key = initial(obs)
                layout, observation = obs["layout_hash"], obs["observation_hash"]
                path = [obs["state"][:3].tolist()]
                for step in range(0, cfg["limit"], HORIZON):
                    image = np.concatenate(render(obs["images"]), axis=1)
                    actions = policy(image, obs["state"], ctx, seed + step + 10000 * k)
                    obs = sim.request("chunk", actions)
                    path.append(obs["state"][:3].tolist())
                    if obs["done"]:
                        break
                rows.append(
                    {
                        "task": task,
                        "seed": seed,
                        "hash": key,
                        "layout_hash": layout,
                        "observation_hash": observation,
                        "render_size": cfg["render_size"],
                        "noise": k,
                        "success": obs["success"],
                        "xyz": path,
                    }
                )
        atomic(files[i], rows)
    if all(f.exists() for f in files):
        atomic(folder / "summary.json", summary([read(f) for f in files]))
