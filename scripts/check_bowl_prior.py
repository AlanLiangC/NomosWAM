"""Retrospective, CPU-only contrast between two bowl destinations on LIBERO clips."""

import argparse
from collections import deque

import av
import numpy as np
import torch

from nomoswam.config import PROMPT, RUNS, atomic
from nomoswam.data.manifest import load_manifest, task_labels
from nomoswam.data.samples import context, video
from nomoswam.models.nomos import create
from nomoswam.orchestration import store
from nomoswam.training.semantic import paired_noise


def terminal_frames(path, steps):
    frames = deque(maxlen=33)
    with av.open(str(path)) as source:
        count = 0
        for frame in source.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
            count += 1
    if count != steps + 1 or len(frames) < 33:
        raise ValueError(f"Incomplete clip {path}")
    return torch.from_numpy(np.stack(list(frames)[::4])).float().permute(3, 0, 1, 2) / 127.5 - 1


def clips(doc, job):
    for ep in doc["validation"]:
        if ep["task"] in ("libero_goal/3", "libero_goal/4"):
            yield ("validation", ep["id"], ep["instruction"]), video(ep, ep["length"] - 33, 9)
    for ep in store.episodes(job):
        if (
            ep["success"]
            and ep["suite"] == "libero_spatial"
            and ep["steps"] >= 32
            and "black bowl" in ep["instruction"]
            and "on the plate" in ep["instruction"]
        ):
            path = RUNS / "evaluations" / job / ep["id"] / "video.mp4"
            yield ("rollout_mp4", ep["id"], ep["instruction"]), terminal_frames(path, ep["steps"])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", help="Completed single-policy LIBERO development job ID")
    job = parser.parse_args().job
    meta = store.job(job)
    if meta["state"] != "completed" or meta["preset"] != "dev" or len(meta["checkpoints"]) != 1:
        raise ValueError("Expected a completed single-policy development job")
    doc = load_manifest("libero", 100)
    examples = list(clips(doc, job))
    if len(examples) < 3:
        raise ValueError("Need both validation clips and a successful spatial rollout")
    labels = task_labels("libero")
    prompts = [labels["libero_goal/3"], labels["libero_goal/4"]]
    print(prompts, [k for k, _ in examples], flush=True)
    torch.manual_seed(42)
    net = create("libero", "M6", "cpu", inference=True).requires_grad_(False).eval()
    ctx = net.move(torch.stack([context("libero", PROMPT.format(task=t)) for t in prompts]))
    out = RUNS / "diagnostics" / f"bowl-{job}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    seeds = list(range(2026, 2034))
    for (source, episode, task), frames in examples:
        z = net.latent({"video": frames[None]})
        first, future = z[:, :, :1], z[:, :, 1:]
        scores = []
        for seed in seeds:
            tau, noise = paired_noise(net, future, seed)
            score = net.semantic_score(
                first.expand(2, -1, -1, -1, -1),
                future.expand(2, -1, -1, -1, -1),
                ctx,
                tau.expand(2),
                noise.expand(2, -1, -1, -1, -1),
            )
            if not torch.isfinite(score).all():
                raise FloatingPointError("Non-finite score")
            scores.append(score.tolist())
        delta = np.subtract(*np.array(scores).T)
        row = {
            "source": source,
            "episode": episode,
            "task": task,
            "scores": scores,
            "plate_wins": int((delta > 0).sum()),
            "plate_minus_stove": float(delta.mean()),
        }
        print(row, flush=True)
        rows.append(row)
    atomic(out, {"job": job, "prompts": prompts, "seeds": seeds, "manifest": doc["hash"], "rows": rows})


if __name__ == "__main__":
    main()
