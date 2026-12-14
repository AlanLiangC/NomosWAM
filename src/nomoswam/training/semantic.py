"""Versioned, train-only calibration for the frozen video teacher."""

from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import default_collate

from nomoswam.config import atomic, digest, read
from nomoswam.data.samples import sample

CALIBRATION_WINDOWS = 16


def paired_noise(net, future, seed):
    generator = torch.Generator(device=future.device).manual_seed(seed)
    tau = torch.empty(len(future), device=future.device).uniform_(*net.cfg["tau"], generator=generator)
    eps = torch.empty_like(future).normal_(generator=generator)
    return tau, eps


@torch.no_grad()
def score_clip(net, frames, c, seed=2026):
    """Score a 32-action clip using a shared draw across matched interventions."""
    if len(frames) != 9:
        raise ValueError("Expected nine frames")
    rgb = torch.from_numpy(np.stack(frames)).float().permute(3, 0, 1, 2)[None] / 127.5 - 1
    z = net.latent({"video": rgb})
    first, future = z[:, :, :1], z[:, :, 1:]
    score = net.semantic_score(first, future, net.move(c[None]), *paired_noise(net, future, seed)).item()
    if not np.isfinite(score):
        raise FloatingPointError("Non-finite semantic clip score")
    return score


def calibration_windows(doc):
    grouped = defaultdict(list)
    for ep in doc["train"]:
        grouped[ep["task"]].append(ep)
    # The manifest already contains deterministically shuffled within-task episodes.
    for task in sorted(grouped):
        rows = grouped[task]
        for i in range(CALIBRATION_WINDOWS):
            ep = rows[i % len(rows)]
            cycle = i // len(rows)
            count = (CALIBRATION_WINDOWS - 1 - i % len(rows)) // len(rows) + 1
            yield ep, int((cycle + 0.5) / count * (ep["length"] - 32))


@torch.no_grad()
def calibrate(net, doc, run, rank, world, protocol):
    path = run / "margins.json"
    signature = {"manifest": doc["hash"], "protocol": protocol, "windows_per_task": CALIBRATION_WINDOWS}
    tasks = {ep["task"] for ep in doc["train"]}
    if path.exists():
        data = read(path)
        if (
            data["source"] != signature
            or set(data["margins"]) != tasks
            or not np.isfinite(list(data["margins"].values())).all()
            or data.get("hash") != digest([signature, data["margins"], data["samples"]])
        ):
            raise ValueError("Incompatible calibration")
        return data["margins"]
    samples = []
    for i, (ep, start) in enumerate(calibration_windows(doc)):
        if i % world != rank:
            continue
        row = default_collate([sample(ep, start, doc["stats"], True)])
        z = net.latent(row)
        future = z[:, :, 1:]
        score = net.semantic_score(
            z[:, :, :1], future, net.move(row["context"]), *paired_noise(net, future, 8000 + i)
        )
        samples.append(
            {
                "task": ep["task"],
                "episode": ep["id"],
                "start": start,
                "seed": 8000 + i,
                "score": score.item(),
            }
        )
    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, samples)
        samples = [r for part in parts for r in part]
    samples.sort(key=lambda r: r["seed"])
    if not all(np.isfinite(r["score"]) for r in samples):
        raise FloatingPointError("Non-finite calibration score")
    by_task = defaultdict(list)
    for r in samples:
        by_task[r["task"]].append(r["score"])
    margins = {t: float(np.quantile(v, 0.25)) for t, v in by_task.items()}
    if set(margins) != tasks or not np.isfinite(list(margins.values())).all():
        raise ValueError("Invalid train-only semantic calibration")
    if rank == 0:
        atomic(
            path,
            {
                "source": signature,
                "margins": margins,
                "samples": samples,
                "hash": digest([signature, margins, samples]),
            },
        )
    if world > 1:
        dist.barrier()
    return margins
