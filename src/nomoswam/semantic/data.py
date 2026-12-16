"""Shards live on the GPUs as uint8. No future frames are ever fed to the action policy."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import torch

from nomoswam.config import EVAL, PROMPT
from nomoswam.data.manifest import file_of, task_labels, tasks
from nomoswam.data.samples import context, normalize

from .frames import HORIZON, path, root, shape
from .model import sentence

TASKS = tasks("libero")


def text_table(device):
    labels = task_labels("libero")
    return torch.stack([sentence(context("libero", PROMPT.format(task=labels[k]))) for k in TASKS]).to(
        device
    )


def partition(episodes, world, batch):
    shards = [[] for _ in range(world)]
    sizes = [0] * world
    for ep in sorted(episodes, key=lambda ep: -ep["length"]):
        rank = sizes.index(min(sizes))
        shards[rank].append(ep)
        sizes[rank] += ep["length"] - HORIZON
    steps = math.ceil(max(sizes) / batch)
    return shards, steps


def load(folder, ep, stats):
    rgb = np.fromfile(path(folder, ep), np.uint8).reshape(shape(ep))
    table = pq.read_table(
        file_of(ep), columns=["observation.state", "action", "frame_index"], use_threads=False
    )
    if not np.array_equal(table["frame_index"].to_numpy(), np.arange(ep["length"])):
        raise ValueError(f"Unaligned controls {ep}")

    def column(key, stat):
        return normalize(np.asarray(table[key].to_pylist(), np.float32), stats[stat], "libero")

    return rgb, column("observation.state", "state"), column("action", "action")


class Demonstrations:
    def __init__(self, doc, episodes, device):
        total = sum(ep["length"] for ep in episodes)
        self.rgb = torch.empty((total, *shape(episodes[0])[1:]), dtype=torch.uint8, device=device)
        self.q = torch.empty(total, 8, device=device)
        self.actions = torch.empty(total, 7, device=device)
        task, starts, remaining, stops = [], [], [], []
        offset = 0
        # Bound resident host buffers independent of the number of episodes.
        with ThreadPoolExecutor(4) as pool:
            for i in range(0, len(episodes), 8):
                block = episodes[i : i + 8]
                files = pool.map(lambda e: load(root(doc), e, doc["stats"]), block)
                for ep, (rgb, q, a) in zip(block, files):
                    count = len(q) - HORIZON
                    stop = offset + len(q)
                    self.rgb[offset:stop].copy_(torch.from_numpy(rgb))
                    self.q[offset:stop].copy_(torch.from_numpy(q))
                    self.actions[offset:stop].copy_(torch.from_numpy(a))
                    task.extend([TASKS.index(ep["task"])] * count)
                    starts.extend(range(offset, offset + count))
                    stops.extend([stop] * count)
                    limit = EVAL["libero"]["max_steps"][ep["suite"]]
                    if not 0 < count or len(q) > limit:
                        raise ValueError(
                            f"Demonstration lacks a feasible suffix within its budget: {ep}"
                        )
                    remaining.extend(range(limit, limit - count, -1))
                    offset = stop
        self.task = torch.tensor(task, device=device)
        self.start = torch.tensor(starts, device=device)
        self.stop = torch.tensor(stops, device=device)
        self.remaining = torch.tensor(remaining, device=device, dtype=torch.float)
        self.offsets = torch.arange(HORIZON, device=device)
        self.ends = torch.tensor([0, HORIZON], device=device)
        self.device = device

    def order(self, n, seed):
        gen = torch.Generator(self.device).manual_seed(seed)
        permutation = torch.randperm(len(self.start), generator=gen, device=self.device)
        return permutation.repeat(math.ceil(n / len(permutation)))[:n]

    def batch(self, indexes):
        start = self.start[indexes, None]
        ends = start + self.ends
        # The second frame is also a standalone decision state. Never read into
        # the next demonstration when the remaining controls form a short chunk.
        next_steps = start + HORIZON + self.offsets
        stop = self.stop[indexes, None]
        return {
            "rgb": self.rgb[ends],
            "q": self.q[ends],
            "a": self.actions[start + self.offsets],
            "next_a": self.actions[torch.minimum(next_steps, stop - 1)],
            "next_mask": next_steps < stop,
            "h": self.remaining[indexes],
            # The last recorded frame precedes its action. Its horizon is one, not zero.
            "suffix": (stop - start).squeeze(1).float(),
            "task": self.task[indexes],
            "full": torch.ones_like(indexes, dtype=torch.bool),
        }
