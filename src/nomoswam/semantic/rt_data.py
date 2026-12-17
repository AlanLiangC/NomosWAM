"""RoboTwin numeric adapters. All action blocks contain ten points in the same two-arm order."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .data import Demonstrations
from .frames import HORIZON
from .rt_frames import STRIDE, VIEWS, frame_count, path, root, size

GRIPS = [6, 13]


class JointCodec:
    def __init__(self, stats, mode, spacing):
        if mode not in ("absolute", "relative") or spacing not in (1, 2):
            raise ValueError("Unknown joint encoding")
        self.mode, self.spacing = mode, spacing
        # State and absolute targets use training moments. Center both continuous fingers.
        self.center = np.array(stats["state"]["mean"], np.float32)
        self.scale = 2 * np.array(stats["state"]["std"], np.float32)
        self.center[GRIPS] = 0.5
        self.scale[GRIPS] = 0.5
        # Symmetric per-joint units from the training screen, in radians.
        self.delta = np.array([0.24, 0.60, 0.50, 0.40, 0.20, 0.30, 0.5] * 2, np.float32) * spacing
        self.delta[GRIPS] = 0.5
        self.low = np.array(stats["action"]["min"], np.float32)
        self.high = np.array(stats["action"]["max"], np.float32)
        if (
            any(
                x.shape != (14,) or not np.isfinite(x).all()
                for x in (self.center, self.scale, self.low, self.high)
            )
            or np.any(self.scale <= 0)
            or np.any(self.high < self.low)
        ):
            raise ValueError("Invalid dual-arm training statistics")

    def state(self, x):
        return (x - self.center) / self.scale

    def origin(self, q):
        if self.mode == "relative":
            origin = q.copy()
            origin[..., GRIPS] = 0.5
            return origin[..., None, :], self.delta
        return self.center, self.scale

    def encode(self, q, actions):
        center, scale = self.origin(q)
        return (actions - center) / scale

    def decode(self, q, encoded):
        center, scale = self.origin(q)
        return np.clip(encoded * scale + center, self.low, self.high)

    def commands(self, q, encoded):
        target = self.decode(q, encoded)
        if self.spacing == 1:
            return target
        prev = np.concatenate([q[None], target[:-1]])
        return np.stack([(prev + target) * 0.5, target], 1).reshape(-1, 14)


def partition(episodes, world, batch, spacing):
    shards = [[] for _ in range(world)]
    counts = [0] * world
    horizon = spacing * HORIZON // STRIDE
    for ep in sorted(episodes, key=frame_count, reverse=True):
        rank = counts.index(min(counts))
        shards[rank].append(ep)
        counts[rank] += frame_count(ep) - horizon
    return shards, math.ceil(max(counts) / batch)


def read_episode(folder, ep, codec, cache=None):
    k, n = frame_count(ep), ep["length"]
    if cache is not None and ep["id"] in cache[1]:
        offset = cache[1][ep["id"]]
        data = cache[0][offset : offset + size(ep)]
    else:
        data = np.fromfile(path(folder, ep), np.uint8)
    end = k * math.prod(VIEWS)
    images = data[:end].reshape(k, *VIEWS)
    q, a = data[end:].view(np.float32).reshape(2, n, 14)
    tick = np.arange(k) * STRIDE
    future = tick[:, None] + codec.spacing * np.arange(1, HORIZON + 1) - 1
    target = codec.encode(q[tick], a[future.clip(max=n - 1)])
    return images, codec.state(q[tick]), target, future < n


class RoboTwinData:
    order = Demonstrations.order

    def __init__(self, doc, episodes, device, lookup, cfg):
        folder = root(doc)
        self.codec = JointCodec(doc["stats"], cfg["action_mode"], cfg["spacing"])
        self.offset = self.codec.spacing * HORIZON // STRIDE
        self.device = device
        total = sum(map(frame_count, episodes))
        self.rgb = torch.empty((total, *VIEWS), dtype=torch.uint8, device=device)
        self.q = torch.empty((total, 14), device=device)
        self.a = torch.empty((total, HORIZON, 14), device=device)
        self.mask = torch.empty((total, HORIZON), dtype=torch.bool, device=device)
        self.training_texts = torch.tensor(
            sorted({lookup[e["instruction"]] for e in episodes}), device=device
        )
        starts, task, beginnings = [], [], []
        offset = 0
        from .rt_prefetch import open_cache

        cache = open_cache(doc) if len(episodes) > 1024 or "episodes_per_task" in cfg else None
        with ThreadPoolExecutor(10) as pool:
            for i in range(0, len(episodes), 32):
                group = episodes[i : i + 32]
                parts = list(pool.map(lambda ep: read_episode(folder, ep, self.codec, cache), group))
                stop = offset + sum(map(frame_count, group))
                for dest, data in zip((self.rgb, self.q, self.a, self.mask), zip(*parts)):
                    dest[offset:stop].copy_(torch.from_numpy(np.concatenate(data)))
                for ep in group:
                    n = frame_count(ep) - self.offset
                    if n < 1:
                        raise ValueError(f"Insufficient controls {ep}")
                    starts.extend(range(offset, offset + n))
                    task.extend([lookup[ep["instruction"]]] * n)
                    beginnings.extend([offset] * frame_count(ep))
                    offset += frame_count(ep)
        self.begin = torch.tensor(beginnings, device=device)
        self.use_history = cfg.get("motion", False)
        self.start = torch.tensor(starts, device=device)
        self.task = torch.tensor(task, device=device)
        if not self.mask[self.start].all():
            raise ValueError("Incomplete demonstration targets")

    def deltas(self, t):
        # Stored frames are five ticks apart. Clamp within each trajectory.
        first = self.begin[t]
        return torch.stack([self.q[t] - self.q[torch.maximum(t - k, first)] for k in (1, 2)], -2)

    def batch(self, indexes):
        t = self.start[indexes]
        later = t + self.offset
        ix = torch.stack([t, later], 1)
        return {
            **({"deltas": self.deltas(ix)} if self.use_history else {}),
            "rgb": self.rgb[ix],
            "q": self.q[ix],
            "a": self.a[t],
            "next_a": self.a[later],
            "next_mask": self.mask[later],
            "task": self.task[indexes],
        }
