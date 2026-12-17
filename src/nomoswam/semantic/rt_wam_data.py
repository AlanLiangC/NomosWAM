"""RoboTwin 50 Hz action windows and independently encoded current/future RGB frames."""

import math
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import av
import numpy as np
import pyarrow.parquet as pq
import torch

from nomoswam.config import BENCH, PROMPT, RUNTIME, digest
from nomoswam.data.manifest import file_of
from nomoswam.data.samples import compose, context

from .rt_wam import DTYPE, LENGTH, REPLAN, SHA, VAE, Codec

LATENT = (48, 1, 24, 20)


def frames(ep, stride):
    return math.ceil(ep["length"] / stride)


def windows(ep, stride):
    if REPLAN % stride or ep["length"] <= REPLAN:
        raise ValueError("The semantic endpoint must be a real frame inside the episode")
    return frames(ep, stride) - REPLAN // stride


def split(doc, cfg):
    groups = defaultdict(list)
    for ep in doc["train"]:
        groups[ep["task"]].append(ep)
    count = cfg.get("episodes_per_task")
    if len(groups) != 50 or count is not None and not 1 <= count <= min(map(len, groups.values())):
        raise ValueError("Expected all 50 tasks in the training split")
    # The manifest is shuffled within tasks. The pilot is a strict subset of training.
    eps = [ep for g in groups.values() for ep in g[:count]]
    ids = {ep["id"] for ep in eps}
    if len(ids) != len(eps) or ids.intersection(ep["id"] for ep in doc["validation"]):
        raise ValueError("Duplicate or held-out episodes in the training split")
    return eps


def partition(eps, cfg):
    stride = cfg["stride"]
    shards = [[] for _ in range(cfg["gpus"])]
    sizes = [0] * len(shards)
    for ep in sorted(eps, key=lambda x: -windows(x, stride)):
        rank = sizes.index(min(sizes))
        shards[rank].append(ep)
        sizes[rank] += windows(ep, stride)
    if not min(sizes) or cfg["batch"] % len(shards):
        raise ValueError("Invalid global batch or empty shard")
    return shards, math.ceil(max(sizes) / (cfg["batch"] // len(shards)))


def cache_dir(doc, stride):
    key = digest([doc["hash"], SHA[VAE], "first-frame-384x320-bf16-v1", stride])
    return RUNTIME / "robotwin-wam" / key


def cache_path(folder, ep):
    return folder / f"{ep['id'] // 1000:03d}" / f"{ep['id']:05d}.bin"


def rgb(ep, stride):
    # Same PIL interpolation and camera order as the release's simulator.
    tracks = []
    for camera in BENCH["robotwin"]["cameras"]:
        seq = []
        with av.open(str(file_of(ep, camera))) as video:
            stream = video.streams.video[0]
            stream.thread_count = 1
            n = 0
            for frame in video.decode(stream):
                if abs(float(frame.pts * frame.time_base * 50) - n) > 1e-3:
                    raise ValueError(f"Video time mismatch {ep['id']} {camera} {n}")
                if n % stride == 0:
                    seq.append(frame.to_ndarray(format="rgb24"))
                n += 1
            if n != ep["length"]:
                raise ValueError(f"Short video for {ep['id']} {camera}")
        tracks.append(seq)
    return np.stack([compose(frame, "robotwin") for frame in zip(*tracks, strict=True)])


def controls(ep, stride, codec):
    tab = pq.read_table(
        file_of(ep), columns=["observation.state", "action", "frame_index"], use_threads=False
    )
    n = ep["length"]
    if not np.array_equal(tab["frame_index"].to_numpy(), np.arange(n)):
        raise ValueError(f"Non-contiguous episode {ep['id']}")
    state, action = (
        np.asarray(tab[key].combine_chunks().values, dtype=np.float32).reshape(n, 14)
        for key in ("observation.state", "action")
    )
    if (
        not np.allclose(state[1:], action[:-1], atol=1e-5)
        or not np.isfinite(state).all()
        or not np.isfinite(action).all()
    ):
        raise ValueError(f"Bad joint targets {ep['id']}")
    starts = stride * np.arange(windows(ep, stride))
    index = starts[:, None] + np.arange(LENGTH)
    return (
        codec.normalize(state[starts]),
        codec.normalize(action[index.clip(max=n - 1)], "action"),
        index < n,
    )


def read_episode(ep, stride, folder, codec, source=None):
    file = cache_path(folder, ep)
    n = frames(ep, stride)
    if file.is_file():
        x = np.fromfile(file, dtype=np.uint16)
        if x.size != n * math.prod(LATENT):
            raise ValueError(f"Truncated VAE cache {file}")
        data = torch.from_numpy(x).view(DTYPE).reshape(n, *LATENT)
    else:
        from .rt_wam_prefetch import fetch

        data = torch.from_numpy(fetch(ep, stride, source))
    return (ep, data, controls(ep, stride, codec))


@torch.no_grad()
def encode(vae, images, device):
    chunks = []
    for x in images.split(16):
        y = x.to(device=device, dtype=DTYPE).permute(0, 3, 1, 2).unsqueeze(2) * (2 / 255) - 1
        z = vae.model.encode(y.contiguous(), vae.scale)
        if z.shape[1:] != LATENT or z.dtype != DTYPE:
            raise ValueError(f"Unexpected VAE output {z.shape} {z.dtype}")
        chunks.append(z)
    return torch.cat(chunks)


def save_latent(folder, ep, z):
    file = cache_path(folder, ep)
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(f".{os.getpid()}.part")
    z.view(torch.uint16).numpy().tofile(tmp)
    tmp.replace(file)


def buffered(pool, fn, items, depth):
    pending = {}
    for i in range(len(items)):
        while len(pending) < depth and (j := i + len(pending)) < len(items):
            pending[j] = pool.submit(fn, items[j])
        yield pending.pop(i).result()


class Data:
    """Only one rank's image latents and relevant T5 features reside on its device."""

    def __init__(self, doc, episodes, cfg, vae, device, *, stream=False):
        stride = cfg["stride"]
        self.offset = REPLAN // stride
        self.device = device
        codec = Codec()
        folder = cache_dir(doc, stride)
        n = sum(windows(ep, stride) for ep in episodes)
        self.z = torch.empty((n + len(episodes) * self.offset, *LATENT), device=device, dtype=DTYPE)
        self.q = torch.empty((n, 14), device=device)
        self.a = torch.empty((n, LENGTH, 14), device=device)
        self.valid = torch.empty((n, LENGTH), device=device, dtype=torch.bool)
        self.start = torch.empty(n, device=device, dtype=torch.long)
        self.task = torch.empty_like(self.start)
        lookup = {x: i for i, x in enumerate(sorted({e["instruction"] for e in episodes}))}
        self.text = torch.empty((len(lookup), 128, 4096), device=device, dtype=DTYPE)
        self.first = []
        self.filled = 0
        self.loader = self._load(episodes, stride, vae, codec, folder, lookup)
        if not stream:
            self.ensure(n)

    def ensure(self, stop):
        """Do not sample indices in an uninitialized GPU buffer."""
        stop = min(stop, len(self.start))
        while self.filled < stop:
            self.filled = next(self.loader)
        if stop == len(self.start) and next(self.loader, None) is not None:
            raise ValueError("Unexpected extra windows")

    def _load(self, episodes, stride, vae, codec, folder, lookup):
        device = self.device
        n = len(self.start)
        start = time.monotonic()
        from .rt_wam_prefetch import active

        source = active(folder)

        def read(ep):
            return read_episode(ep, stride, folder, codec, source)

        def language(t):
            return context("robotwin", PROMPT.format(task=t))

        with ThreadPoolExecutor(6) as pool, ThreadPoolExecutor(2) as writers:
            for k, x in enumerate(buffered(pool, language, list(lookup), 12)):
                self.text[k].copy_(x)
            saves = []
            i = j = 0
            for k, (ep, x, ctl) in enumerate(buffered(pool, read, episodes, 10), 1):
                if k % 50 == 0:
                    source = active(folder)
                m = windows(ep, stride)
                if not ctl[2][:, :REPLAN].all():
                    raise ValueError("Incomplete semantic endpoint")
                if x.dtype == torch.uint8:
                    x = encode(vae, x, device)
                    if not x.isfinite().all():
                        raise FloatingPointError(f"Nonfinite VAE features {ep['id']}")
                    saves.append(writers.submit(save_latent, folder, ep, x.cpu()))
                    if len(saves) > 8:
                        saves.pop(0).result()
                self.first.append(i)
                self.z[j : j + len(x)].copy_(x)
                self.start[i : i + m] = torch.arange(j, j + m, device=device)
                self.task[i : i + m] = lookup[ep["instruction"]]
                for buf, part in zip((self.q, self.a, self.valid), ctl, strict=True):
                    buf[i : i + m].copy_(torch.from_numpy(part))
                i += m
                j += len(x)
                if k % 100 == 0 or k == len(episodes):
                    print(
                        f"{device} {k}/{len(episodes)} episodes, {i} windows in {time.monotonic() - start:.1f}s",
                        flush=True,
                    )
                yield i
            for save in saves:
                save.result()
        if i != n or j != len(self.z) or not self.valid[:, :REPLAN].all():
            raise ValueError("Incomplete training trajectories")

    def batch(self, idx):
        j = self.start[idx]
        return (
            self.z[j],
            self.z[j + self.offset],
            self.q[idx],
            self.text[self.task[idx]],
            self.a[idx],
            self.valid[idx],
        )

    def order(self, n, seed, block=None):
        gen = torch.Generator(self.device).manual_seed(seed)
        # Only the streaming first epoch uses a blockwise shuffle. Episodes have
        # already been shuffled independently, before generating these windows.
        block = block or len(self.start)
        x = torch.cat(
            [
                i + torch.randperm(min(block, len(self.start) - i), device=self.device, generator=gen)
                for i in range(0, len(self.start), block)
            ]
        )
        return x.repeat(math.ceil(n / len(x)))[:n]


def prepare():
    """Optional warm start of the first-frame cache, without constructing either DiT."""
    import argparse
    import subprocess
    import sys

    from nomoswam.config import config
    from nomoswam.data.manifest import load_manifest
    from nomoswam.orchestration import store

    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    cfg = config("experiment/robotwin_wam")
    if args.pilot:
        cfg.update(cfg["pilot"])
    if args.rank is None:
        with store.lease():
            jobs = [
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "nomoswam.semantic.rt_wam_data",
                        *sys.argv[1:],
                        "--rank",
                        str(rank),
                    ],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(rank)},
                )
                for rank in range(cfg["gpus"])
            ]
            codes = [job.wait() for job in jobs]
            if any(codes):
                raise RuntimeError(codes)
        return
    from fastwam.models.wan22.helpers.loader import _load_registered_model
    from transformers.modeling_utils import no_init_weights

    torch.set_num_threads(1)
    doc = load_manifest("robotwin", 100)
    shards, _ = partition(split(doc, cfg), cfg)
    episodes = shards[args.rank] + doc["validation"][args.rank :: cfg["gpus"]]
    device = torch.device("cuda", 0)
    with no_init_weights():
        vae = _load_registered_model(str(VAE), "wan_video_vae", DTYPE, device=device).eval()
    # Bound host memory when preparing the full corpus.
    for i in range(0, len(episodes), 100):
        block = [
            e
            for e in episodes[i : i + 100]
            if not cache_path(cache_dir(doc, cfg["stride"]), e).is_file()
        ]
        if block:
            Data(doc, block, cfg, vae, device)
        print("ready", args.rank, min(len(episodes), i + 100), len(episodes), flush=True)


if __name__ == "__main__":
    prepare()
