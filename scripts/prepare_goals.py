"""Supplement the first latents of 33-frame windows with standalone episode tails."""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import av
import numpy as np
import torch

from nomoswam.config import BENCH, WAN, atomic
from nomoswam.data.goals import goal_root, spatial
from nomoswam.data.manifest import file_of, load_manifest
from nomoswam.data.samples import compose


def tail(ep):
    streams = []
    start = ep["length"] - 32
    fps = BENCH[ep["bench"]]["fps"]
    for camera in BENCH[ep["bench"]]["cameras"]:
        frames = []
        with av.open(str(file_of(ep, camera))) as src:
            v = src.streams.video[0]
            v.thread_count = 1
            src.seek(int(start / fps / v.time_base), stream=v)
            for frame in src.decode(v):
                if round(frame.pts * frame.time_base * fps) == start + len(frames):
                    frames.append(frame.to_ndarray(format="rgb24"))
                    if len(frames) == 32:
                        break
        if len(frames) != 32:
            raise ValueError((ep, camera, len(frames)))
        streams.append(frames)
    return torch.from_numpy(np.stack([compose(pair, ep["bench"]) for pair in zip(*streams)]))


@torch.no_grad()
def main():
    from fastwam.models.wan22.helpers.loader import _load_registered_model

    started = time.time()
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    doc = load_manifest("libero", 100)
    root = goal_root(doc)
    root.mkdir(parents=True, exist_ok=True)
    name = root / f"tail-{rank:02d}-of-{world:02d}.pt"
    if name.exists() and name.with_suffix(".json").exists():
        return
    torch.cuda.set_device(rank)
    vae = _load_registered_model(
        str(WAN / "Wan2.2_VAE.pth"), "wan_video_vae", torch.bfloat16, f"cuda:{rank}"
    ).eval()
    episodes = doc["train"][rank::world]
    data = {}
    with ThreadPoolExecutor(4) as pool:
        workers = [pool.submit(tail, e) for e in episodes[:8]]
        for i, ep in enumerate(episodes):
            frames = workers.pop(0).result()
            if i + 8 < len(episodes):
                workers.append(pool.submit(tail, episodes[i + 8]))
            x = frames.cuda().permute(0, 3, 1, 2).contiguous().float().div_(127.5).sub_(1)
            z = vae.model.encode(x[:, :, None].bfloat16(), vae.scale)[:, :, 0]
            feat = spatial(z).half().cpu()
            if not torch.isfinite(feat).all():
                raise ValueError(ep)
            data[f"{ep['suite']}/{ep['id']}"] = feat
            if i % 40 == 0 and rank == 0:
                print(f"{i + 1}/{len(episodes)} {time.time() - started:.2f}s {feat.shape}", flush=True)
    torch.save(data, name.with_suffix(".tmp"))
    name.with_suffix(".tmp").replace(name)
    atomic(
        name.with_suffix(".json"),
        {
            "manifest": doc["hash"],
            "episodes": len(data),
            "rank": rank,
            "world": world,
            "frames": len(data) * 32,
            "started": started,
            "seconds": time.time() - started,
        },
    )
    print(rank, "done", len(data), time.time() - started, flush=True)


if __name__ == "__main__":
    main()
