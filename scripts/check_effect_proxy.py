"""Rescore early and late policy outputs with the same final world model, on held-out episodes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import av
import numpy as np
import pyarrow.parquet as pq
import torch

from nomoswam.config import RUNS, atomic, config, read
from nomoswam.data.manifest import file_of, load_manifest
from nomoswam.data.samples import normalize
from nomoswam.orchestration import store
from nomoswam.semantic.data import TASKS, text_table
from nomoswam.semantic.effect import EffectModel, EffectPolicy
from nomoswam.semantic.frames import HORIZON, resize


def windows(ep, stats):
    frames = []
    for camera in ("image", "wrist_image"):
        with av.open(str(file_of(ep, camera))) as src:
            stream = src.streams.video[0]
            stream.thread_count = 1
            frames.append(np.stack([resize(f.to_ndarray(format="rgb24")) for f in src.decode(stream)]))
    t = pq.read_table(file_of(ep), columns=["observation.state", "action"], use_threads=False)

    def column(k, s):
        return normalize(np.asarray(t[k].to_pylist(), np.float32), stats[s], "libero")

    return np.stack(frames, axis=1), column("observation.state", "state"), column("action", "action")


@torch.inference_mode()
def audit(device, train=False):
    cfg = config("experiment/effect")
    root = RUNS / "experiments" / cfg["name"]
    doc = load_manifest("libero", 100)
    res = torch.load(root / "resume.pt", map_location="cpu", weights_only=True)
    if (
        res["manifest"] != doc["hash"]
        or res["config"] != cfg
        or res["step"] != read(root / "progress.json")["total"]
    ):
        raise ValueError("Requires the final checkpoint on the same demonstrations")
    model = EffectModel(cfg)
    model.load_state_dict(res["ema"])
    model = model.to(device, memory_format=torch.channels_last).eval()
    names = [1000, 5000, 15000, 25000, res["step"]]
    policies = []
    for step in names:
        path = root / "checkpoints" / f"s1-{step:07d}"
        policy = EffectPolicy(**read(path / "meta.json")["effect_policy"])
        policy.load_state_dict(torch.load(path / "policy.pt", weights_only=True, map_location="cpu"))
        policies.append(policy.to(device, memory_format=torch.channels_last).eval())
    table = text_table(device)
    generator = torch.Generator(device="cpu").manual_seed(362)
    rows = []
    episodes = doc["validation"]
    if train:
        episodes = [next(item for item in doc["train"] if item["task"] == e["task"]) for e in episodes]
    with ThreadPoolExecutor(6) as pool:
        for ep, (rgb, q, a) in zip(episodes, pool.map(lambda e: windows(e, doc["stats"]), episodes)):
            # No controls overlap. One state can end a block and begin the next one.
            ix = np.arange(0, len(a) - HORIZON, HORIZON)
            n = len(ix)
            images = torch.as_tensor(rgb[ix], device=device)
            states = torch.as_tensor(q[ix], device=device)
            demo = torch.as_tensor(a[ix[:, None] + np.arange(HORIZON)], device=device)
            text = table[TASKS.index(ep["task"])].expand(n, -1)
            noise = torch.randn(2 * n, HORIZON, 7, generator=generator).to(device)
            now = model.policy.encode(images, states)
            reversed_grip = demo.clone()
            reversed_grip[:, :, 6].neg_()
            controls = [demo, reversed_grip, demo.roll(n // 2, 0)]
            for policy in policies:
                z = policy.encode(images, states)
                cond = torch.cat([z, policy.language(text)], -1)
                controls.extend(policy.sample(cond.repeat(2, 1), noise).chunk(2))
            stack = torch.stack(controls)
            score = model.score(now, text, stack)
            if not torch.isfinite(score).all():
                raise ValueError("Invalid effect score")
            keys = ["reversed_grip", "shifted", *map(str, names)]
            for key, ixs in zip(keys, [[1], [2], *[[3 + 2 * i, 4 + 2 * i] for i in range(len(names))]]):
                diff = score[0] - score[ixs]
                rows.append(
                    {
                        "task": ep["task"],
                        "label": key,
                        "windows": n,
                        "examples": diff.numel(),
                        "corrected": int((diff > cfg["tolerance"]).sum()),
                        "action_mae": float((stack[ixs, :, :, :6] - demo[:, :, :6]).abs().mean()),
                        "different_grip": float(
                            ((stack[ixs, :, :, 6] > 0) != (demo[:, :, 6] > 0)).float().mean()
                        ),
                        "gap": float(diff.mean()),
                    }
                )
    if len(rows) != len(TASKS) * len(keys) or len({r["task"] for r in rows}) != len(TASKS):
        raise ValueError("Incomplete evaluation sample")
    result = {}
    for k in keys:
        data = [r for r in rows if r["label"] == k]
        stats = {
            m: np.average([r[m] for r in data], weights=[r["examples"] for r in data]).item()
            for m in ("action_mae", "different_grip", "gap")
        }
        stats.update(
            examples=sum(r["examples"] for r in data), corrected=sum(r["corrected"] for r in data)
        )
        result[k] = stats
        print(k, stats)
    atomic(
        RUNS / "reports" / cfg["name"] / ("proxy-train.json" if train else "proxy.json"),
        {"summary": result, "rows": rows, "episodes": episodes},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument(
        "--train", action="store_true", help="Use the first training trajectory of each task"
    )
    args = parser.parse_args()
    with store.lease(True) if args.cuda else nullcontext(True) as acquired:
        if not acquired:
            raise RuntimeError("GPU unavailable")
        audit("cuda" if args.cuda else "cpu", args.train)
