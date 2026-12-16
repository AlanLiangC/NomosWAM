"""Causal Wan frame features and indexed training data for the 100% intent runs."""

import io
import os
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from nomoswam.config import BENCH, DATA, RUNTIME, WAN, digest, read


def spatial(z):
    """Pool 2x2 within each view, retaining a spatial token at each grid cell."""
    return F.avg_pool2d(z.float(), 2).flatten(2).transpose(1, 2).contiguous()


def goal_root(doc):
    vae = WAN / "Wan2.2_VAE.pth"
    spec = [
        doc["hash"],
        DATA.name,
        BENCH[doc["benchmark"]],
        vae.stat().st_size,
        vae.stat().st_mtime_ns,
        "compose-rgb-pil-v1/wan22-bf16-first/pool2",
    ]
    return RUNTIME / "goals-v1" / digest(spec)


@lru_cache(maxsize=2)
def index(manifest):
    f = RUNTIME / "indexed-v1" / manifest / "index.json"
    if not f.is_file():
        return None, {}
    data = read(f)
    archive = Path(data["path"])
    stat = archive.stat()
    if data["manifest"] != manifest or (stat.st_size, stat.st_mtime_ns) != (
        data["bytes"],
        data["mtime"],
    ):
        raise ValueError("VAE archive changed. Re-run scripts/index_latents.py.")
    return os.open(archive, os.O_RDONLY), data["members"]


def cached_frame(manifest, ep, t):
    fd, offsets = index(manifest)
    entry = offsets.get(f"{ep['bench']}/{ep['suite']}/{ep['id']}-{t}-9.pt")
    if not entry:
        return None
    pos, size = entry
    return torch.load(io.BytesIO(os.pread(fd, size, pos)), map_location="cpu", weights_only=True)


def intent_sample(doc, ep, start, seed, idx, cache, variant):
    from nomoswam.config import EVAL

    from .samples import sample

    h = EVAL[ep["bench"]]["replan"] if variant == "E1" else None
    row = sample(ep, start, doc["stats"], True, cache, archive=doc["hash"] if cache else None, horizon=h)
    if variant == "E1":
        add_targets(row, doc, ep, start, seed, idx, cache)
    return row


def goal_choice(seed, idx, t, length):
    """No certified success frames here. Draw a later demonstration frame uniformly."""
    import random

    from nomoswam.config import INTENT

    if not 0 <= t <= length - 33:
        raise IndexError(t)
    rng = random.Random(f"intent-v1/{seed}/{idx}")
    route = rng.choices((0, 1, 2), weights=INTENT["E1"]["routes"])[0]
    fallback = route == 2 and length == t + 33
    if fallback:
        route = 1
    goal = rng.randrange(t + 33, length) if route == 2 else t + 32
    return route, goal, fallback


@lru_cache(maxsize=2)
def tails(root, manifest):
    result = {}
    for f in sorted(root.glob("tail-*.json")):
        if read(f)["manifest"] != manifest:
            raise ValueError("Mismatched goal split")
        result.update(torch.load(f.with_suffix(".pt"), map_location="cpu", mmap=True, weights_only=True))
    return result


@lru_cache(maxsize=2)
def complete_tails(root, manifest, episode_count):
    return len(tails(root, manifest)) == episode_count


def add_targets(row, doc, ep, start, seed, idx, cache):
    from nomoswam.config import EVAL

    from .samples import video

    bench = ep["bench"]
    route, goal, fallback = goal_choice(seed, idx, start, ep["length"])
    row.update(route=route, fallback=int(fallback), goal_offset=goal - start)
    times = [start + EVAL[bench]["replan"], start + 32, goal]
    # For the archived LIBERO split each start frame was encoded before any
    # later frames. Only the 32-frame suffix has no matching window.
    if (
        cache
        and bench == "libero"
        and index(doc["hash"])[0] is not None
        and complete_tails(goal_root(doc), doc["hash"], len(doc["train"]))
    ):
        features = {}
        for t in dict.fromkeys(times):
            if t < ep["length"] - 32:
                z = cached_frame(doc["hash"], ep, t)
                features[t] = spatial(z[None, :, 0])[0].half()
            else:
                tail = tails(goal_root(doc), doc["hash"])[f"{ep['suite']}/{ep['id']}"]
                features[t] = tail[t - ep["length"]]
        row["goal_features"] = torch.stack([features[t] for t in times])
    else:
        # The first two targets supervise the forward model. Reuse the 32-step
        # target on language and near routes. Group the VAE calls in the model.
        frames = {t: video(ep, t, 1)[:, 0] for t in dict.fromkeys(times)}
        row["goal_pixels"] = torch.stack([frames[t] for t in times])
