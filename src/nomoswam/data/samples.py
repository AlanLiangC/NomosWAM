import hashlib
import random
from functools import lru_cache
from itertools import islice

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from nomoswam.config import BENCH, DATA, PROMPT, RUNTIME

from .manifest import file_of


def normalize(x, stats, bench, inverse=False):
    s = {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}
    if BENCH[bench]["normalization"] == "minmax":
        scale = (s["max"] - s["min"]) / 2
        center = np.where(scale < 5e-5, s["min"], s["min"] + scale)
        scale = np.where(scale < 5e-5, 1, scale)
    else:
        center, scale = s["mean"], s["std"] + 1e-8
    return x * scale + center if inverse else np.clip((x - center) / scale, -5, 5)


def compose(rgb, bench):
    def resize(arr, w, h):
        return np.asarray(Image.fromarray(arr).resize((w, h), Image.Resampling.BILINEAR))

    if bench == "libero":
        return np.concatenate([resize(im, 224, 224) for im in rgb], axis=1)
    return np.concatenate(
        [resize(rgb[0], 320, 256), np.concatenate([resize(im, 160, 128) for im in rgb[1:]], axis=1)],
        axis=0,
    )


def decode(ep, camera, start, count):
    frames = []
    with av.open(str(file_of(ep, camera))) as source:
        stream = source.streams.video[0]
        stream.thread_count = 1
        # Seek to a keyframe. Use PTS, not decode order, for AV1.
        fps = BENCH[ep["bench"]]["fps"]
        if start:
            source.seek(int(start / fps / stream.time_base), stream=stream)
        for frame in source.decode(stream):
            idx = round(frame.pts * frame.time_base * fps)
            if idx == start + 4 * len(frames):
                frames.append(frame.to_ndarray(format="rgb24"))
                if len(frames) == count:
                    break
    if len(frames) != count:
        raise ValueError(f"Missing frames at {start} of {file_of(ep, camera)}")
    return frames


def video(ep, start, count):
    bench = ep["bench"]
    streams = [decode(ep, c, start, count) for c in BENCH[bench]["cameras"]]
    x = np.stack([compose(imgs, bench) for imgs in zip(*streams)])
    return torch.from_numpy(x).permute(3, 0, 1, 2).contiguous().float().div_(127.5).sub_(1)


def text_file(benchmark, prompt, local=False):
    base = RUNTIME / "text" if local else DATA / "text_embeds_cache"
    key = hashlib.sha256(prompt.encode()).hexdigest()
    return base / benchmark / f"{key}.t5_len128.wan22ti2v5b.pt"


@lru_cache(maxsize=128)
def context(bench, prompt):
    f = text_file(bench, prompt)
    if not f.exists():
        f = text_file(bench, prompt, True)
    obj = torch.load(f, map_location="cpu", weights_only=True)
    x = obj["context"]
    if x.shape != (128, 4096):
        raise ValueError(f"Bad context shape in {f}")
    return x.masked_fill(~obj["mask"].bool()[:, None], 0)


def current_state(ep, start):
    # Project only the state column, consume up to t and never return a sequence.
    source = pq.ParquetFile(file_of(ep))
    batches = source.iter_batches(columns=["observation.state"], batch_size=1, use_threads=False)
    return np.asarray(next(islice(batches, start, None)).column(0)[0].as_py(), dtype=np.float32)


def sample(ep, start, stats, labelled, cache=False, *, archive=None, horizon=None):
    bench = ep["bench"]
    if not 0 <= start <= ep["length"] - (33 if labelled else 1):
        raise IndexError(start)
    if (archive or horizon) and not labelled:
        raise ValueError("Future features require labelled windows")
    if labelled:
        table = pq.read_table(file_of(ep), columns=["observation.state", "action"], use_threads=False)
        rows = table.slice(start, 32)
        state = np.asarray(rows["observation.state"][0].as_py(), dtype=np.float32)
        action = np.array(rows["action"].to_pylist(), dtype=np.float32)
    else:
        state = current_state(ep, start)
    out = {
        "proprio": torch.from_numpy(normalize(state, stats["state"], bench)),
        "context": context(bench, PROMPT.format(task=ep["instruction"])),
    }
    if labelled:
        out["action"] = torch.from_numpy(normalize(action, stats["action"], bench))
    if horizon:
        q = np.asarray(
            [table["observation.state"][start + h].as_py() for h in (horizon, 32)], dtype=np.float32
        )
        out["future_proprio"] = torch.from_numpy(normalize(q, stats["state"], bench))
    if archive:
        from .goals import cached_frame

        latent = cached_frame(archive, ep, start)
        if latent is not None:
            out["latent"] = latent
    count = 9 if labelled else 1
    key = f"{DATA.name}/{bench}/{ep['suite']}/{ep['id']}-{start}-{count}.pt"
    cached = RUNTIME / "latent-v1" / key
    if "latent" in out:
        pass
    elif cache and cached.is_file():
        out["latent"] = torch.load(cached, map_location="cpu", weights_only=True)
    else:
        out["video"] = video(ep, start, count)
    if cache:
        out["cache_path"] = str(cached)
    return out


def collate(samples):
    """Allow a microbatch to contain both cache hits and misses."""
    from torch.utils.data import default_collate

    batch = {}
    for key in samples[0]:
        rows = [x[key] for x in samples]
        if key != "wrong" and "cache_path" in rows[0]:
            sources = []
            for row in rows:
                sources.append((row.pop("cache_path"), row.pop("latent", None), row.pop("video", None)))
            batch[key] = dict(default_collate(rows), sources=sources)
        else:
            batch[key] = default_collate(rows)
    return batch


class Windows(torch.utils.data.Dataset):
    """Epoch-local deterministic sample stream, resumable by index."""

    def __init__(self, doc, seed, mixed, cache=False, margins=None, intent=None):
        if intent and (doc.get("percent") != 100 or mixed):
            raise ValueError("Intent training requires fully labelled data")
        self.intent = intent
        self.doc, self.seed, self.mixed, self.cache = doc, seed, mixed, cache
        self.margins = margins
        self.current_pool = doc["train"] if doc.get("percent") == 100 else doc["unlabelled"]
        if mixed and not self.current_pool:
            raise ValueError("Missing current-only training pool")
        self.ends = np.cumsum([e["length"] - 32 for e in doc["train"]])

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, idx):
        mixed = self.mixed
        if isinstance(idx, tuple):
            idx, enabled = idx
            mixed = mixed and enabled
        i = int(np.searchsorted(self.ends, idx, side="right"))
        start = idx - (int(self.ends[i - 1]) if i else 0)
        ep = self.doc["train"][i]
        if self.intent:
            from .goals import intent_sample

            return {"label": intent_sample(self.doc, ep, start, self.seed, idx, self.cache, self.intent)}
        out = {"label": sample(ep, start, self.doc["stats"], True, self.cache)}
        if mixed:
            rng = random.Random(f"{self.seed}/{idx}")
            u = rng.choice(self.current_pool)
            out["unlabel"] = sample(
                u, rng.randrange(u["length"] - 32), self.doc["stats"], False, self.cache
            )
            if self.margins is not None:
                out["unlabel"]["margin"] = torch.tensor(self.margins[u["task"]], dtype=torch.float32)
            elif u["task"] == ep["task"]:
                ep = next(e for e in self.doc["train"] if e["task"] != u["task"])
            if self.margins is None:
                out["wrong"] = context(u["bench"], PROMPT.format(task=ep["instruction"]))
        return out
