"""RoboTwin input cache. Reuse all three cameras as two images for the unchanged shared backbone."""

import argparse
import math
import os
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from nomoswam.config import BENCH, RUNTIME, atomic, config
from nomoswam.data.manifest import file_of, load_manifest

STRIDE = 5
SIZE = 160
VIEWS = (2, SIZE, SIZE, 3)
BENCHMARK = "robotwin"
cv2.setNumThreads(1)


def frame_count(ep):
    return math.ceil(ep["length"] / STRIDE)


def pack(images):
    if len(images) != 3 or any(f.ndim != 3 or f.shape[-1] != 3 or f.dtype != np.uint8 for f in images):
        raise ValueError("Expected head, left wrist and right wrist RGB8 images")
    out = np.empty(VIEWS, np.uint8)
    for view, frame in enumerate(images):
        resize_into(frame, out, view)
    return out


def resize_into(frame, dest, view):
    # Preserve both independent wrists, in a fixed left-then-right order.
    h = SIZE if view == 0 else SIZE // 2
    region = dest[0] if not view else dest[1, (view - 1) * h : view * h]
    cv2.resize(frame, (SIZE, h), dst=region, interpolation=cv2.INTER_LINEAR)


def root(doc):
    return RUNTIME / f"robotwin-rgb-{SIZE}-s{STRIDE}-v1" / doc["hash"]


def path(folder, ep):
    return folder / f"{ep['id'] // 1000:03d}" / f"{ep['id']:05d}.bin"


def size(ep):
    return frame_count(ep) * math.prod(VIEWS) + 2 * ep["length"] * 14 * 4


def valid(file, ep):
    return file.is_file() and file.stat().st_size == size(ep)


def decode(args):
    folder, ep = args
    dest = path(folder, ep)
    n = ep["length"]
    tab = pq.read_table(
        file_of(ep), columns=["frame_index", "observation.state", "action"], use_threads=False
    )
    if not np.array_equal(tab["frame_index"].to_numpy(), np.arange(n)):
        raise ValueError(f"Frame index mismatch {ep}")
    controls = np.stack(
        [
            np.asarray(tab[c].combine_chunks().values).reshape(n, 14)
            for c in ("observation.state", "action")
        ]
    ).astype(np.float32)
    if not np.isfinite(controls).all() or not np.allclose(controls[0, 1:], controls[1, :-1], atol=1e-5):
        raise ValueError(f"RoboTwin action must target the next qpos {ep}")
    if not ((controls[..., [6, 13]] >= 0) & (controls[..., [6, 13]] <= 1)).all():
        raise ValueError(f"Invalid gripper range {ep}")
    frames = np.empty((frame_count(ep), *VIEWS), np.uint8)
    for view, camera in enumerate(BENCH[BENCHMARK]["cameras"]):
        with av.open(str(file_of(ep, camera))) as src:
            stream = src.streams.video[0]
            stream.thread_count = 1
            if (stream.width, stream.height, stream.average_rate) != (640, 480, 50):
                raise ValueError(f"Unexpected stream {ep} {camera}")
            count = 0
            for f in src.decode(stream):
                if abs(f.pts * f.time_base * 50 - count) > 0.01 or count >= n:
                    raise ValueError(f"Wrong timestamp {ep} {count}")
                if count % STRIDE == 0:
                    resize_into(f.to_ndarray(format="rgb24"), frames[count // STRIDE], view)
                count += 1
            if count != n:
                raise ValueError(f"Short video {ep} {camera} {count}")
    tmp = dest.with_suffix(f".{os.getpid()}.part")
    with tmp.open("wb") as f:
        frames.tofile(f)
        controls.tofile(f)
    if not valid(tmp, ep):
        raise OSError(f"Short write {tmp}")
    tmp.replace(dest)
    return ep["id"]


def split_screen(doc, screen, key="train"):
    return [
        e
        for task in screen["tasks"]
        for e in [x for x in doc[key] if x["task"] == task][: screen["episodes"]]
    ]


def prepare(workers, screen_only=False):
    doc = load_manifest(BENCHMARK, 100)
    cfg = config("experiment/robotwin_effect")["screen"]
    folder = root(doc)
    folder.mkdir(parents=True, exist_ok=True)
    quick = split_screen(doc, cfg) + split_screen(doc, cfg, "validation")
    quick_ids = {e["id"] for e in quick}
    other = [ep for ep in doc["train"] + doc["validation"] if ep["id"] not in quick_ids]
    random.Random(42).shuffle(other)
    full = quick + other
    for index in {e["id"] // 1000 for e in full}:
        (folder / f"{index:03d}").mkdir(exist_ok=True)
    print(folder, flush=True)
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for label, eps in [("screen", quick), ("full", other)]:
            pending = [e for e in eps if not valid(path(folder, e), e)]
            required = sum(size(e) for e in pending)
            print(label, len(pending), round(required / 2**30, 2), "GiB", flush=True)
            if required > shutil.disk_usage(folder).free:
                raise OSError("Insufficient space")
            for i, _ in enumerate(pool.map(decode, ((folder, e) for e in pending), chunksize=2), 1):
                if i % 100 == 0 or i == len(pending):
                    print(label, i, len(pending), round(time.monotonic() - start, 1), "s", flush=True)
            atomic(
                folder / f"{label}.json",
                {
                    "manifest": doc["hash"],
                    "episodes": len(quick if label == "screen" else full),
                    "stride": STRIDE,
                    "size": SIZE,
                },
            )
            if screen_only:
                break


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=56)
    a.add_argument("--screen-only", action="store_true")
    args = a.parse_args()
    prepare(args.workers, args.screen_only)
