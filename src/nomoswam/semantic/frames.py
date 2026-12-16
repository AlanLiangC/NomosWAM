"""One-time decoding of train RGB episodes, strictly aligned with the action clock."""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import av
import numpy as np
from PIL import Image

from nomoswam.config import BENCH, EVAL, RUNTIME, atomic, read
from nomoswam.data.manifest import file_of, load_manifest, location

SIZE = 224
HORIZON = 10


def check_protocol():
    """Check both cameras even on a cache hit. Their native sizes matter before resizing."""
    spec = BENCH["libero"]
    size = EVAL["libero"]["render_size"]
    if spec["size"] != [SIZE, 2 * SIZE] or spec["cameras"] != ["image", "wrist_image"]:
        raise ValueError("Semantic policy requires agent view followed by wrist view")
    if EVAL["libero"]["replan"] != HORIZON or spec["fps"] != 20:
        raise ValueError("Expected 10-step action chunks at 20 Hz")
    for suite in spec["suites"]:
        meta = read(location("libero", suite) / "meta/info.json")
        for camera in spec["cameras"]:
            shape = meta["features"]["observation.images." + camera]["shape"]
            if shape != [size, size, 3] or meta["fps"] != spec["fps"]:
                raise ValueError(
                    f"{suite} {camera}: data {shape} at {meta['fps']} Hz, expected {size} square at {spec['fps']} Hz"
                )


def root(doc):
    return RUNTIME / f"libero-rgb-{SIZE}-v1" / doc["hash"]


def path(folder, ep):
    return folder / f"{ep['suite']}-{ep['id']}.rgb"


def shape(ep):
    return (ep["length"], 2, SIZE, SIZE, 3)


def render(frames):
    return np.stack([resize(f) for f in frames])


def resize(frame):
    return np.asarray(Image.fromarray(frame).resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def valid(file, ep):
    return file.is_file() and file.stat().st_size == int(np.prod(shape(ep)))


def decode(folder, ep):
    dest = path(folder, ep)
    if valid(dest, ep):
        return
    out = np.empty(shape(ep), np.uint8)
    for view, cam in enumerate(BENCH["libero"]["cameras"]):
        with av.open(str(file_of(ep, cam))) as video:
            stream = video.streams.video[0]
            if (stream.width, stream.height) != (EVAL["libero"]["render_size"],) * 2:
                raise ValueError(f"Unexpected native camera resolution {cam} {ep}")
            stream.thread_count = 1
            count = 0
            for frame in video.decode(stream):
                position = frame.pts * stream.time_base * BENCH["libero"]["fps"]
                if abs(position - count) > 0.01 or count >= len(out):
                    raise ValueError(f"Invalid frame timestamp {cam} {dest} {count} {position}")
                out[count, view] = resize(frame.to_ndarray(format="rgb24"))
                count += 1
            if count != len(out):
                raise ValueError(f"Expected {len(out)} frames, got {count} in {dest}")
    tmp = dest.with_suffix(f".{os.getpid()}.part")
    try:
        out.tofile(tmp)
        if not valid(tmp, ep):
            raise OSError(f"Short write to {tmp}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def prepare(workers=32):
    check_protocol()
    doc = load_manifest("libero", 100)
    folder = root(doc)
    folder.mkdir(exist_ok=True, parents=True)
    pending = [ep for ep in doc["train"] if not valid(path(folder, ep), ep)]
    size = sum(int(np.prod(shape(ep))) for ep in pending)
    if size > shutil.disk_usage(folder).free:
        raise OSError(f"{folder} needs {size} bytes")
    print(f"{folder}: {len(pending)} episodes to decode, {size / 2**30:.2f} GiB", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(lambda ep: decode(folder, ep), pending), 1):
            if i % 50 == 0 or i == len(pending):
                print(f"Decoded {i}/{len(pending)}", flush=True)
    atomic(folder / "ready.json", {"split": doc["hash"], "episodes": len(doc["train"])})


if __name__ == "__main__":
    prepare()
