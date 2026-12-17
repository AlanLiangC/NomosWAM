"""Read video while development rollouts run. RAM-only, optional and self-expiring."""

import ctypes
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nomoswam.config import atomic, config, read
from nomoswam.data.manifest import load_manifest

from .rt_wam_data import buffered, cache_dir, cache_path, frames, rgb, split

DIM = (384, 320, 3)
SIZE = 384 * 320 * 3


def _write(args):
    fd, offset, ep, stride, folder = args
    if cache_path(folder, ep).is_file():
        return None
    x = rgb(ep, stride)
    if (
        x.shape != (frames(ep, stride), *DIM)
        or os.pwrite(fd, memoryview(x).cast("B"), offset) != x.nbytes
    ):
        raise OSError(f"Short or malformed prefetch for {ep['id']}")
    return offset


def stage():
    import psutil

    doc = load_manifest("robotwin", 100)
    cfg = config("experiment/robotwin_wam")
    stride = cfg["stride"]
    folder = cache_dir(doc, stride)
    desc = folder / "ram.json"
    if active(folder) is not None:
        raise RuntimeError("A prefetcher is already attached to this dataset")
    pilot = split(doc, cfg | cfg["pilot"])
    seen = {ep["id"] for ep in pilot}
    rest = [e for e in doc["train"] if e["id"] not in seen]
    # Prepare longer trajectories first, matching the balanced GPU partition.
    episodes = pilot + doc["validation"] + sorted(rest, key=lambda e: -e["length"])
    todo = [e for e in episodes if not cache_path(folder, e).is_file()]
    if not todo:
        return
    needed = sum(frames(e, stride) * SIZE for e in todo)
    cap = Path("/sys/fs/cgroup/memory.max").read_text().strip()
    used = int(Path("/sys/fs/cgroup/memory.current").read_text())
    if (
        min(int(cap) - used if cap.isnumeric() else 1 << 60, psutil.virtual_memory().available)
        < needed + 160 * 2**30
    ):
        raise MemoryError("Insufficient available RAM for optional RGB prefetch")
    token = f"nomos-wam-{doc['hash'][:10]}-{os.getpid()}"
    fd = ctypes.CDLL(None, use_errno=True).memfd_create(token.encode(), 1)
    if fd < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    os.ftruncate(fd, needed)
    offsets = {}
    record = {"token": token, "pid": os.getpid(), "fd": fd, "size": needed, "offsets": offsets}
    atomic(desc, record)
    start = time.monotonic()
    print(f"Preparing {len(todo)} episodes in at most {needed / 2**30:.1f} GiB RAM", flush=True)
    try:
        jobs = []
        pos = 0
        for ep in todo:
            jobs.append((fd, pos, ep, stride, folder))
            pos += frames(ep, stride) * SIZE
        # CPU-only workers inherit the same anonymous file. No RGB copies over IPC.
        with ProcessPoolExecutor(40, mp_context=multiprocessing.get_context("fork")) as pool:
            for i, offset in enumerate(buffered(pool, _write, jobs, 96), 1):
                if not desc.is_file() or time.monotonic() - start > 10800:
                    return
                ep = todo[i - 1]
                if offset is not None:
                    offsets[ep["id"]] = offset
                if i % 100 == 0 or i == len(todo):
                    atomic(desc, record)
                    print(
                        i,
                        round(time.monotonic() - start, 1),
                        round(jobs[i - 1][1] / 2**30, 2),
                        flush=True,
                    )
        while desc.exists() and time.monotonic() - start < 10800:
            time.sleep(5)
    finally:
        if desc.exists() and read(desc)["token"] == token:
            desc.unlink()
        os.close(fd)


def active(folder):
    try:
        desc = read(folder / "ram.json")
        file = Path(f"/proc/{int(desc['pid'])}/fd/{int(desc['fd'])}")
        if (
            os.readlink(file) == f"/memfd:{desc['token']} (deleted)"
            and file.stat().st_size == desc["size"]
        ):
            return file, desc["offsets"]
    except OSError:
        pass
    return None


def fetch(ep, stride, source):
    if source is None or str(ep["id"]) not in source[1]:
        return rgb(ep, stride)
    n = frames(ep, stride)
    try:
        data = np.fromfile(source[0], dtype=np.uint8, count=n * SIZE, offset=source[1][str(ep["id"])])
        if data.size == n * SIZE:
            return data.reshape(n, *DIM)
    except OSError:
        pass
    return rgb(ep, stride)


if __name__ == "__main__":
    stage()
