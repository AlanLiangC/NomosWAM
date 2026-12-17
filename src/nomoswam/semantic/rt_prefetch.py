"""Optional single-node RAM read-ahead during screening. No extra on-disk copy."""

import mmap
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from nomoswam.config import atomic, read
from nomoswam.data.manifest import load_manifest

from .rt_frames import path, root, size


def layout(doc):
    offsets = {}
    total = 0
    for ep in doc["train"]:
        offsets[ep["id"]] = total
        total += size(ep)
    return offsets, total


def fetch():
    doc = load_manifest("robotwin", 100)
    folder = root(doc)
    offsets, total = layout(doc)
    token = f"nomos-rt-{doc['hash'][:10]}-{os.getpid()}"
    print("Waiting for validated RGB frames", flush=True)
    while not (folder / "full.json").exists():
        time.sleep(2)
    cap = Path("/sys/fs/cgroup/memory.max")
    if (
        cap.exists()
        and cap.read_text().strip().isdigit()
        and int(cap.read_text()) - int(cap.with_name("memory.current").read_text()) < total * 2
    ):
        raise MemoryError("Insufficient spare memory for optional RAM prefetch")
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create(token)
    else:
        # Some conda Pythons target older glibc versions.
        import ctypes

        fd = ctypes.CDLL(None, use_errno=True).memfd_create(token.encode(), 1)
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
    os.ftruncate(fd, total)
    desc = folder / "ram.json"
    started = time.monotonic()
    with mmap.mmap(fd, total) as buf:

        def load(e):
            offset = offsets[e["id"]]
            with path(folder, e).open("rb", buffering=0) as f:
                if f.readinto(memoryview(buf)[offset : offset + size(e)]) != size(e):
                    raise OSError(f"Short read {e}")

        print("Reading", total / 2**30, "GiB", flush=True)
        with ThreadPoolExecutor(64) as pool:
            for i, f in enumerate(as_completed([pool.submit(load, e) for e in doc["train"]]), 1):
                f.result()
                if i % 1000 == 0:
                    print("episodes", i, "seconds", round(time.monotonic() - started, 1), flush=True)
        atomic(desc, {"hash": doc["hash"], "pid": os.getpid(), "fd": fd, "token": token})
        print("RAM ready", time.monotonic() - started, flush=True)
        try:
            while time.monotonic() - started < 7200 and desc.exists() and read(desc)["token"] == token:
                time.sleep(2)
        finally:
            if desc.exists() and read(desc)["token"] == token:
                desc.unlink()
    os.close(fd)


def open_cache(doc):
    file = root(doc) / "ram.json"
    if not file.exists():
        return None
    try:
        info = read(file)
        target = Path(f"/proc/{int(info['pid'])}/fd/{int(info['fd'])}")
        offsets, total = layout(doc)
        if (
            info["hash"] != doc["hash"]
            or os.readlink(target) != f"/memfd:{info['token']} (deleted)"
            or target.stat().st_size != total
        ):
            return None
        return np.memmap(target, dtype=np.uint8, mode="r", shape=(total,)), offsets
    except OSError:
        return None


if __name__ == "__main__":
    fetch()
