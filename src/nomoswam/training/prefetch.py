"""Overlap a single-node checkpoint read with model construction."""

import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch.distributed as dist


def _stage(source, root):
    start = time.monotonic()
    tmp = None
    try:
        tmp = tempfile.TemporaryDirectory(dir=root, prefix="nomos-resume-")
        shutil.copytree(source, tmp.name, dirs_exist_ok=True)
        print(f"Staged {source.name} in {time.monotonic() - start:.1f}s", flush=True)
        return tmp
    except OSError as exc:
        if tmp is not None:
            tmp.cleanup()
        print(f"Using original checkpoint after local copy failed: {exc}", flush=True)
        return None


def prefetch_resume(acc, source, **load_kwargs):
    """Return a loader. Only rank zero reads the shared checkpoint during startup."""
    root = os.getenv("NOMOS_RESUME_CACHE")
    world = acc.num_processes
    if not root or int(os.getenv("LOCAL_WORLD_SIZE", "1")) != world:
        return lambda: acc.load_state(str(source), **load_kwargs)
    future = None
    if acc.is_main_process:
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(_stage, source, Path(root))
        pool.shutdown(wait=False)

    def load():
        tmp = future.result() if future is not None else None
        paths = [tmp.name if tmp else str(source)]
        try:
            if world > 1:
                dist.broadcast_object_list(paths, src=0)
            acc.load_state(paths[0], **load_kwargs)
            acc.wait_for_everyone()
        finally:
            if tmp is not None:
                tmp.cleanup()

    return load
