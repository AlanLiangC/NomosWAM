"""Resume public RoboTwin archives and verify the official LFS hashes."""

import argparse
import hashlib
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FILES = {
    "embodiments": (219847741, "85ffeff55a5066def5931224a85cfa3f8abaa1fbf779bd17789a7fb3f85bc789"),
    "objects": (3737778549, "6aa56b3cf1e1064f7c809308144da36b00815f8b137fef2d7e4de856f8becf27"),
    "background_texture": (
        10970687027,
        "54ede0fb5b783e0faa2bc98720d3affd6ca3bb9280b225b48c1aafaf31473070",
    ),
}


def fetch(base, name, workers):
    size, sha = FILES[name]
    dst = base / (name + ".zip")
    url = f"https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/main/{name}.zip"
    dst.touch()
    # Persist small byte ranges. Reuse partial downloads after connection resets.
    block = 16 * 1024**2
    chunks = []
    for start in range(dst.stat().st_size, size, block):
        end = min(start + block, size)
        for suffix in ("part", "prefetch"):
            f = base / (name + f".{start}.{suffix}")
            if f.is_file() and 0 < f.stat().st_size <= end - start:
                n = f.stat().st_size
                chunks.append((start, n, f))
                start += n
                break
        for off in range(start, end, 2**21):
            chunks.append((off, min(end - off, 2**21), base / f"{name}.{off}.range"))

    def part(spec):
        start, count, f = spec
        if not f.exists() or f.stat().st_size != count:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "5",
                    "--retry-all-errors",
                    "--max-time",
                    "400",
                    "--range",
                    f"{start}-{start + count - 1}",
                    "-o",
                    str(f),
                    url,
                ],
                check=True,
            )
        if f.stat().st_size != count:
            raise OSError("Server returned the wrong byte range")
        return f

    with ThreadPoolExecutor(workers) as ex, dst.open("ab") as out:
        for f in ex.map(part, chunks):
            out.write(f.read_bytes())
            out.flush()
            f.unlink()
            print(name, out.tell(), size, flush=True)
    checksum = hashlib.sha256()
    with dst.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            checksum.update(b)
    if checksum.hexdigest() != sha:
        raise ValueError(f"Integrity failure: {dst}")
    with zipfile.ZipFile(dst) as z:
        z.extractall(base / "assets")
    print(name, "verified and unpacked", flush=True)


def eval_textures(base, workers):
    """RoboTwin eval_mode selects only unseen textures. Use the pinned ZIP index and per-entry CRCs."""
    folder = base / "assets/background_texture/unseen"
    if folder.is_dir() and len(list(folder.glob("*.png"))) == 1000:
        return
    end = FILES["background_texture"][0]
    last = end - 2097152
    expected = "7f9712d8a6e6ed35bcd539259bd980c8764790eb4c39f6759717e1a2afc7ec14"
    url = "https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/main/background_texture.zip"

    def part(pair):
        a, b = pair
        path = base / f"eval-textures.{a}"
        if not path.exists() or path.stat().st_size != b - a:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "8",
                    "--retry-all-errors",
                    "--max-time",
                    "320",
                    "--range",
                    f"{a}-{b - 1}",
                    "-o",
                    str(path),
                    url,
                ],
                check=True,
            )
        if path.stat().st_size != b - a:
            raise ValueError("Invalid byte range")
        return path

    tail = part((last, end)).read_bytes()
    if hashlib.sha256(tail).hexdigest() != expected:
        raise ValueError("Texture archive index changed")
    sparse = base / "eval-textures.zip"
    with sparse.open("wb") as f:
        f.seek(last)
        f.write(tail)
    with zipfile.ZipFile(sparse) as z:
        rows = [z.getinfo(f"background_texture/unseen/{i}.png") for i in range(1000)]
        start = min(r.header_offset for r in rows)
    chunks = [(a, min(last, a + 2**21)) for a in range(start, last, 2**21)]
    with sparse.open("r+b") as f, ThreadPoolExecutor(workers) as pool:
        f.seek(start)
        for i, path in enumerate(pool.map(part, chunks)):
            f.write(path.read_bytes())
            if i % 20 == 0:
                print("unseen textures", i, len(chunks), flush=True)
    tmp = base / "staging"
    with zipfile.ZipFile(sparse) as z:
        for i in range(1000):
            z.extract(f"background_texture/unseen/{i}.png", tmp)
    folder.parent.mkdir(parents=True, exist_ok=True)
    (tmp / "background_texture/unseen").replace(folder)
    sparse.unlink()
    for a, b in chunks:
        (base / f"eval-textures.{a}").unlink()
    print("unseen textures verified and unpacked", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--full-textures", action="store_true")
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if name == "background_texture" and not args.full_textures:
            eval_textures(args.directory, args.workers)
        else:
            fetch(args.directory, name, args.workers)
