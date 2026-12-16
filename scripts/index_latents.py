"""Index the verified, uncompressed VAE tar in place. Never extract thousands of files."""

import hashlib
import tarfile
import time
from pathlib import Path

from nomoswam.config import DATA, ROOT, RUNTIME, atomic
from nomoswam.data.manifest import load_manifest

archive = ROOT.parents[2] / "Artifacts/NomosWAM/cache" / DATA.name / "latent-v1.tar"
expected = (archive.parent / "SHA256SUMS").read_text().split()[0]
start = time.time()
sha = hashlib.sha256()
index = {}


class Stream:
    def __init__(self, stream):
        self.stream = stream

    def read(self, n):
        chunk = self.stream.read(n)
        sha.update(chunk)
        return chunk


with archive.open("rb") as src:
    stream = Stream(src)
    with tarfile.open(fileobj=stream, mode="r|", bufsize=1024 * 1024) as tar:
        for member in tar:
            if not member.isfile():
                continue
            p = Path(member.name)
            if p.parts[:2] != ("latent-v1", DATA.name) or p.suffix != ".pt":
                raise ValueError(p)
            key = "/".join(p.parts[2:])
            if key in index:
                raise ValueError(key)
            index[key] = (member.offset_data, member.size)
            if len(index) % 50000 == 0:
                print(len(index), round(time.time() - start, 2), flush=True)
            tar.members.clear()
    while stream.read(1024 * 1024):
        pass
if sha.hexdigest() != expected:
    raise ValueError("latent tar checksum mismatch")
for bench in ("libero", "robotwin"):
    doc = load_manifest(bench, 100)
    lengths = {(ep["suite"], ep["id"]): ep["length"] - 32 for ep in doc["train"]}
    n = 0
    for key in index:
        b, suite, name = key.split("/")
        if b != bench:
            continue
        i, t, count = map(int, name.removesuffix(".pt").split("-"))
        if count != 9 or not 0 <= t < lengths[suite, i]:
            raise ValueError(key)
        n += 1
    print(bench, n, sum(lengths.values()), flush=True)
    if bench == "libero" and n != sum(lengths.values()):
        raise ValueError("incomplete LIBERO")
    atomic(
        RUNTIME / "indexed-v1" / doc["hash"] / "index.json",
        {
            "manifest": doc["hash"],
            "path": str(archive),
            "sha256": expected,
            "bytes": archive.stat().st_size,
            "mtime": archive.stat().st_mtime_ns,
            "members": {k: v for k, v in index.items() if k.startswith(bench + "/")},
            "seconds": time.time() - start,
        },
    )
print("ok", sha.hexdigest(), time.time() - start)
