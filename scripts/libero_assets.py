"""Download the exact assets for hf-libero without interactive prompts."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

REV = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
REPO = "lerobot/libero-assets"


def install(root):
    tree = json.loads(
        subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}?recursive=true&limit=1000",
            ]
        )
    )
    files = [x for x in tree if x["type"] == "file" and x["path"] != ".gitattributes"]
    if len(files) != 585:
        raise ValueError("Incomplete LIBERO asset listing")

    def one(x):
        path = root / x["path"]
        path.parent.mkdir(parents=True, exist_ok=True)

        def valid(path):
            if not path.is_file() or path.stat().st_size != x["size"]:
                return False
            data = path.read_bytes()
            if "lfs" in x:
                return hashlib.sha256(data).hexdigest() == x["lfs"]["oid"]
            return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == x["oid"]

        if not valid(path):
            tmp = path.with_suffix(path.suffix + ".download")
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/" + quote(x["path"])
            subprocess.run(["curl", "-fsSL", "--retry", "4", "-o", str(tmp), url], check=True)
            if not valid(tmp):
                raise ValueError(f"Asset checksum mismatch: {path}")
            tmp.replace(path)

    with ThreadPoolExecutor(12) as workers:
        list(workers.map(one, files))


if __name__ == "__main__":
    install(Path(sys.argv[1]))
