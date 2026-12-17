"""One-time pooling of the dataset's frozen T5 features, keyed by literal instructions."""

import os
from concurrent.futures import ThreadPoolExecutor

import torch

from nomoswam.config import PROMPT, config
from nomoswam.data.manifest import load_manifest
from nomoswam.data.samples import context

from .model import sentence
from .rt_frames import root, split_screen


def pooled(text):
    return sentence(context("robotwin", PROMPT.format(task=text)))


def table(doc, screen, device):
    file = root(doc) / ("language-screen.pt" if screen else "language.pt")
    data = torch.load(file, map_location="cpu", weights_only=True)
    if data["hash"] != doc["hash"]:
        raise ValueError("Text split mismatch")
    return data["vectors"].to(device), {v: i for i, v in enumerate(data["texts"])}


def prepare():
    doc = load_manifest("robotwin", 100)
    cfg = config("experiment/robotwin_effect")["screen"]
    folder = root(doc)
    folder.mkdir(parents=True, exist_ok=True)
    known = {}
    for screen in (True, False):
        eps = (
            split_screen(doc, cfg) + split_screen(doc, cfg, "validation")
            if screen
            else doc["train"] + doc["validation"]
        )
        texts = sorted({ep["instruction"] for ep in eps})
        file = folder / ("language-screen.pt" if screen else "language.pt")
        if file.exists() and torch.load(file, weights_only=True)["texts"] == texts:
            continue
        missing = [s for s in texts if s not in known]
        with ThreadPoolExecutor(16) as pool:
            for i, v in enumerate(pool.map(pooled, missing)):
                known[missing[i]] = v
                if i % 1000 == 0:
                    print(file.name, i, len(missing), flush=True)
        z = torch.stack([known[s] for s in texts])
        if not torch.isfinite(z).all() or (z.norm(dim=-1) < 1).any():
            raise ValueError("Invalid sentence")
        tmp = file.with_suffix(f".{os.getpid()}.tmp")
        torch.save({"texts": texts, "vectors": z, "hash": doc["hash"]}, tmp)
        tmp.replace(file)
        print(file.name, len(texts), "ready", flush=True)


if __name__ == "__main__":
    prepare()
