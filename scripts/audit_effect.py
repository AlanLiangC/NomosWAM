"""Non-invasive gradient audit on a fixed sample of train windows, with the live training weights."""

import argparse
from statistics import mean

import torch

from nomoswam.config import RUNS, atomic, config
from nomoswam.data.manifest import load_manifest
from nomoswam.semantic.data import TASKS, Demonstrations, text_table
from nomoswam.semantic.effect import EffectModel


def measure(model, batch, table):
    parts = model.components(batch, table)
    params = list(model.policy.flow.parameters())
    imitation = torch.autograd.grad(parts[0], params, retain_graph=True)
    alignment = torch.autograd.grad(parts[3] * model.cfg["semantic"], params)

    def norm(grads):
        return sum(g.square().sum() for g in grads).sqrt()

    a, b = norm(imitation), norm(alignment)
    dot = sum((x * y).sum() for x, y in zip(imitation, alignment))
    return {
        "action": a.item(),
        "semantic": b.item(),
        "active": parts[4].item(),
        "cosine": (dot / (a * b)).item() if (a * b).item() else None,
    }


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cfg = config("experiment/effect")
    name = cfg["name"]
    doc = load_manifest("libero", 100)
    state = torch.load(RUNS / "experiments" / name / "resume.pt", map_location="cpu", weights_only=True)
    if state["config"] != cfg or state["manifest"] != doc["hash"]:
        raise ValueError("Unexpected config or split")
    step = state["step"]
    print("Auditing", name, step, flush=True)
    net = EffectModel(cfg).eval().requires_grad_(False)
    net.load_state_dict(state["model"])
    del state
    net.to(memory_format=torch.channels_last)
    net.policy.flow.requires_grad_(True)
    eps = [e for t in TASKS for e in [item for item in doc["train"] if item["task"] == t][:2]]
    demos = Demonstrations(doc, eps, "cpu")
    table = text_table("cpu")
    seed = 864
    torch.manual_seed(seed)
    rows = [
        measure(net, demos.batch(ix), table) for ix in demos.order(args.batches * 32, seed).split(32)
    ]
    a = mean(r["action"] for r in rows)
    b = mean(r["semantic"] for r in rows)
    cos = [r["cosine"] for r in rows if r["cosine"] is not None]
    stats = {
        "step": step,
        "batches": len(rows),
        "batch": 32,
        "seed": seed,
        "mean_action": a,
        "mean_weighted_semantic": b,
        "ratio": b / a,
        "zero": sum(r["semantic"] == 0 for r in rows),
        "active": mean(r["active"] for r in rows),
        "mean_nonzero_cos": mean(cos) if cos else None,
    }
    print(stats)
    atomic(
        RUNS / "reports" / name / f"gradient-{step}-{args.batches}.json", {"stats": stats, "rows": rows}
    )


if __name__ == "__main__":
    run()
