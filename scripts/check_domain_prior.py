"""Independent CPU pilot of the M4 text-only teacher on LIBERO.

No policy weights, test rollouts or official gate decisions are modified.
Use the first two train windows per task in the seed-42 training stream.
"""

import argparse
import random
import time
from collections import Counter

import numpy as np
import torch
from torch.utils.data import default_collate

from nomoswam.config import PROMPT, RUNS, atomic, read
from nomoswam.data.manifest import load_manifest
from nomoswam.data.samples import Windows, collate, context, sample
from nomoswam.evaluation.metrics import task_rate
from nomoswam.models.bridge import prior_mode, video_flow
from nomoswam.models.nomos import create
from nomoswam.objectives.flow import corrupt, flow_loss, semantic_score
from nomoswam.training.semantic import paired_noise


def training_windows(ds):
    counts = Counter()
    chosen = []
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(100042))
    for idx in order.tolist():
        ep = ds.doc["train"][int(np.searchsorted(ds.ends, idx, side="right"))]
        task = ep["task"]
        if counts[task] >= 2:
            continue
        counts[task] += 1
        chosen.append(idx)
        if len(chosen) == 80:
            break
    if len(counts) != 40 or len(chosen) != 80:
        raise ValueError("Need two training windows in every LIBERO task")
    random.Random(42).shuffle(chosen)
    return chosen


def other_prompts(ctx):
    """Pick the next different task within this training batch only."""
    index = [
        next(
            j % len(ctx)
            for j in range(i + 1, i + len(ctx))
            if not torch.equal(ctx[i], ctx[j % len(ctx)])
        )
        for i in range(len(ctx))
    ]
    return ctx[index]


@torch.no_grad()
def compare_prior(net, doc, start, draws=1, base_rows=None):
    eps = doc["validation"]
    if len({e["task"] for e in eps}) != 40 or len(eps) != 40:
        raise ValueError("LIBERO pilot requires a single held-out window per task")
    rows = []
    for i in range(0, len(eps), 4):
        group = eps[i : i + 4]
        batch = default_collate([sample(e, (e["length"] - 33) // 2, doc["stats"], True) for e in group])
        z = net.latent(batch)
        x, y = z[:, :, :1], z[:, :, 1:]
        correct = net.move(batch["context"])
        wrong = net.move(
            torch.stack(
                [
                    context("libero", PROMPT.format(task=eps[(i + j + 1) % len(eps)]["instruction"]))
                    for j in range(len(group))
                ]
            )
        )
        table = [{"task": e["task"], "episode": e["id"]} for e in group]
        for draw in range(draws):
            t, noise = paired_noise(net, y, 2026 + i + 1000 * draw)
            tau = t[:, None, None, None, None]
            noisy = (1 - tau) * y.float() + tau * noise.float()
            xt = torch.cat([x, noisy.to(x)], 2)
            tv = (t * net.core.train_video_scheduler.num_train_timesteps).to(x)
            for mode in ("base", "domain"):
                if mode == "base" and draw and base_rows is not None:
                    for j, r in enumerate(table):
                        cached = base_rows[i + j]
                        if (
                            r["task"] != cached["task"]
                            or r["episode"] != cached["episode"]
                            or r["base_samples"][0] != cached["base_samples"][0]
                        ):
                            raise ValueError("Base clip or first-draw error differs from cached pilot")
                        r["base_samples"].append(cached["base_samples"][draw])
                    continue
                with prior_mode(net.adapters, mode):
                    v = video_flow(
                        net.core, xt.repeat(2, 1, 1, 1, 1), tv.repeat(2), torch.cat([correct, wrong])
                    )
                    a, b = (
                        (v.float() - (noise.float() - y.float()).repeat(2, 1, 1, 1, 1))
                        .square()
                        .flatten(1)
                        .mean(1)
                        .chunk(2)
                    )
                for r, u, w in zip(table, a, b):
                    r.setdefault(f"{mode}_samples", []).append(float(w - u))
        for r in table:
            for mode in ("base", "domain"):
                r[f"{mode}_delta"] = float(np.mean(r[f"{mode}_samples"]))
                r[mode] = int(r[f"{mode}_delta"] > 0)
        rows += table
        print("evaluated", len(rows), time.monotonic() - start, flush=True)
    return {"rows": rows, **{k: task_rate(rows, k) for k in ("base", "domain")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ranking",
        action="store_true",
        help="Add a matched-vs-mismatched text ranking term to the CPU pilot",
    )
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="Reuse the trained teacher and average over eight noise draws per task",
    )
    parser.add_argument(
        "--reuse-base",
        action="store_true",
        help="Reuse the seven remaining frozen predictions from the matching --repeat run",
    )
    args = parser.parse_args()
    if args.reuse_base and not (args.repeat and args.ranking):
        parser.error("--reuse-base requires --repeat --ranking")
    start = time.monotonic()
    torch.manual_seed(42)
    doc = load_manifest("libero", 100)
    out = RUNS / "diagnostics" / ("libero-ranking-42" if args.ranking else "libero-domain-42")
    out.mkdir(parents=True, exist_ok=True)
    net = create("libero", "M4", "cpu", inference=True)
    net.requires_grad_(False).eval()
    for adapter in net.adapters:
        adapter.domain.requires_grad_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    if args.repeat:
        original = read(out / "report.json")
        if original["manifest"] != doc["hash"]:
            raise ValueError("Incompatible domain pilot data")
        saved = torch.load(out / "teacher.pt", map_location="cpu", weights_only=True)
        if set(saved) != {k for k, v in net.named_parameters() if v.requires_grad}:
            raise ValueError("Mismatched domain weights")
        with torch.no_grad():
            for name, p in net.named_parameters():
                if name in saved:
                    p.copy_(saved[name])
        base_rows = None
        if args.reuse_base:
            cached = read(RUNS / "diagnostics" / "libero-domain-42" / "repeat.json")
            if cached["manifest"] != doc["hash"] or cached["draws"] != 8:
                raise ValueError("Incompatible base pilot")
            base_rows = cached["rows"]
        result = compare_prior(net, doc, start, 8, base_rows)
        result.update(ranking=args.ranking, reused_base=args.reuse_base)
        result.update(manifest=doc["hash"], device="cpu", seconds=time.monotonic() - start, draws=8)
        for r, ref in zip(result["rows"], original["rows"], strict=True):
            if r["task"] != ref["task"] or any(
                int(r[k + "_samples"][0] > 0) != ref[k] for k in ("base", "domain")
            ):
                raise ValueError("First draw not reproducible")
        atomic(out / "repeat.json", result)
        print(result["base"], result["domain"], flush=True)
        return
    masters = [p.detach().float().clone().requires_grad_(True) for p in params]
    opt = torch.optim.AdamW(masters, lr=1e-4, weight_decay=0.01)
    ds = Windows(doc, "42/1/0", False, cache=True)
    chosen = training_windows(ds)
    print("model ready", len(params), time.monotonic() - start, flush=True)
    torch.manual_seed(142)
    losses = []
    for i in range(0, len(chosen), 4):
        batch = collate([ds[idx] for idx in chosen[i : i + 4]])["label"]
        z = net.latent(batch)
        noisy, t, target = corrupt(z[:, :, 1:], net.core.train_video_scheduler)
        ctx = net.move(batch["context"])
        drop = torch.rand(len(z), 1, 1) < net.cfg["text_dropout"]
        with prior_mode(net.adapters, "domain"):
            xt = torch.cat([z[:, :, :1], noisy], 2)
            v = video_flow(net.core, xt, t, torch.where(drop, net.empty, ctx))
            loss = flow_loss(v, target, net.core.train_video_scheduler, t)
            if args.ranking and not drop.all():
                keep = ~drop.flatten()
                wrong = video_flow(net.core, xt[keep], t[keep], other_prompts(ctx)[keep])
                gap = semantic_score(v[keep], wrong, target[keep])
                loss = loss + 0.01 * torch.nn.functional.softplus(-gap / 0.01).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite domain loss")
            loss.backward()
        with torch.no_grad():
            for p, m in zip(params, masters):
                m.grad = p.grad.float()
                p.grad = None
            norm = torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            for p, m in zip(params, masters):
                p.copy_(m)
        losses.append(float(loss.detach()))
        print(
            "domain update", len(losses), losses[-1], float(norm), time.monotonic() - start, flush=True
        )
    torch.save({k: v.detach() for k, v in net.named_parameters() if v.requires_grad}, out / "teacher.pt")
    result = compare_prior(net, doc, start)
    result.update(
        manifest=doc["hash"],
        train_indices=chosen,
        losses=losses,
        ranking=args.ranking,
        device="cpu",
        seconds=time.monotonic() - start,
    )
    atomic(out / "report.json", result)
    print(result["base"], result["domain"], flush=True)


if __name__ == "__main__":
    main()
