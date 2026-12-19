"""Static-shape training shared by short, independent trials and full data runs."""

import copy
import math
import time

import torch

from .data import Demonstrations, text_table
from .effect import METRICS, EffectModel


class Step:
    """Capture just forward/backward. Keep sample order, learning rates and optimizer outside."""

    def __init__(self, net, demos, table, indices):
        self.net, self.demos, self.table = net, demos, table
        self.indices = indices.clone()
        self.graph = None

    def backward(self):
        self.net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, self.metrics = self.net(self.demos.batch(self.indices), self.table)
        loss.backward()

    def run(self, indices, capture):
        self.indices.copy_(indices)
        if capture:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.backward()
        if self.graph is not None:
            self.graph.replay()
        else:
            self.backward()
        return self.metrics


def optimizer_for(net, cfg):
    vision, other, motion = [], [], []
    for name, param in net.named_parameters():
        if name.startswith("policy.motion."):
            motion.append(param)
        else:
            (vision if name.startswith("policy.backbone.") else other).append(param)
    return torch.optim.AdamW(
        [{"params": vision}, {"params": other}] + ([{"params": motion}] if motion else []),
        lr=cfg["lr"],
        weight_decay=0.01,
        betas=(0.9, 0.99),
        fused=True,
    )


def schedule(optimizer, cfg, step, total):
    ratio = min(step / cfg["warmup"], 1.0) * (0.6 + 0.4 * math.cos(math.pi * step / total))
    for group, key in zip(optimizer.param_groups, ("vision_lr", "lr", "motion_lr")):
        group["lr"] = cfg[key] * ratio


@torch.no_grad()
def smooth(ema, model, step, decay):
    # Include floating running statistics. Integer BN counters don't affect inference.
    dest, src = (
        list(m.parameters()) + [b for b in m.buffers() if b.is_floating_point()] for m in (ema, model)
    )
    torch._foreach_lerp_(dest, src, max(1.0 / step, 1.0 - decay))


def trial(cfg, doc, episodes, device, *, prepared=None):
    torch.manual_seed(cfg["seed"])
    table = text_table(device) if prepared is None else prepared[0]
    net = EffectModel(cfg, pretrained=True).to(device, memory_format=torch.channels_last)
    net.center(table if prepared is None else table[prepared[1].training_texts])
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    optimizer = optimizer_for(net, cfg)
    demos = Demonstrations(doc, episodes, device) if prepared is None else prepared[1]
    steps = cfg["steps"]
    batch = cfg["batch"]
    per_epoch = math.ceil(len(demos.start) / batch)
    history = []
    running = torch.zeros(len(METRICS), device=device)
    last = 0
    begin = time.monotonic()
    for i in range(steps):
        step = i + 1
        if i % per_epoch == 0:
            order = demos.order(batch * per_epoch, cfg["seed"] + i // per_epoch).view(-1, batch)
        ix = order[i % per_epoch]
        if not i:
            update = Step(net, demos, table, ix)
        schedule(optimizer, cfg, step, steps)
        metrics = update.run(ix, i == 6)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
        optimizer.step()
        smooth(ema, net, step, cfg["ema"])
        running[:-1] += metrics
        running[-1] += norm
        if step in (10, 100, steps) or step % 400 == 0:
            if not torch.isfinite(running).all():
                raise FloatingPointError(step)
            row = dict(zip(METRICS, (running / (step - last)).tolist()))
            row.update(
                step=step,
                elapsed=time.monotonic() - begin,
                peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            )
            print(row, flush=True)
            history.append(row)
            last = step
            running.zero_()
    return ema, history


class GradientMean:
    """One coalesced NCCL reduction outside the captured graph. Only transport uses BF16."""

    def __init__(self, model, dtype=torch.bfloat16):
        params = list(model.parameters())
        sizes = [p.numel() for p in params]
        self.params = params
        self.flat = torch.empty(sum(sizes), dtype=dtype, device=params[0].device)
        self.chunks = [s.view_as(p) for p, s in zip(params, self.flat.split(sizes))]

    @torch.no_grad()
    def __call__(self):
        import torch.distributed as dist

        grads = [p.grad for p in self.params]
        if any(g is None for g in grads):
            raise RuntimeError("A training parameter has no gradient")
        torch._foreach_copy_(self.chunks, grads)
        dist.all_reduce(self.flat, op=dist.ReduceOp.AVG)
        torch._foreach_copy_(grads, self.chunks)


@torch.no_grad()
def sync_buffers(net):
    import torch.distributed as dist

    # Training BN uses local minibatch statistics. Export the mean running
    # statistics across all shards. The remaining buffers are constant.
    bufs = [v for k, v in net.named_buffers() if k.endswith(("running_mean", "running_var"))]
    joined = torch.cat(bufs)
    dist.all_reduce(joined, op=dist.ReduceOp.AVG)
    torch._foreach_copy_(bufs, joined.split([b.numel() for b in bufs]))


@torch.no_grad()
def audit_params(net):
    """Check that every replica has exactly the same parameters, including after graph capture."""
    import torch.distributed as dist

    values = torch.cat([p.reshape(-1) for p in net.parameters()])
    reference = values.clone()
    dist.broadcast(reference, src=0)
    if not torch.equal(values, reference):
        raise RuntimeError("Policy or world model parameters drifted across GPUs")


def full(cfg, rank, device):
    import json

    import torch.distributed as dist

    from nomoswam.config import RUNS, atomic
    from nomoswam.data.manifest import load_manifest

    from .data import partition
    from .train import checkpoint

    folder = RUNS / "experiments" / cfg["name"]
    resume = folder / "resume.pt"
    rt = cfg.get("benchmark") == "robotwin"
    doc = load_manifest(cfg.get("benchmark", "libero"), 100)
    batch = cfg["batch"] // cfg["gpus"]
    if rt:
        from . import rt_config, rt_data, rt_frames, rt_text

        episodes = rt_config.training_episodes(doc, cfg)
        shards, steps = rt_data.partition(episodes, cfg["gpus"], batch, cfg["spacing"])
    else:
        shards, steps = partition(doc["train"], cfg["gpus"], batch)
    total = steps * cfg["epochs"]
    torch.manual_seed(cfg["seed"])
    if rt:
        table, lookup = rt_text.table(doc, False, device)
        train_ids = sorted({lookup[ep["instruction"]] for ep in doc["train"]})
    else:
        table = text_table(device)
    init = rt and "init_from" in cfg
    net = EffectModel(cfg, pretrained=not (resume.is_file() or init))
    if init and not resume.is_file():
        rt_config.initialize(net, cfg, doc)
    net.to(device, memory_format=torch.channels_last)
    if not init:
        net.center(table[train_ids] if rt else table)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    optimizer = optimizer_for(net, cfg)
    start = 0
    if resume.is_file():
        state = torch.load(resume, weights_only=True, map_location=device)
        if cfg != state["config"] or doc["hash"] != state["manifest"]:
            raise ValueError("Incompatible effect model resume state")
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        del state
    if start == total:
        return
    if rank == 0:
        print(
            f"{len(episodes if rt else doc['train'])} train episodes, {steps} steps per epoch, starting {start}/{total}.",
            sum(p.numel() for p in net.parameters()),
            "parameters.",
            flush=True,
        )
    audit_params(net)
    reducer = GradientMean(net)
    if rt:
        demos = rt_data.RoboTwinData(doc, shards[rank], device, lookup, cfg)
        print("GPU", rank, "ready", len(demos.start), "windows", flush=True)
    else:
        demos = Demonstrations(doc, shards[rank], device)
    running = torch.zeros(len(METRICS), device=device)
    dist.barrier()
    if rt and rank == 0 and "episodes_per_task" not in cfg:
        (rt_frames.root(doc) / "ram.json").unlink(missing_ok=True)
    last, clock = start, time.monotonic()
    for epoch in range(start // steps, cfg["epochs"]):
        order = demos.order(steps * batch, cfg["seed"] + epoch * cfg["gpus"] + rank).view(steps, batch)
        for index in range(max(0, start - epoch * steps), steps):
            step = epoch * steps + index + 1
            if step == start + 1:
                update = Step(net, demos, table, order[index])
            torch.cuda.manual_seed(cfg["seed"] + step * cfg["gpus"] + rank)
            schedule(optimizer, cfg, step, total)
            metrics = update.run(order[index], step == start + 7)
            reducer()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
            optimizer.step()
            smooth(ema, net, step, cfg["ema"])
            running[:-1] += metrics
            running[-1] += norm
            if step in (start + 10, total):
                audit_params(net)
                audit_params(ema)
            if step % cfg["log_every"] == 0 or step in (start + 1, start + 10, total):
                dist.all_reduce(running)
                if not torch.isfinite(running).all():
                    raise FloatingPointError(step)
                if rank == 0:
                    now = time.monotonic()
                    rate = (step - last) * cfg["batch"] / (now - clock)
                    row = dict(zip(METRICS, (running / ((step - last) * cfg["gpus"])).tolist()))
                    row.update(
                        step=step,
                        global_step=step,
                        stage=1,
                        epoch=epoch + 1,
                        total=total,
                        time=time.time(),
                        lr=optimizer.param_groups[1]["lr"],
                        samples_s=rate,
                        eta_s=(total - step) * cfg["batch"] / rate,
                        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                        candidates=cfg["candidates"],
                        semantic_weight=cfg["semantic"],
                    )
                    atomic(folder / "latest.json", row)
                    with (folder / "metrics.jsonl").open("a") as file:
                        file.write(json.dumps(row, allow_nan=False) + "\n")
                    print(json.dumps(row), flush=True)
                    clock = now
                running.zero_()
                last = step
            if step % cfg["save_every"] == 0 or step in (100, total):
                sync_buffers(net)
                sync_buffers(ema)
                if rank == 0:
                    checkpoint(
                        folder,
                        cfg,
                        doc,
                        step,
                        total,
                        net,
                        optimizer,
                        step in (100, 1000, total) or step % 5000 == 0,
                        ema=ema,
                    )
                dist.barrier()


def main():
    import argparse
    import os

    import torch.distributed as dist

    from nomoswam.config import config

    parser = argparse.ArgumentParser()
    parser.add_argument("--robotwin", action="store_true")
    parser.add_argument("--recovery", choices=("pilot", "full"))
    parser.add_argument("--ablation")
    parser.add_argument("--train-seed", type=int)
    args = parser.parse_args()
    if args.robotwin or args.recovery:
        from nomoswam.data.manifest import load_manifest

        from .rt_config import recovery_config, selected_config

        doc = load_manifest("robotwin", 100)
        cfg = recovery_config(doc, args.recovery == "pilot") if args.recovery else selected_config(doc)
    elif args.ablation:
        from .ablation import recipe

        cfg = recipe(args.ablation, args.train_seed)
    else:
        cfg = config("experiment/effect")
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != cfg["gpus"] or cfg["batch"] % cfg["gpus"]:
        raise ValueError("Mismatched batch and world size")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    dist.init_process_group("nccl", device_id=device)
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            full(cfg, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
