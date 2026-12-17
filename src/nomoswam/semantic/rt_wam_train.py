"""One-pass joint adaptation on the eight-card node. No auxiliary pretraining phase."""

import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist

from nomoswam.config import RUNS, atomic, config, read
from nomoswam.data.manifest import load_manifest
from nomoswam.orchestration import dispatch, store

from .effect_train import GradientMean, audit_params, smooth
from .rt_wam import DTYPE, LENGTH, REPLAN, SHA, WEIGHTS, Codec, backbone, prefill, velocity, verify_files
from .rt_wam_data import Data, partition, split, windows
from .rt_wam_effect import METRICS, Alignment
from .train import save


def settings(pilot):
    cfg = config("experiment/robotwin_wam")
    short = cfg.pop("pilot")
    if cfg["release"] != SHA[WEIGHTS] or cfg["semantic"] <= 0:
        raise ValueError("Expected pinned backbone and positive semantic weight")
    if pilot:
        cfg.update(short)
        cfg["name"] += "-pilot"
    return cfg


def location(cfg):
    return RUNS / "experiments" / cfg["name"]


class Step:
    def __init__(self, align, core, data, indices):
        self.model, self.core, self.data = align, core, data
        self.idx = indices.clone()
        self.graph = None

    def backward(self):
        self.model.zero_grad(set_to_none=True)
        loss, self.metrics = self.model(self.core, self.data.batch(self.idx))
        loss.backward()

    def run(self, idx, capture):
        self.idx.copy_(idx)
        if capture:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.backward()
        if self.graph is None:
            self.backward()
        else:
            self.graph.replay()
        return self.metrics


def save_step(cfg, doc, net, ema, opt, step, total, export):
    folder = location(cfg)
    save(
        folder / "resume.pt",
        {
            "config": cfg,
            "manifest": doc["hash"],
            "step": step,
            "model": net.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": opt.state_dict(),
        },
    )
    row = {"experiment": folder.name, "step": step, "total": total, "global_step": step, "stage": 1}
    if export:
        tag = f"s1-{step:07d}"
        row.update(
            id=folder.name + "-" + tag,
            tag=tag,
            benchmark="robotwin",
            created=time.time(),
            seed=cfg["seed"],
            manifest=doc["hash"],
            percent=100,
            smoke=False,
            variant="Semantic",
            validation={},
            stats=doc["stats"],
            wam_policy={k: cfg[k] for k in ("layers", "rank", "release")},
        )
        ckpt = folder / "checkpoints" / tag
        ckpt.mkdir(parents=True, exist_ok=True)
        save(ckpt / "policy.pt", ema.policy.state_dict())
        atomic(ckpt / "meta.json", row)
    atomic(folder / "progress.json", row)


def rate(opt, cfg, step, total):
    ratio = min(1.0, step / cfg["warmup"]) * (0.55 + 0.45 * math.cos(math.pi * step / total))
    for group, key in zip(opt.param_groups, ("adapter_lr", "proxy_lr"), strict=True):
        group["lr"] = ratio * cfg[key]


def grad_audit(align, core, data, batch):
    # Measure the actual correction at trained weights. Each GPU audits its own shard.
    params = list(align.policy.parameters())
    result = torch.zeros(5, device=core.device)
    indices = data.order(4 * batch, 2801 + dist.get_rank())
    for ix in indices.split(batch):
        parts = align.losses(core, data.batch(ix))

        def norm(loss):
            grads = torch.autograd.grad(loss, params)
            return torch.stack([g.float().square().sum() for g in grads]).sum().sqrt()

        a = norm(parts[0])
        s = norm(align.cfg["semantic"] * parts[3])
        result += torch.stack([a, s, parts[4].detach(), (s > 0).float(), torch.ones_like(s)])
    dist.all_reduce(result)
    if not result.isfinite().all() or result[0] <= 0:
        raise RuntimeError(f"Missing or invalid gradients {result}")
    act, sem, frac, nonzero, n = result.tolist()
    return {
        "batches": int(n),
        "active_batches": int(nonzero),
        "active_fraction": frac / n,
        "weighted_semantic_to_action_grad": sem / act,
    }


@torch.no_grad()
def validate(core, data, align):
    # One fixed midpoint per held-out trajectory. The published model may have seen these.
    first = data.first
    mid = [(l + r - 1) // 2 for l, r in zip(first, first[1:] + [len(data.start)], strict=True)]
    gen = torch.Generator(device=core.device).manual_seed(174 + dist.get_rank())
    times, dt = core.infer_action_scheduler.build_inference_schedule(10, core.device, DTYPE)
    scale = torch.tensor(Codec().action[0], device=core.device)
    sums = torch.zeros(5, device=core.device)
    for idx in torch.tensor(mid, device=core.device).split(12):
        z, future, q, text, expert, _ = data.batch(idx)
        cache = prefill(core, z, q, text)
        x = torch.randn((len(idx), LENGTH, 14), device=core.device, generator=gen).to(DTYPE)
        for t, d in zip(times, dt):
            x = x + velocity(core, cache, x, t.expand(len(x))) * d
        error = ((expert[:, :REPLAN] - x[:, :REPLAN].float()) / scale).abs().view(len(idx), REPLAN, 2, 7)
        loss = align.proxy.losses(z, future, q, text, expert, x, align.cfg["tolerance"])
        sums[:4] += len(idx) * torch.stack(
            [error[..., :6].mean(), error[..., 6].mean(), loss[3], loss[4] - loss[5]]
        )
        sums[-1] += len(idx)
    dist.all_reduce(sums)
    if not sums.isfinite().all() or sums[-1] != 250:
        raise ValueError("Expected a finite measurement for each validation trajectory")
    return dict(
        zip(
            ("joint_mae", "grip_mae", "below_margin", "mean_score_gap"),
            (sums[:4] / sums[4]).tolist(),
            strict=True,
        ),
        episodes=int(sums[4]),
    )


def train(cfg, rank, device):
    doc = load_manifest("robotwin", 100)
    folder = location(cfg)
    episodes = split(doc, cfg)
    shards, steps = partition(episodes, cfg)
    total = steps * cfg["epochs"]
    batch = cfg["batch"] // cfg["gpus"]
    torch.set_num_threads(1)
    core = backbone(device)
    torch.manual_seed(cfg["seed"])
    align = Alignment(core, cfg)
    ema = copy.deepcopy(align).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [{"params": align.policy.parameters()}, {"params": align.proxy.parameters()}],
        lr=cfg["adapter_lr"],
        weight_decay=0.01,
        betas=(0.9, 0.99),
        fused=True,
    )
    start = 0
    resume = folder / "resume.pt"
    if resume.is_file():
        state = torch.load(resume, map_location=device, weights_only=True)
        if state["config"] != cfg or state["manifest"] != doc["hash"]:
            raise ValueError("Incompatible resume state")
        align.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        del state
    if rank == 0:
        counts = {
            k: sum(p.numel() for p in m.parameters())
            for k, m in [("policy", align.policy), ("proxy", align.proxy), ("mot", core.mot)]
        }
        report = {
            "parameters": counts,
            "steps_per_epoch": steps,
            "total": total,
            "episodes": len(episodes),
            "windows": sum(windows(ep, cfg["stride"]) for ep in episodes),
            "manifest": doc["hash"],
        }
        atomic(folder / "plan.json", report)
        print("Train", report, "start", start, flush=True)
    audit_params(align)
    if start == total and rank == 0:
        # Recover a final export interrupted between the resume and metadata writes.
        save_step(cfg, doc, align, ema, opt, start, total, True)
    streaming = "episodes_per_task" not in cfg
    if streaming:
        random.Random(cfg["seed"] + rank).shuffle(shards[rank])
    data = Data(doc, shards[rank], cfg, core.vae, device, stream=streaming and start < steps)
    valid = Data(doc, doc["validation"][rank :: cfg["gpus"]], cfg, core.vae, device)
    dist.barrier()
    if not start:
        ref = validate(core, valid, align)
        if rank == 0:
            atomic(
                folder / "release_tracking.json",
                {k: v for k, v in ref.items() if k in ("joint_mae", "grip_mae", "episodes")},
            )
    torch.cuda.empty_cache()
    mean = GradientMean(align)
    running = torch.zeros(len(METRICS), device=device)
    last, clock = start, time.monotonic()
    for epoch in range(start // steps, cfg["epochs"]):
        block = 128 * batch if streaming and epoch == 0 else None
        order = data.order(steps * batch, cfg["seed"] + epoch * cfg["gpus"] + rank, block).view(
            steps, batch
        )
        for i in range(max(0, start - epoch * steps), steps):
            step = epoch * steps + i + 1
            if block and (i % 128 == 0 or step == start + 1):
                stop = (i // 128 + 1) * block
                data.ensure(stop)
                if rank == 0:
                    print("Streamed", data.filled, "of", len(data.start), "windows on GPU 0", flush=True)
                if stop >= steps * batch:
                    dist.barrier()
                    if rank == 0:
                        from .rt_wam_data import cache_dir

                        (cache_dir(doc, cfg["stride"]) / "ram.json").unlink(missing_ok=True)
            if step == start + 1:
                update = Step(align, core, data, order[i])
            torch.cuda.manual_seed(cfg["seed"] + step * cfg["gpus"] + rank)
            rate(opt, cfg, step, total)
            metrics = update.run(order[i], step == start + 5)
            mean()
            norm = torch.nn.utils.clip_grad_norm_(align.parameters(), 1.0, foreach=True)
            opt.step()
            smooth(ema, align, step, cfg["ema"])
            running[:-1] += metrics
            running[-1] += norm
            if step in (start + 10, total):
                audit_params(align)
                audit_params(ema)
            if step in (start + 1, start + 5, start + 10, total) or step % cfg["log_every"] == 0:
                dist.all_reduce(running)
                if not torch.isfinite(running).all():
                    raise FloatingPointError(f"Nonfinite training metrics on step {step}")
                if rank == 0:
                    elapsed = time.monotonic() - clock
                    speed = (step - last) * cfg["batch"] / elapsed
                    row = dict(
                        zip(METRICS, (running / ((step - last) * cfg["gpus"])).tolist(), strict=True)
                    )
                    row.update(
                        step=step,
                        total=total,
                        global_step=step,
                        epoch=epoch + 1,
                        stage=1,
                        time=time.time(),
                        samples_s=speed,
                        eta_s=(total - step) * cfg["batch"] / speed,
                        lr=opt.param_groups[0]["lr"],
                        semantic_weight=cfg["semantic"],
                        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                    )
                    atomic(folder / "latest.json", row)
                    with (folder / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(row, allow_nan=False) + "\n")
                    print(row, flush=True)
                    clock = time.monotonic()
                last = step
                running.zero_()
            if step in (50, total) or step % cfg["save_every"] == 0 or step % steps == 0:
                if rank == 0:
                    save_step(
                        cfg, doc, align, ema, opt, step, total, step in (50, total) or step % steps == 0
                    )
                dist.barrier()
        if streaming and step < total:
            # The deployed LoRA tensors live in core. Copy values in place so
            # replay after validation still addresses the captured parameters.
            live = copy.deepcopy(align.state_dict())
            align.load_state_dict(ema.state_dict())
            stats = validate(core, valid, align)
            stats.update(step=step, epoch=epoch + 1, gradient=grad_audit(align, core, data, batch))
            align.load_state_dict(live)
            del live
            audit_params(align)
            if rank == 0:
                atomic(folder / f"epoch-{epoch + 1}.json", stats)
                print("Epoch EMA", stats, flush=True)
    # Loading into align also changes the shared LoRA tensors in core.
    align.load_state_dict(ema.state_dict())
    align.eval()
    audit = grad_audit(align, core, data, batch)
    stats = validate(core, valid, align)
    if rank == 0:
        meta = read(folder / "progress.json")
        ckpt = torch.load(
            folder / "checkpoints" / meta["tag"] / "policy.pt", map_location="cpu", weights_only=True
        )
        if any(not torch.equal(v.cpu(), ckpt[k]) for k, v in align.policy.state_dict().items()):
            raise ValueError("Exported policy differs from final EMA")
        stats.update(checkpoint=meta["id"], gradient=audit, manifest=doc["hash"])
        atomic(folder / "heldout.json", stats)
        print("Validated", stats, flush=True)


def launch(cfg, pilot):
    folder = location(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    doc = load_manifest("robotwin", 100)
    record = dict(
        cfg,
        variant="Semantic",
        manifest=doc["hash"],
        percent=100,
        smoke=False,
        protocol="robotwin-wam-v3",
    )

    def status(state, **extra):
        row = dict(experiment=cfg["name"], state=state, time=time.time(), pid=os.getpid(), **extra)
        atomic(folder / "status.json", row)
        atomic(RUNS / "active.json", row)

    with store.lease():
        if not pilot:
            from .rt_wam_gate import gate

            atomic(folder / "gate.json", gate(doc, cfg))
        if (folder / "config.json").is_file() and read(folder / "config.json") != record:
            raise RuntimeError("Do not overwrite another run")
        if (folder / "heldout.json").exists() and (folder / "selection.json").exists():
            print("Already trained", read(folder / "selection.json"))
            return
        print("Checking SHA256 of base model, normalization and VAE", flush=True)
        verify_files()
        atomic(folder / "config.json", record)
        started = time.monotonic()
        try:
            status("training", stage=1)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node",
                    str(cfg["gpus"]),
                    "-m",
                    "nomoswam.semantic.rt_wam_train",
                    "--worker",
                    "--pilot" if pilot else "--full",
                ],
                check=True,
            )
            progress = read(folder / "progress.json")
            if (
                progress["step"] != progress["total"]
                or read(folder / "heldout.json")["checkpoint"] != progress["id"]
            ):
                raise ValueError("Missing final EMA validation")
            atomic(folder / "selection.json", {"id": progress["id"]})
            status("trained", checkpoint=progress["id"])
        except BaseException as exc:
            status("failed", error=str(exc))
            raise
        finally:
            (RUNS / "active.json").unlink(missing_ok=True)
            dispatch.record_cost(folder, cfg["gpus"], started)


def main():
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--pilot", action="store_true")
    flags.add_argument("--full", action="store_true")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    cfg = settings(args.pilot)
    if not args.worker:
        launch(cfg, args.pilot)
        return
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != cfg["gpus"]:
        raise ValueError("Use the configured number of GPUs")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=45))
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            train(cfg, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
