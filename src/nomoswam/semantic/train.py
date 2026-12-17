"""One optimizer, one DDP job. No phase changes or checkpoint hand-offs."""

import json
import math
import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from nomoswam.config import RUNS, atomic, config
from nomoswam.data.manifest import load_manifest

from .data import TASKS, Demonstrations, partition, text_table
from .feedback import Feedback
from .model import SemanticModel

METRICS = [
    "action_fm",
    "world_loss",
    "value_loss",
    "semantic_loss",
    "semantic_active",
    "endpoint_loss",
    "achieved_fm",
    "reached_fraction",
    "reassigned_fraction",
    "partial_fraction",
    "reference_score",
    "candidate_score",
    "sufficient_fraction",
    "grad_norm",
]


def save(file, payload):
    tmp = file.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(file)


def checkpoint(folder, cfg, doc, step, total, net, optimizer, export, *, ema=None):
    state = {
        "model": net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "config": cfg,
        "manifest": doc["hash"],
    }
    if ema is not None:
        state["ema"] = ema.state_dict()
    save(folder / "resume.pt", state)
    meta = {"stage": 1, "step": step, "global_step": step, "total": total}
    if export:
        tag = f"s1-{step:07d}"
        out = folder / "checkpoints" / tag
        out.mkdir(parents=True, exist_ok=True)
        meta.update(
            id=f"{folder.name}-{tag}",
            tag=tag,
            experiment=folder.name,
            variant="Semantic",
            created=time.time(),
            validation={},
            smoke=False,
            benchmark=cfg.get("benchmark", "libero"),
            percent=100,
            stats=doc["stats"],
            manifest=doc["hash"],
            seed=cfg["seed"],
        )
        if ema is not None:
            meta["effect_policy"] = {"endpoint": cfg["endpoint"], "proprio": cfg["proprio"]}
            if meta["benchmark"] == "robotwin":
                meta["effect_policy"]["benchmark"] = "robotwin"
                if cfg.get("execution"):
                    meta["execution"] = cfg["execution"]
                if cfg.get("motion"):
                    meta["effect_policy"]["motion"] = True
                meta["joint_codec"] = {"mode": cfg["action_mode"], "spacing": cfg["spacing"]}
        save(out / "policy.pt", (ema if ema is not None else net).policy.state_dict())
        atomic(out / "meta.json", meta)
    atomic(folder / "progress.json", meta)


def learn(cfg, rank, device):
    doc = load_manifest("libero", 100)
    folder = RUNS / "experiments" / cfg["name"]
    per_rank = cfg["batch"] // cfg["gpus"]
    shards, steps = partition(doc["train"], cfg["gpus"], per_rank)
    total = steps * cfg["epochs"]
    if rank == 0:
        print(
            f"Loading {len(doc['train'])} LIBERO demonstrations. {steps} updates/epoch, {total} total."
        )
    torch.manual_seed(cfg["seed"])
    resume = folder / "resume.pt"
    model = SemanticModel(cfg["loss"], pretrained=not resume.exists()).to(
        device, memory_format=torch.channels_last
    )
    vision, other = [], []
    for name, p in model.named_parameters():
        (vision if name.startswith("policy.backbone.") else other).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": vision}, {"params": other}],
        lr=cfg["lr"],
        weight_decay=0.01,
        betas=(0.9, 0.99),
        fused=True,
    )
    start = 0
    if resume.exists():
        ckpt = torch.load(resume, map_location=device, weights_only=True)
        if ckpt["manifest"] != doc["hash"] or ckpt["config"] != cfg:
            raise ValueError("Resume config or manifest differs")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start = ckpt["step"]
        if rank == 0:
            print(f"Restored optimizer and joint model at {start}/{total}.")
        del ckpt
    if start == total:
        return
    texts = text_table(device)
    if not start and cfg["loss"]["center_text"]:
        center = texts.mean(0)
        model.policy.language.center.copy_(center)
        model.value.language.center.copy_(center)
    net = DDP(model, device_ids=[device.index], gradient_as_bucket_view=True)
    demos = Demonstrations(doc, shards[rank], device)
    actor = Feedback(cfg, rank, doc["stats"], texts, folder, start)
    if rank == 0:
        print(
            "Training",
            sum(p.numel() for p in model.parameters()),
            "parameters. Starting asynchronous LIBERO.",
        )
    dist.barrier()
    actor.publish(model.policy, start)
    actor.start()
    try:
        values = torch.zeros(len(METRICS), device=device)
        tally = torch.zeros(len(TASKS), 4, device=device)
        last = start
        last_time = time.monotonic()
        for epoch in range(start // steps, cfg["epochs"]):
            order = demos.order(steps * per_rank, cfg["seed"] + epoch * cfg["gpus"] + rank)
            for index in range(max(0, start - epoch * steps), steps):
                step = epoch * steps + index + 1
                # Order and actor noise are independent. Recover the exact training draws on restart.
                torch.cuda.manual_seed(cfg["seed"] + step * cfg["gpus"] + rank)
                batch = demos.batch(order[index * per_rank : (index + 1) * per_rank])
                replay = actor.sample()
                warmup = min(step / cfg["warmup"], 1.0)
                mult = warmup * (0.6 + 0.4 * math.cos(math.pi * step / total))
                for group, key in zip(optimizer.param_groups, ("vision_lr", "lr")):
                    group["lr"] = cfg[key] * mult
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, metrics = net(batch, replay, texts, tally)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
                optimizer.step()
                values[:-1] += metrics
                values[-1] += norm
                if step % cfg["publish_every"] == 0:
                    actor.publish(model.policy, step)
                if step % cfg["log_every"] == 0 or step in (1, 10, total):
                    counts = actor.state()
                    dist.all_reduce(counts)
                    dist.all_reduce(values)
                    dist.all_reduce(tally)
                    if not torch.isfinite(values).all():
                        raise FloatingPointError(f"Non-finite loss or gradient at step {step}")
                    if rank == 0:
                        current = time.monotonic()
                        rate = (step - last) * cfg["batch"] / (current - last_time)
                        y = counts[0].sum(0).tolist()
                        row = dict(zip(METRICS, (values / ((step - last) * cfg["gpus"])).tolist()))
                        row.update(
                            time=time.time(),
                            stage=1,
                            step=step,
                            global_step=step,
                            total=total,
                            epoch=epoch + 1,
                            lr=cfg["lr"] * mult,
                            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                            samples_s=rate,
                            eta_s=(total - step) * cfg["batch"] / rate,
                            sim_success=y[1],
                            sim_failure=y[0],
                            mixed_tasks=int((counts[1] > 0).all(dim=1).sum()),
                            candidates=cfg["loss"]["candidates"],
                        )
                        decisions = tally.tolist()
                        expected = (step - last) * cfg["batch"] * model.candidates
                        if sum(r[0] for r in decisions) != expected:
                            raise RuntimeError("Missing candidate scores in training window")
                        row["corrected_tasks"] = sum(int(r[1] > 0) for r in decisions)
                        atomic(folder / "latest.json", row)
                        atomic(
                            folder / "feedback.json",
                            {
                                "step": step,
                                "tasks": TASKS,
                                "cumulative": counts[0].tolist(),
                                "recent": counts[1].tolist(),
                                "alignment": [
                                    {
                                        "task": name,
                                        "candidates": int(n),
                                        "corrected": int(active),
                                        "reference": ref / n if n else None,
                                        "proposed": own / n if n else None,
                                    }
                                    for name, (n, active, ref, own) in zip(TASKS, decisions)
                                ],
                            },
                        )
                        with (folder / "metrics.jsonl").open("a") as f:
                            f.write(json.dumps(row, allow_nan=False) + "\n")
                        print(json.dumps(row, ensure_ascii=False), flush=True)
                        last_time = current
                    last = step
                    values.zero_()
                    tally.zero_()
                if step % cfg["save_every"] == 0 or step in (100, total):
                    if rank == 0:
                        checkpoint(
                            folder,
                            cfg,
                            doc,
                            step,
                            total,
                            model,
                            optimizer,
                            step in (100, 1000, total) or step % 5000 == 0,
                        )
                    dist.barrier()
    finally:
        actor.close()


def main():
    cfg = config("experiment/semantic")
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != cfg["gpus"]:
        raise ValueError("Unexpected local world size")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = os.environ.get(
        "CUDA_VISIBLE_DEVICES", ",".join(map(str, range(cfg["gpus"])))
    ).split(",")[rank]
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    dist.init_process_group("nccl", device_id=device)
    try:
        learn(cfg, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
