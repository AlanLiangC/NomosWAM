"""One training segment. Exit releases all CUDA contexts before an evaluation."""

import json
import math
import os
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

from nomoswam.config import MODEL, TRAIN, atomic, read
from nomoswam.data.manifest import load_manifest
from nomoswam.data.samples import Windows, collate
from nomoswam.models.nomos import create
from nomoswam.training.intent_state import base_signature, omit_base, one_model_read, restore_with_base
from nomoswam.training.prefetch import prefetch_resume
from nomoswam.training.schedule import interval_end, offset
from nomoswam.training.semantic import calibrate
from nomoswam.training.validate import validate
from nomoswam.training.zero import zero_backward


def accelerator(cfg):
    micro = cfg["micro"]
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if cfg["batch"] % (micro * world):
        raise ValueError("Effective batch must be divisible by world size × microbatch")
    acc = cfg["batch"] // (micro * world)
    plugin = None
    if cfg["zero"]:
        plugin = DeepSpeedPlugin(
            hf_ds_config={
                "train_micro_batch_size_per_gpu": micro,
                "train_batch_size": cfg["batch"],
                "gradient_accumulation_steps": acc,
                "gradient_clipping": TRAIN["clip_norm"],
                "bf16": {"enabled": True},
                "zero_allow_untested_optimizer": True,
                "zero_optimization": {
                    "stage": 2,
                    "contiguous_gradients": True,
                    "reduce_bucket_size": 50000000,
                    "overlap_comm": False,
                },
            }
        )
    return Accelerator(mixed_precision="bf16", gradient_accumulation_steps=acc, deepspeed_plugin=plugin)


def save(acc, model, run, config, doc, progress, validation, *, policy_only=False):
    stage = progress["stage"]
    tag = f"s{stage}-{progress['step']:07d}"
    folder = run / "checkpoints" / tag
    prev = read(run / "progress.json") if (run / "progress.json").exists() else {}
    state_dir = run / "resume" / tag
    # Only the early diagnostic omits optimizer/RNG state. It is never a resume point.
    compact = (
        config.get("schedule") == "intent"
        and stage == 1
        and config["zero"]
        and progress["step"] > 100
        and os.getenv("NOMOS_COMPACT_RESUME", "1") == "1"
    )
    if not policy_only:
        if compact:
            with omit_base(model):
                acc.save_state(str(state_dir), safe_serialization=False, exclude_frozen_parameters=True)
            progress = {**progress, "frozen_base": base_signature()}
        else:
            acc.save_state(str(state_dir), safe_serialization=False)
    acc.wait_for_everyone()
    if acc.is_main_process:
        folder.mkdir(exist_ok=True, parents=True)
        meta = {
            **config,
            **progress,
            "id": f"{run.name}-{tag}",
            "experiment": run.name,
            "manifest": doc["hash"],
            "stats": doc["stats"],
            "model": MODEL,
            "validation": validation,
            "created": time.time(),
            "policy_only": policy_only,
        }
        torch.save(model.export(), folder / "policy.tmp")
        (folder / "policy.tmp").replace(folder / "policy.pt")
        atomic(folder / "meta.json", meta)
        if not policy_only:
            atomic(
                run / "progress.json",
                {**progress, "tag": tag, "id": meta["id"], "validation": validation},
            )
            # Retain the initial full checkpoint until a compact restart is verified.
            if prev.get("tag") and prev["tag"] != tag and not (compact and not prev.get("frozen_base")):
                shutil.rmtree(run / "resume" / prev["tag"], ignore_errors=True)
    acc.wait_for_everyone()


def log(run, stats):
    stats = {"time": time.time(), **stats}
    with (run / "metrics.jsonl").open("a") as f:
        f.write(json.dumps(stats, allow_nan=False) + "\n")
    atomic(run / "latest.json", stats)
    print(stats, flush=True)


def main(run, until_step=None):
    cfg = read(run / "config.json")
    attempt = os.environ.get("TORCHELASTIC_RUN_ID", "standalone")
    bench = cfg["benchmark"]
    doc = load_manifest(bench, cfg["percent"])
    if doc["hash"] != cfg["manifest"]:
        raise ValueError("Cannot resume with a different data split")
    previous = read(run / "progress.json") if (run / "progress.json").exists() else {}
    stage = cfg["stage"]
    resume = previous.get("stage") == stage
    step = previous["step"] if resume else 0
    a = accelerator(cfg)
    rank, world = a.process_index, a.num_processes
    if rank == 0:
        print(f"Loading {bench} stage {stage} on {world} GPUs at update {step}", flush=True)
    intent = cfg["schedule"] == "intent"
    if resume:
        opts = {}
        path = run / "resume" / previous["tag"]
        if (
            intent
            and cfg["zero"]
            and not (path / "pytorch_model" / "mp_rank_00_model_states.pt").is_file()
        ):
            raise FileNotFoundError(f"Incomplete ZeRO resume in {path}")
        if "frozen_base" in previous:
            if previous["frozen_base"] != base_signature():
                raise ValueError("Frozen Wan weights changed since saving this resume point")
            opts["custom_load_fn"] = restore_with_base
        load_state = prefetch_resume(a, path, **opts)
    set_seed(cfg["seed"])
    if intent and resume and cfg["zero"] and "frozen_base" not in previous:
        # This checkpoint contains every parameter. Skip redundant initialization
        # only when DeepSpeed is about to perform a strict full restore.
        from transformers.modeling_utils import no_init_weights

        with no_init_weights():
            net = create(bench, cfg["variant"], str(a.device), inference=True)
    else:
        net = create(bench, cfg["variant"], str(a.device))
    start_step = offset(run, cfg)
    early = cfg["schedule"] == "early" or intent
    if stage == 2 and not resume:
        if previous.get("stage") != 1:
            raise RuntimeError("Stage 1 checkpoint missing")
        gate = previous["validation"].get("gate", {})
        if cfg["variant"].startswith("M") and not gate.get("passed", False):
            raise RuntimeError("Stage 1 validation gate failed")
        if net.semantic and not read(run / "switch.json")["semantic"]["passed"]:
            raise RuntimeError("Real semantic validation gate failed")
        net.restore(
            torch.load(
                run / "checkpoints" / previous["tag"] / "policy.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
    net.set_stage(1 if cfg["variant"] in ("B0", "B1") else stage)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=TRAIN["lr"][stage - 1], weight_decay=TRAIN["weight_decay"], fused=True
    )
    model, opt = a.prepare(net, opt)
    if resume:
        restore_start = time.monotonic()
        context = nullcontext()
        if intent and cfg["zero"] and not os.getenv("NOMOS_RESUME_CACHE"):
            import deepspeed

            if deepspeed.__version__ == "0.18.5" and model.mp_world_size == 1:
                context = one_model_read(
                    model.checkpoint_engine, path / "pytorch_model" / "mp_rank_00_model_states.pt"
                )
        with context:
            load_state()
        if intent and cfg["zero"] and model.global_steps != step:
            raise RuntimeError(f"Expected optimizer step {step}, restored {model.global_steps}")
        if rank == 0:
            print(f"Restored step {step} in {time.monotonic() - restore_start:.1f}s", flush=True)
    else:
        set_seed(cfg["seed"] + stage * 100, device_specific=True)
    batch = cfg["batch"]
    per_epoch = cfg["steps_per_epoch"]
    total = cfg["totals"][0] if stage == 1 else sum(cfg["totals"]) - start_step
    cursor = start_step + step if early else step
    epoch, within = divmod(cursor, per_epoch)
    next_epoch = min(step + interval_end(cursor, per_epoch, early) - cursor, total)
    margins = None
    if net.distilled and net.semantic:
        margins = calibrate(net, doc, run, rank, world, cfg["protocol"])
    data = Windows(
        doc,
        f"{cfg['seed']}/{stage}/{epoch}",
        net.distilled,
        cache=cfg["cache"],
        margins=margins,
        intent=cfg["variant"] if intent else None,
    )
    rng = torch.Generator().manual_seed(cfg["seed"] + (1 if early else stage) * 100000 + epoch)
    order = torch.randperm(len(data), generator=rng).tolist()
    order = (order * math.ceil(per_epoch * batch / len(order)))[: per_epoch * batch]
    order = order[within * batch : (within + next_epoch - step) * batch][rank::world]
    every = cfg["feedback_every"]
    if net.distilled and every > 1:
        order = [(idx, (step + i // (batch // world)) % every == 0) for i, idx in enumerate(order)]
    loader = DataLoader(
        data,
        batch_size=cfg["micro"],
        sampler=order,
        num_workers=cfg["workers"],
        collate_fn=collate,
        pin_memory=True,
        generator=rng,
        persistent_workers=False,
        multiprocessing_context="spawn" if cfg["workers"] else None,
    )
    start = time.monotonic()
    last = step
    sums = {}
    occurrences = {}
    waiting = 0.0
    ready = time.monotonic()
    for samples in loader:
        waiting += time.monotonic() - ready
        warm = max(1, min(total // 20, 500))
        factor = min((step + 1) / warm, 1.0) * (
            0.5 + 0.5 * math.cos(math.pi * max(0, step - warm) / max(1, total - warm))
        )
        lr = TRAIN["lr"][stage - 1] * factor
        for group in opt.param_groups:
            group["lr"] = lr
        if intent and stage == 1 and step >= 100:
            # Use spare VRAM for the same activation policy on both paired arms.
            net.cfg["keep_video_blocks"] = int(os.getenv("NOMOS_KEEP_VIDEO_BLOCKS", "0"))
        with a.accumulate(model):
            loss, metrics = model(samples, step, feedback=step % every == 0)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {step}")
            with zero_backward(cfg["zero"] and os.getenv("NOMOS_ZERO_CACHE", "1") == "1"):
                a.backward(loss)
            if a.sync_gradients:
                norm = a.clip_grad_norm_(params, TRAIN["clip_norm"])
            opt.step()
            opt.zero_grad(set_to_none=True)
        for k, value in metrics.items():
            sums[k] = sums.get(k, 0.0) + value.detach().float()
            occurrences[k] = occurrences.get(k, 0) + 1
        if not a.sync_gradients:
            ready = time.monotonic()
            continue
        step += 1
        at_end = step >= next_epoch
        pause = start_step + step == until_step
        checkpoint = at_end or pause or step % TRAIN["save_every"] == 0
        val = {}
        validation_start = time.monotonic()
        # A fixed early diagnostic catches a bad run before the first long development interval.
        first_check = stage == 1 and step in (10, 100) and not cfg["smoke"]
        if pause or first_check or step % TRAIN["eval_every"] == 0 or at_end and not cfg["smoke"]:
            val = validate(
                net,
                doc,
                rank,
                world,
                intent=intent,
                full=pause or first_check or step == total or (early and at_end and stage == 1),
            )
            if a.is_main_process:
                atomic(run / "validation" / f"s{stage}-{step}.json", val)
            val.pop("rows")
        if step == 1 or step % TRAIN["log_every"] == 0 or checkpoint or val:
            avg = (
                a.reduce(torch.stack([v / occurrences[k] for k, v in sums.items()]), reduction="mean")
                .cpu()
                .tolist()
            )
            if norm is None and hasattr(model, "get_global_grad_norm"):
                norm = model.get_global_grad_norm()
            if a.is_main_process:
                sec = time.monotonic() - start
                data_metrics = dict(zip(sums, avg))
                if intent:
                    for key in list(data_metrics):
                        if key.endswith(("_count", "_fm_sum")):
                            data_metrics[key] *= world * occurrences[key]
                            if key.endswith("_count"):
                                data_metrics[key] = round(data_metrics[key])
                    for route in ("language", "near", "far"):
                        n = data_metrics.get(route + "_count")
                        if n:
                            data_metrics[route + "_fm"] = data_metrics[route + "_fm_sum"] / n
                    data_metrics.update(
                        attempt=attempt,
                        keep_video_blocks=net.cfg.get("keep_video_blocks", 0),
                        validation_s=time.monotonic() - validation_start if val else 0.0,
                    )
                log(
                    run,
                    dict(
                        stage=stage,
                        step=step,
                        global_step=start_step + step,
                        total=total,
                        epoch=epoch + 1,
                        lr=lr,
                        grad_norm=float(norm) if norm is not None else None,
                        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                        validation=val,
                        samples_s=batch * (step - last) / sec,
                        loader_wait_s=waiting,
                        eta_s=sec * (total - step) / (step - last),
                        **data_metrics,
                    ),
                )
            sums = {}
            occurrences = {}
            waiting = 0.0
            start, last = time.monotonic(), step
        if checkpoint or (first_check and step == 100):
            prog = {
                "stage": stage,
                "step": step,
                "total": total,
                "epoch_end": at_end and (start_step + step) % per_epoch == 0,
                "dev_due": at_end,
                "global_step": start_step + step,
                "next_eval": min(
                    total,
                    interval_end(start_step + step, per_epoch, early) - start_step,
                    ((step // TRAIN["save_every"]) + 1) * TRAIN["save_every"],
                ),
            }
            save(a, net, run, cfg, doc, prog, val, policy_only=not checkpoint)
            if not checkpoint:
                ready = time.monotonic()
                continue
            exit_flag = torch.tensor(
                [int(pause or at_end or (run / "evaluate.flag").exists())], device=a.device
            )
            if world > 1:
                dist.broadcast(exit_flag, 0)
            if exit_flag.item():
                break
        ready = time.monotonic()
    a.end_training()


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else None)
