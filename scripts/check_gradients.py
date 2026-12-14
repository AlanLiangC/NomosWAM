"""One-batch full size checks. No model update or bypass of the scientific gate."""

import argparse
import os
import time

import torch
import torch.distributed as dist
from torch.utils.data import default_collate

from nomoswam.data.manifest import load_manifest
from nomoswam.data.samples import Windows
from nomoswam.models.nomos import create


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="libero", choices=["libero", "robotwin"])
    parser.add_argument("--variant", default="M1")
    parser.add_argument("--percent", type=int, choices=(10, 20, 100), default=10)
    parser.add_argument("--micro", type=int, default=1)
    parser.add_argument(
        "--zero",
        action="store_true",
        help="Use the actual ZeRO-2 engine to verify stage two, with learning rate zero",
    )
    a = parser.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if "RANK" in os.environ:
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl")
    torch.manual_seed(42)
    ds = Windows(load_manifest(a.benchmark, a.percent), 42, True)
    batch = default_collate([ds[rank + i * 8] for i in range(a.micro)])
    tic = time.monotonic()
    policy = create(a.benchmark, a.variant, f"cuda:{rank}")
    if policy.semantic:
        # Force the hinge active for this isolated zero-update gradient test only.
        batch["unlabel"]["margin"] = torch.full((a.micro,), 1e3)
    print(rank, "loaded", time.monotonic() - tic, flush=True)
    for stage in (1, 2):
        policy.zero_grad(set_to_none=True)
        policy.set_stage(stage)
        torch.cuda.reset_peak_memory_stats()
        if stage == 2 and a.zero:
            from nomoswam.training.worker import accelerator

            engine = accelerator(
                {"micro": a.micro, "batch": a.micro * int(os.getenv("WORLD_SIZE", "1")), "zero": True}
            )
            opt = torch.optim.AdamW(
                [p for p in policy.parameters() if p.requires_grad], lr=0.0, fused=True
            )
            model, opt = engine.prepare(policy, opt)
            with engine.accumulate(model):
                loss, info = model(batch)
                engine.backward(loss)
                opt.step()
                opt.zero_grad(set_to_none=True)
            norm = model.get_global_grad_norm()
            assert torch.isfinite(torch.as_tensor(norm)) and norm > 0
            print(
                rank,
                "ZeRO-2 stage 2",
                {k: float(v) for k, v in info.items()},
                "grad",
                float(norm),
                "GB",
                torch.cuda.max_memory_allocated() / 1e9,
                flush=True,
            )
            engine.end_training()
            return
        loss, info = policy(batch)
        loss.backward()
        gradients = [p.grad for p in policy.parameters() if p.grad is not None]
        assert all(p.requires_grad or p.grad is None for p in policy.parameters())
        norm = torch.linalg.vector_norm(torch.stack([g.norm().float() for g in gradients]))
        assert torch.isfinite(norm) and norm > 0
        if dist.is_initialized():
            dist.all_reduce(norm)
        print(
            rank,
            "stage",
            stage,
            {k: float(v) for k, v in info.items()},
            "grad",
            norm.item(),
            "GB",
            torch.cuda.max_memory_allocated() / 1e9,
            flush=True,
        )
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
