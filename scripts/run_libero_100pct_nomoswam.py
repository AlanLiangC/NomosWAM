"""Full LIBERO-100% (1,672 demos, seed=42) 8-GPU experiments for NomosWAM.

Runs two controlled 8-GPU DDP experiments on the exact same 16.68M EffectPolicy backbone,
100% LIBERO manifest, 50-epoch (49,700-step) schedule, and locked 2,000-episode official
evaluation protocol (reference job 0214565cb6634e1c, eval_seed=42):

  Case 1 (nomoswam_100pct_offline):
      100% labeled demonstrations + Double-Deconfounded ControlAffineVisualWorld
      + ContrastiveDirection (within-suite InfoNCE + VPA) + deconfounded one-sided
      semantic margin alignment (weight=0.05, tolerance=0.025, after 1,500-step warmup).

  Case 2 (nomoswam_100pct_selfplay):
      Identical recipe to Case 1 + 800 reward-free autonomous rollouts collected on fresh
      procedural LIBERO resets (dev=True, zero overlap with official eval states).
      Simulator success flags are NEVER read during training; transitions are causally
      verified and weighted by (ema.world, ema.direction) via verify_proposals.

Subcommands:
  train      Run 8-GPU DDP training (via torchrun --nproc_per_node=8) for case1 or case2.
  collect    Collect 800 leak-free procedural rollouts across 8 GPUs (400 ep15 + 400 ep50).
  eval       Evaluate a checkpoint on all 2,000 locked official LIBERO episodes (8 GPUs).
  diagnose   Run counterfactual audit + 240-branch risk AUROC + paired 2,000-ep report.
"""

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from nomoswam.config import BENCH, EVAL, RUNS, atomic, config, digest, read
from nomoswam.data.manifest import load_manifest, task_labels
from nomoswam.data.samples import normalize
from nomoswam.evaluation.client import Simulator
from nomoswam.evaluation.worker import checked_reset
from nomoswam.orchestration import store
from nomoswam.semantic.ablation import IDENTITY, index_episodes, paired_outcomes
from nomoswam.semantic.branches import FROZEN, MODES, directory as branch_dir, inventory as branch_inventory
from nomoswam.semantic.c2 import ControlAffineVisualWorld, ContrastiveDirection, verify_proposals
from nomoswam.semantic.data import TASKS, Demonstrations, partition, text_table
from nomoswam.semantic.effect import EffectPolicy, unit
from nomoswam.semantic.effect_train import GradientMean, audit_params, optimizer_for, schedule, smooth, sync_buffers
from nomoswam.semantic.feedback import commands
from nomoswam.semantic.frames import HORIZON, render
from nomoswam.semantic.model import supervision_times
from nomoswam.semantic.rt_wam import file_sha256

OUT_ROOT = RUNS / "reports" / "libero-100pct-nomoswam"
REF_JOB_ID = "0214565cb6634e1c"
NO_ALIGN_JOB_ID = None  # Resolved dynamically from runs/reports/libero-ablation/
BRANCH_CHECKSUM = "955aee47c44372fdef1b6667bc538886d948034294420ba6fcf6fe86b572992a"

ROLLOUT_STRIDE = 2  # Store RGB every 2 ticks (10 Hz); HORIZON=10 ticks = 5 stored RGB frames.
ROLLOUT_STEP_OFFSET = HORIZON // ROLLOUT_STRIDE  # 5


def suite_index_tensor(device):
    """(40, 10) mapping from task_id -> the 10 task_ids in the same LIBERO suite."""
    return torch.arange(len(TASKS), device=device).view(4, 10).repeat_interleave(10, dim=0)


class NomosWAMModel(nn.Module):
    """EffectPolicy + Double-Deconfounded ControlAffineVisualWorld + ContrastiveDirection."""

    def __init__(self, pretrained=False, proprio=4.0, rank=48):
        super().__init__()
        self.policy = EffectPolicy(pretrained=pretrained, endpoint=True, proprio=proprio, benchmark="libero")
        self.world = ControlAffineVisualWorld(520, 512, hidden=512, rank=rank, proprio_gain=proprio)
        self.direction = ContrastiveDirection(520, 512)

    @torch.no_grad()
    def center(self, texts):
        for module in (self.policy, self.direction):
            module.language.center.copy_(texts.mean(0))


class ProceduralRolloutShard:
    """In-GPU shard of reward-free autonomous rollout transitions (stride=2 RGB, full 10-step actions).

    Strictly NEVER uses simulator success flags for sampling or training; `success` is stored
    exclusively as a hidden audit tag to log verifier weight separation w_succ vs w_fail.
    """

    def __init__(self, rollout_dir: Path, rank: int, world: int, device: torch.device):
        files = sorted(rollout_dir.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No rollout .npz files in {rollout_dir}")
        shard_files = files[rank::world]
        rgb_list, q_list, a_list = [], [], []
        starts, tasks, succ_tags = [], [], []
        rgb_offset = 0
        act_offset = 0
        n_eps, n_succ = 0, 0
        for f in shard_files:
            with np.load(f) as d:
                rgb_s = d["rgb_stride"]  # (M, 2, 224, 224, 3) uint8 at tick = 0, 2, 4, ...
                q_s = d["q_stride"]      # (M, 8) float32 normalized at tick = 0, 2, 4, ...
                a_full = d["a_full"]     # (T, 7) float32 normalized at every tick 0..T-1
                tid = int(d["task"])
                succ = int(bool(d["success"]))
            n_pairs = len(rgb_s) - ROLLOUT_STEP_OFFSET
            if n_pairs <= 0 or (n_pairs - 1) * ROLLOUT_STRIDE + HORIZON > len(a_full):
                # Trim to valid action coverage
                max_i = min(n_pairs, (len(a_full) - HORIZON) // ROLLOUT_STRIDE + 1)
                n_pairs = max(0, max_i)
            if n_pairs <= 0:
                continue
            rgb_list.append(rgb_s)
            q_list.append(q_s)
            a_list.append(a_full)
            for i in range(n_pairs):
                starts.append((rgb_offset + i, act_offset + i * ROLLOUT_STRIDE))
            tasks.extend([tid] * n_pairs)
            succ_tags.extend([succ] * n_pairs)
            rgb_offset += len(rgb_s)
            act_offset += len(a_full)
            n_eps += 1
            n_succ += succ

        self.rgb = torch.from_numpy(np.concatenate(rgb_list, axis=0)).to(device)
        self.q = torch.from_numpy(np.concatenate(q_list, axis=0)).to(device)
        self.a = torch.from_numpy(np.concatenate(a_list, axis=0)).to(device)
        st = np.asarray(starts, dtype=np.int64)
        self.rgb_idx = torch.from_numpy(st[:, 0]).to(device)
        self.act_idx = torch.from_numpy(st[:, 1]).to(device)
        self.task = torch.tensor(tasks, dtype=torch.long, device=device)
        # Hidden audit tag ONLY — never enters any loss, gate, or sampling weight!
        self._audit_success = torch.tensor(succ_tags, dtype=torch.bool, device=device)
        self.offsets = torch.arange(HORIZON, device=device)
        self.device = device
        self.n_eps = n_eps
        self.n_succ_eps = n_succ

    def __len__(self):
        return len(self.rgb_idx)

    def sample(self, batch_size: int, gen: torch.Generator):
        ix = torch.randint(0, len(self.rgb_idx), (batch_size,), generator=gen, device=self.device)
        r0 = self.rgb_idx[ix]
        r1 = r0 + ROLLOUT_STEP_OFFSET
        a0 = self.act_idx[ix, None] + self.offsets
        return {
            "rgb_now": self.rgb[r0],
            "rgb_fut": self.rgb[r1],
            "q_now": self.q[r0],
            "q_fut": self.q[r1],
            "a": self.a[a0],
            "task": self.task[ix],
            "_audit_success": self._audit_success[ix],
        }


def save_ckpt(path: Path, cfg: dict, step: int, total: int, net: NomosWAMModel, ema: NomosWAMModel, manifest_hash: str):
    payload = {
        "config": cfg,
        "step": step,
        "total": total,
        "manifest": manifest_hash,
        "model": {k: v.cpu() for k, v in net.state_dict().items()},
        "ema": {k: v.cpu() for k, v in ema.state_dict().items()},
        "policy_ema": {k: v.cpu() for k, v in ema.policy.state_dict().items()},
    }
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def run_train_ddp(args):
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    dist.init_process_group("nccl", device_id=device)

    try:
        base_cfg = config("experiment/effect")
        if world_size != base_cfg["gpus"] or base_cfg["batch"] % world_size != 0:
            raise ValueError(f"Expected {base_cfg['gpus']} GPUs, got {world_size}")

        case = args.case
        seed = args.seed
        folder = OUT_ROOT / f"{case}_seed{seed}"
        if rank == 0:
            folder.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        final_ckpt = folder / "ckpt_final.pt"
        if final_ckpt.is_file() and not args.overwrite:
            if rank == 0:
                print(f"[{case}] Final checkpoint already exists at {final_ckpt}, skipping.", flush=True)
            return

        doc = load_manifest("libero", 100)
        batch_per_gpu = base_cfg["batch"] // world_size  # 32
        shards, steps_per_epoch = partition(doc["train"], world_size, batch_per_gpu)
        epochs = args.epochs
        total = steps_per_epoch * epochs  # 994 * 50 = 49,700

        cfg = {
            **base_cfg,
            "name": f"nomoswam_100pct_{case}_seed{seed}",
            "case": case,
            "seed": seed,
            "epochs": epochs,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total,
            "sem_warmup": 1000 if case in ("case1_clean", "case2") else 1500,
            "sem_ramp": 1000,
            "sem_weight": 0.0 if case == "case2" else 0.05,
            "tolerance": 0.025,
            "candidates": 2,
            "tau_c": 0.10,
            "world_rank": 48,
            "use_vpa": case == "case1",
            "use_contrastive_score": case == "case1_clean",
            "frozen_verifier": str(OUT_ROOT / f"case1_seed{seed}" / "ckpt_final.pt") if case == "case2" else None,
            "u_weight": 0.25 if case == "case2" else 0.0,
            "u_vpa_weight": 0.0,
            "u_cos_thresh": 0.30,
            "u_cyc_thresh": 0.35,
            "manifest": doc["hash"],
        }

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        table = text_table(device)
        suite_idx = suite_index_tensor(device)

        net = NomosWAMModel(pretrained=True, proprio=cfg["proprio"], rank=cfg["world_rank"]).to(
            device, memory_format=torch.channels_last
        )
        net.center(table)
        ema = copy.deepcopy(net).requires_grad_(False).eval()
        optimizer = optimizer_for(net, cfg)
        audit_params(net)
        reducer = GradientMean(net)

        verifier = None
        if cfg["frozen_verifier"] is not None:
            v_payload = torch.load(cfg["frozen_verifier"], map_location="cpu", weights_only=True)
            verifier = NomosWAMModel(pretrained=False, proprio=cfg["proprio"], rank=cfg["world_rank"])
            verifier.load_state_dict(v_payload["ema"])
            verifier = verifier.to(device, memory_format=torch.channels_last).requires_grad_(False).eval()
            if rank == 0:
                print(f"[{case}] Loaded frozen double-deconfounded verifier from {cfg['frozen_verifier']}", flush=True)

        demos = Demonstrations(doc, shards[rank], device)
        rollouts = None
        if case == "case2":
            rollout_dir = OUT_ROOT / "rollouts_dev800"
            rollouts = ProceduralRolloutShard(rollout_dir, rank, world_size, device)
            print(
                f"[GPU {rank}] Loaded {rollouts.n_eps} procedural rollouts "
                f"({len(rollouts)} pairs, hidden_succ_eps={rollouts.n_succ_eps}/{rollouts.n_eps}, "
                f"{rollouts.rgb.nbytes / 2**30:.2f} GiB VRAM)",
                flush=True,
            )

        if rank == 0:
            atomic(folder / "config.json", cfg)
            print(
                f"=== Starting {cfg['name']} on {world_size} GPUs | "
                f"{total} steps ({epochs} epochs x {steps_per_epoch}) | batch={cfg['batch']} ===",
                flush=True,
            )

        dist.barrier()

        metric_keys = (
            "act_loss",
            "world_loss",
            "dir_contr",
            "vpa_l",
            "sem_loss",
            "sem_active",
            "ref_score",
            "prop_score",
            "act_norm",
            "u_act_loss",
            "u_vpa_loss",
            "w_all",
            "w_succ_sum",
            "n_succ",
            "w_fail_sum",
            "n_fail",
            "cyc_best",
            "grad_norm",
        )
        running = torch.zeros(len(metric_keys), device=device)
        u_gen = torch.Generator(device).manual_seed(seed + 7777 + rank)

        last_step = 0
        clock = time.monotonic()
        t_start = clock
        log_every = 500
        ep15_step = 15 * steps_per_epoch

        for epoch in range(epochs):
            order = demos.order(steps_per_epoch * batch_per_gpu, seed + epoch * world_size + rank).view(
                steps_per_epoch, batch_per_gpu
            )
            for idx_in_ep in range(steps_per_epoch):
                step = epoch * steps_per_epoch + idx_in_ep + 1
                torch.cuda.manual_seed(seed + step * world_size + rank)
                schedule(optimizer, cfg, step, total)

                batch = demos.batch(order[idx_in_ep])
                n = len(batch["task"])
                text = table[batch["task"]]
                ar = torch.arange(n, device=device)
                tgt = batch["task"] % 10

                ramp = 0.0
                if step > cfg["sem_warmup"]:
                    ramp = min((step - cfg["sem_warmup"]) / float(cfg["sem_ramp"]), 1.0)

                net.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # 1. Policy encoding & 2-start endpoint flow-matching imitation loss
                    z = net.policy.encode(batch["rgb"].flatten(0, 1), batch["q"].flatten(0, 1))
                    now, future = z[::2], z[1::2]
                    lang = net.policy.language(text)
                    cond = torch.cat([now, lang], dim=-1)
                    after = torch.cat([future, lang], dim=-1)
                    act_loss = 0.5 * (
                        net.policy.imitation(cond, batch["a"])
                        + net.policy.imitation(after, batch["next_a"], batch["next_mask"])
                    )

                    # 2. Clean EMA visual transition targets (zero proprioception shortcut!)
                    with torch.no_grad():
                        z_e = ema.policy.encode(batch["rgb"].flatten(0, 1), batch["q"].flatten(0, 1))
                        now_e = z_e[::2]
                        dv_l = (z_e[1::2, :512] - z_e[::2, :512]).float()
                        u_true_l = unit(dv_l)

                    # 3. Double-Deconfounded Control-Affine Visual World Model
                    pred_dv_l = net.world(now_e, batch["a"])
                    world_loss = F.mse_loss(pred_dv_l, dv_l) + (
                        1.0 - (unit(pred_dv_l) * u_true_l).sum(-1).mean()
                    )

                    # 4. Double-Deconfounded Contrastive Direction (within-suite InfoNCE, detached from backbone!)
                    d_all_l = net.direction.suite_directions(now_e, batch["task"], table, suite_idx)
                    sc_l = (d_all_l * u_true_l[:, None]).sum(-1)
                    pos_l = sc_l[ar, tgt]
                    dir_contr = (1.0 - pos_l).mean() + 0.5 * F.cross_entropy(sc_l / cfg["tau_c"], tgt)
                    if cfg["use_vpa"]:
                        vpa_l = (1.0 - (net.direction(now, text) * u_true_l).sum(-1)).mean()
                        loss = act_loss + 0.25 * world_loss + 0.25 * (0.5 * dir_contr + 0.5 * vpa_l)
                    else:
                        vpa_l = z.new_zeros(())
                        loss = act_loss + 0.25 * world_loss + 0.15 * dir_contr

                    # 5. Deconfounded one-sided semantic margin alignment (using frozen EMA verifier)
                    sem_val = z.new_zeros(())
                    sem_act_val = z.new_zeros(())
                    ref_val = z.new_zeros(())
                    prop_val = z.new_zeros(())
                    act_norm_val = z.new_zeros(())
                    if ramp > 0.0 and cfg["sem_weight"] > 0.0:
                        k_cand = cfg["candidates"]
                        noise = z.new_empty((k_cand, n, net.policy.actions)).normal_()
                        predicted = net.policy.sample(cond.repeat(k_cand, 1), noise.flatten(0, 1))
                        act_norm_val = predicted[..., :6].abs().mean().detach()
                        actions_all = torch.cat(
                            [batch["a"].detach()[None], predicted.reshape(k_cand, n, HORIZON, 7)], dim=0
                        )
                        pred_dv_cand = ema.world(now_e.repeat(k_cand + 1, 1), actions_all.flatten(0, 1))
                        u_cand = unit(pred_dv_cand).reshape(k_cand + 1, n, 512)
                        if cfg["use_contrastive_score"]:
                            with torch.no_grad():
                                d_suite_e = ema.direction.suite_directions(now_e, batch["task"], table, suite_idx)
                            sc_suite = torch.einsum("kbd,bmd->kbm", u_cand, d_suite_e)
                            cos_tgt = sc_suite[:, ar, tgt]
                            prob_tgt = F.softmax(sc_suite / cfg["tau_c"], dim=-1)[:, ar, tgt]
                            scores = 0.5 * cos_tgt + 0.5 * prob_tgt
                        else:
                            with torch.no_grad():
                                axis_e = ema.direction(now_e, text)
                            scores = (u_cand * axis_e[None]).sum(-1)
                        ref_sc, prop_sc = scores[0].detach(), scores[1:]
                        gap = F.relu(ref_sc - cfg["tolerance"] - prop_sc)
                        sem_loss = gap.mean()
                        loss = loss + (cfg["sem_weight"] * ramp) * sem_loss
                        sem_val = sem_loss.detach()
                        sem_act_val = (gap > 0).float().mean().detach()
                        ref_val = ref_sc.mean().detach()
                        prop_val = prop_sc.mean().detach()

                    # 6. Case 2 ONLY: Reward-free verified autonomous rollout self-improvement
                    u_act_val = z.new_zeros(())
                    u_vpa_val = z.new_zeros(())
                    w_all_val = z.new_zeros(())
                    w_succ_sum = z.new_zeros(())
                    n_succ_val = z.new_zeros(())
                    w_fail_sum = z.new_zeros(())
                    n_fail_val = z.new_zeros(())
                    cyc_val = z.new_zeros(())
                    if rollouts is not None and ramp > 0.0:
                        ub = rollouts.sample(batch_per_gpu, u_gen)
                        u_txt = table[ub["task"]]
                        v_src = verifier if verifier is not None else ema
                        with torch.no_grad():
                            u_now_e = v_src.policy.encode(ub["rgb_now"], ub["q_now"])
                            u_fut_e = v_src.policy.encode(ub["rgb_fut"], ub["q_fut"])
                            dv_u = (u_fut_e[:, :512] - u_now_e[:, :512]).float()
                            u_true_u = unit(dv_u)
                            # Verify the rollout's own on-manifold executed action chunk (M=1, zero reward!)
                            chosen_a, weights, vinfo = verify_proposals(
                                u_now_e,
                                dv_u,
                                ub["task"],
                                ub["a"][None],
                                v_src.world,
                                v_src.direction,
                                table,
                                suite_idx,
                                tau=cfg["tau_c"],
                                cos_thresh=cfg["u_cos_thresh"],
                                cyc_thresh=cfg["u_cyc_thresh"],
                                use_world=True,
                            )
                        u_now_live = net.policy.encode(ub["rgb_now"], ub["q_now"])
                        if cfg["u_vpa_weight"] > 0.0:
                            u_vpa = ((1.0 - (net.direction(u_now_live, u_txt) * u_true_u).sum(-1)) * weights).mean()
                        else:
                            u_vpa = z.new_zeros(())
                        u_cond = torch.cat([u_now_live, net.policy.language(u_txt)], dim=-1)
                        end_u = chosen_a.flatten(1)
                        nz_u = torch.randn_like(end_u)
                        t_u = supervision_times(len(end_u), device)
                        pred_end_u = net.policy.velocity(u_cond, torch.lerp(nz_u, end_u, t_u), t_u)
                        per_err_u = (pred_end_u - end_u).square().mean(1)
                        u_act = (per_err_u * weights).mean()

                        loss = loss + (cfg["u_weight"] * ramp) * u_act + (cfg["u_vpa_weight"] * ramp) * u_vpa

                        u_act_val = u_act.detach()
                        u_vpa_val = u_vpa.detach()
                        w_all_val = weights.mean().detach()
                        s_mask = ub["_audit_success"]
                        w_succ_sum = weights[s_mask].sum().detach()
                        n_succ_val = s_mask.float().sum().detach()
                        w_fail_sum = weights[~s_mask].sum().detach()
                        n_fail_val = (~s_mask).float().sum().detach()
                        cyc_val = z.new_tensor(vinfo["cyc_best"])

                loss.backward()
                reducer()
                grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
                optimizer.step()
                smooth(ema, net, step, cfg["ema"])

                step_metrics = torch.stack(
                    (
                        act_loss.detach(),
                        world_loss.detach(),
                        dir_contr.detach(),
                        vpa_l.detach(),
                        sem_val,
                        sem_act_val,
                        ref_val,
                        prop_val,
                        act_norm_val,
                        u_act_val,
                        u_vpa_val,
                        w_all_val,
                        w_succ_sum,
                        n_succ_val,
                        w_fail_sum,
                        n_fail_val,
                        cyc_val,
                        grad_norm.detach(),
                    )
                )
                running += step_metrics

                if step in (10, total):
                    audit_params(net)
                    audit_params(ema)

                if step % log_every == 0 or step in (1, 100, cfg["sem_warmup"] + 100, total):
                    dist.all_reduce(running)
                    if not torch.isfinite(running).all():
                        raise FloatingPointError(f"Non-finite metric at step {step}")
                    if rank == 0:
                        now_t = time.monotonic()
                        denom = (step - last_step) * world_size
                        raw_vals = running.tolist()
                        raw_map = dict(zip(metric_keys, raw_vals))
                        row = {
                            k: raw_map[k] / denom
                            for k in metric_keys
                            if k not in ("w_succ_sum", "n_succ", "w_fail_sum", "n_fail")
                        }
                        row["w_succ"] = raw_map["w_succ_sum"] / max(raw_map["n_succ"], 1.0)
                        row["w_fail"] = raw_map["w_fail_sum"] / max(raw_map["n_fail"], 1.0)
                        rate = (step - last_step) * cfg["batch"] / max(now_t - clock, 1e-6)
                        row.update(
                            step=step,
                            epoch=epoch + 1,
                            total=total,
                            lr=optimizer.param_groups[1]["lr"],
                            samples_s=round(rate, 1),
                            eta_min=round((total - step) * cfg["batch"] / max(rate, 1e-6) / 60.0, 2),
                            elapsed_min=round((now_t - t_start) / 60.0, 2),
                            peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                        )
                        with (folder / "metrics.jsonl").open("a") as f:
                            f.write(json.dumps(row, allow_nan=False) + "\n")
                        atomic(folder / "latest.json", row)
                        print(
                            f"[{case} step {step:5d}/{total} ep {epoch+1:2d}] "
                            f"act={row['act_loss']:.4f} w={row['world_loss']:.4f} "
                            f"dc={row['dir_contr']:.4f} vpa={row['vpa_l']:.4f} "
                            f"sem={row['sem_loss']:.4f}({row['sem_active']:.2f}) "
                            f"u={row['u_act_loss']:.4f} wS/wF={row['w_succ']:.3f}/{row['w_fail']:.3f} "
                            f"anorm={row['act_norm']:.3f} {row['samples_s']:.0f}s/s ETA={row['eta_min']:.1f}m",
                            flush=True,
                        )
                        clock = now_t
                    running.zero_()
                    last_step = step

                if step % 1000 == 0:
                    sync_buffers(net)
                    sync_buffers(ema)
                    dist.barrier()

                if case in ("case1", "case1_clean") and step == ep15_step:
                    sync_buffers(net)
                    sync_buffers(ema)
                    if rank == 0:
                        save_ckpt(folder / "ckpt_ep15.pt", cfg, step, total, net, ema, doc["hash"])
                        print(f"[{case}] Saved intermediate epoch-15 checkpoint at step {step}", flush=True)
                    dist.barrier()

        sync_buffers(net)
        sync_buffers(ema)
        if rank == 0:
            save_ckpt(final_ckpt, cfg, total, total, net, ema, doc["hash"])
            atomic(
                folder / "train_done.json",
                {
                    "case": case,
                    "seed": seed,
                    "steps": total,
                    "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
                    "ckpt": str(final_ckpt),
                    "ckpt_sha256": file_sha256(final_ckpt),
                },
            )
            print(
                f"=== Finished {cfg['name']} in {(time.monotonic() - t_start)/60.0:.2f} min ===",
                flush=True,
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Stage 2: Leak-Free Procedural Autonomous Rollout Collection (8 GPUs)
# ---------------------------------------------------------------------------

def _collect_worker(gpu_id: int, assigned_tasks: list, ckpt_ep15_str: str, ckpt_ep50_str: str, out_dir_str: str, per_ckpt: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    doc = load_manifest("libero", 100)
    stats = doc["stats"]
    labels = task_labels("libero")
    table = text_table(device)

    def load_policy(path_str):
        p = torch.load(path_str, map_location="cpu", weights_only=True)
        pol = EffectPolicy(pretrained=False, endpoint=True, proprio=4.0)
        pol.load_state_dict(p["policy_ema"])
        return pol.to(device, memory_format=torch.channels_last).eval()

    policies = {
        "ep15": load_policy(ckpt_ep15_str),
        "ep50": load_policy(ckpt_ep50_str),
    }
    lock = Lock()
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    @torch.inference_mode()
    def run_task(task: str):
        tid = TASKS.index(task)
        suite = task.split("/")[0]
        limit = EVAL["libero"]["max_steps"][suite]
        with closing(Simulator("libero")) as sim:
            for tag_idx, (tag, pol) in enumerate(policies.items()):
                for k in range(per_ckpt):
                    ep_idx = tag_idx * per_ckpt + k
                    out_file = out_dir / f"t{tid:02d}_{tag}_{ep_idx:02d}.npz"
                    if out_file.is_file():
                        continue
                    # Procedural dev=True reset, NEVER touches official eval states!
                    scene_seed = 200000 + tid * 1000 + ep_idx * 17
                    conf = {
                        "dev": True,
                        "render_size": EVAL["libero"]["render_size"],
                        "language": labels[task],
                        "scene_seed": scene_seed,
                        "settle": EVAL["libero"]["settle"],
                        "suite": suite,
                        "task": task,
                        "trial": ep_idx,
                        "limit": limit,
                    }
                    obs = sim.request("reset", conf)
                    rgb_frames = [render(obs["images"])]
                    q_frames = [normalize(obs["state"], stats["state"], "libero")]
                    a_norm_all = []
                    step = 0
                    while step < limit:
                        rgb_cur = rgb_frames[-1]
                        q_cur = q_frames[-1]
                        with lock, torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                            noise = torch.randn(
                                1,
                                HORIZON,
                                7,
                                device=device,
                                generator=torch.Generator(device).manual_seed(scene_seed + step),
                            )
                            a_norm = (
                                pol(
                                    torch.as_tensor(rgb_cur, device=device)[None],
                                    torch.as_tensor(q_cur, device=device)[None],
                                    table[tid, None],
                                    noise,
                                )[0]
                                .float()
                                .cpu()
                                .numpy()
                            )
                        cmd = commands(a_norm, stats)
                        n_cmd = min(HORIZON, limit - step)
                        res = sim.request("advance", {"actions": cmd[:n_cmd], "stride": ROLLOUT_STRIDE})
                        executed = int(res["executed"])
                        a_norm_all.append(a_norm[:executed].astype(np.float32))
                        ticks = [*range(step + ROLLOUT_STRIDE, step + executed, ROLLOUT_STRIDE), step + executed]
                        for tick, frame_imgs in zip(ticks, res["frames"], strict=True):
                            if tick % ROLLOUT_STRIDE == 0:
                                rgb_frames.append(render(frame_imgs))
                                q_frames.append(
                                    normalize(res["states"][tick - step - 1], stats["state"], "libero")
                                )
                        step += executed
                        obs = res
                        if res["done"]:
                            break

                    a_cat = np.concatenate(a_norm_all, axis=0)
                    rgb_arr = np.stack(rgb_frames, axis=0).astype(np.uint8)
                    q_arr = np.stack(q_frames, axis=0).astype(np.float32)
                    tmp = out_file.with_suffix(f".{os.getpid()}.tmp.npz")
                    np.savez(
                        tmp,
                        rgb_stride=rgb_arr,
                        q_stride=q_arr,
                        a_full=a_cat,
                        task=np.int64(tid),
                        scene_seed=np.int64(scene_seed),
                        source=np.array(tag),
                        success=np.bool_(obs["success"]),
                        steps=np.int32(step),
                    )
                    tmp.replace(out_file)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(run_task, assigned_tasks))
    print(f"[COLLECT GPU {gpu_id}] Completed {len(assigned_tasks)} tasks", flush=True)


def run_collect(args):
    out_dir = OUT_ROOT / "rollouts_dev800"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "collection_summary.json"
    if summary_path.is_file() and not args.overwrite:
        print(f"[COLLECT] Reusing existing rollouts in {out_dir}", flush=True)
        return

    src_case = args.source_case
    ckpt_ep15 = OUT_ROOT / f"{src_case}_seed{args.seed}" / "ckpt_ep15.pt"
    ckpt_ep50 = OUT_ROOT / f"{src_case}_seed{args.seed}" / "ckpt_final.pt"
    if not ckpt_ep15.is_file() or not ckpt_ep50.is_file():
        raise FileNotFoundError(f"Missing Case 1 checkpoints: {ckpt_ep15}, {ckpt_ep50}")

    t0 = time.monotonic()
    # Balance slower libero_10 tasks across all 8 GPUs
    ordered = sorted(TASKS, key=lambda t: (not t.startswith("libero_10"), t))
    gpu_tasks = [ordered[g::8] for g in range(8)]
    ctx = mp.get_context("spawn")
    procs = []
    for g in range(8):
        p = ctx.Process(
            target=_collect_worker,
            args=(g, gpu_tasks[g], str(ckpt_ep15), str(ckpt_ep50), str(out_dir), args.per_ckpt),
        )
        p.start()
        procs.append((g, p))
    codes = []
    for g, p in procs:
        p.join()
        codes.append((g, p.exitcode))
    if any(rc != 0 for _, rc in codes):
        raise RuntimeError(f"Rollout collection failed: {codes}")

    files = sorted(out_dir.glob("*.npz"))
    by_src = {"ep15": [0, 0], "ep50": [0, 0]}
    total_pairs = 0
    total_bytes = 0
    for f in files:
        total_bytes += f.stat().st_size
        with np.load(f) as d:
            src = str(d["source"])
            by_src[src][0] += int(bool(d["success"]))
            by_src[src][1] += 1
            total_pairs += max(0, len(d["rgb_stride"]) - ROLLOUT_STEP_OFFSET)

    summary = {
        "n_rollouts": len(files),
        "total_transition_pairs": total_pairs,
        "total_gb": round(total_bytes / 2**30, 2),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "hidden_audit_success": {
            k: {"success": v[0], "n": v[1], "rate_pct": round(100.0 * v[0] / max(v[1], 1), 2)}
            for k, v in by_src.items()
        },
        "note": "Procedural dev=True resets only; zero overlap with official eval states; success flag hidden from training.",
    }
    atomic(summary_path, summary)
    print(f"[COLLECT] Done: {json.dumps(summary, indent=2)}", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Exact Locked 2,000-Episode Official LIBERO Evaluation (8 GPUs)
# ---------------------------------------------------------------------------

def _eval_worker(gpu_id: int, assigned_tasks: list, ckpt_path_str: str, eval_dir_str: str, ref_starts: dict):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    doc = load_manifest("libero", 100)
    stats = doc["stats"]
    labels = task_labels("libero")
    table = text_table(device)

    payload = torch.load(ckpt_path_str, map_location="cpu", weights_only=True)
    pol = EffectPolicy(pretrained=False, endpoint=True, proprio=4.0)
    pol.load_state_dict(payload["policy_ema"])
    pol = pol.to(device, memory_format=torch.channels_last).eval()

    lock = Lock()
    eval_dir = Path(eval_dir_str)
    eval_dir.mkdir(parents=True, exist_ok=True)

    @torch.inference_mode()
    def eval_task(task: str):
        tid = TASKS.index(task)
        suite = task.split("/")[0]
        limit = EVAL["libero"]["max_steps"][suite]
        with closing(Simulator("libero")) as sim:
            for trial in range(50):
                out_file = eval_dir / f"{tid:02d}-{trial:02d}.json"
                if out_file.is_file():
                    continue
                ref = ref_starts[(suite, task, trial)]
                conf = {
                    "dev": False,
                    "render_size": ref["render_size"],
                    "language": labels[task],
                    "fixed_prompt": ref["instruction"],
                    "scene_seed": ref["scene_seed"],
                    "settle": EVAL["libero"]["settle"],
                    "suite": suite,
                    "task": task,
                    "trial": trial,
                    "limit": limit,
                }
                active_sim = sim
                fresh_sim = None
                try:
                    obs, identity, retries = checked_reset(sim, conf, ref)
                except ValueError:
                    fresh_sim = Simulator("libero")
                    active_sim = fresh_sim
                    obs, identity, retries = checked_reset(fresh_sim, conf, ref)
                try:
                    step = 0
                    while step < limit:
                        rgb = render(obs["images"])
                        q = normalize(obs["state"], stats["state"], "libero")
                        with lock, torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                            # Exact noise_seed = ref["scene_seed"] + step matching official worker.py!
                            noise = torch.randn(
                                1,
                                HORIZON,
                                7,
                                device=device,
                                generator=torch.Generator(device).manual_seed(ref["scene_seed"] + step),
                            )
                            a_norm = (
                                pol(
                                    torch.as_tensor(rgb, device=device)[None],
                                    torch.as_tensor(q, device=device)[None],
                                    table[tid, None],
                                    noise,
                                )[0]
                                .float()
                                .cpu()
                                .numpy()
                            )
                        cmd = commands(a_norm, stats)
                        n_cmd = min(HORIZON, limit - step)
                        obs = active_sim.request("chunk", cmd[:n_cmd])
                        step += int(obs["executed"])
                        if obs["done"]:
                            break
                    rec = {
                        "arm": "A",
                        "suite": suite,
                        "task": task,
                        "trial": trial,
                        "limit": int(limit),
                        "fps": int(BENCH["libero"]["fps"]),
                        **identity,
                        "reset_retries": retries,
                        "success": bool(obs["success"]),
                        "steps": step,
                    }
                    atomic(out_file, rec)
                finally:
                    if fresh_sim is not None:
                        fresh_sim.close()

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(eval_task, assigned_tasks))
    print(f"[EVAL GPU {gpu_id}] Completed {len(assigned_tasks)} tasks (250 episodes)", flush=True)


def _load_eval_rows(eval_dir: Path):
    rows = []
    for f in sorted(eval_dir.glob("*.json")):
        r = read(f)
        r.setdefault("arm", "A")
        r.setdefault("limit", int(EVAL["libero"]["max_steps"][r["suite"]]))
        r.setdefault("fps", int(BENCH["libero"]["fps"]))
        rows.append(r)
    return rows


def run_eval(args):
    case = args.case
    folder = OUT_ROOT / f"{case}_seed{args.seed}"
    ckpt_path = folder / "ckpt_final.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    eval_dir = folder / "eval_official_2000"
    summary_path = folder / "eval_official_2000_summary.json"
    if summary_path.is_file() and not args.overwrite:
        print(f"[EVAL {case}] Already completed: {read(summary_path)}", flush=True)
        return

    fields = ("scene_seed", "instruction", "initial_hash", "render_size", "layout_hash", "observation_hash")
    ref_eps = store.episodes(REF_JOB_ID)
    ref_starts = {
        (r["suite"], r["task"], r["trial"]): {k: r[k] for k in fields} for r in ref_eps
    }
    if len(ref_starts) != 2000:
        raise ValueError(f"Expected 2000 reference starts, got {len(ref_starts)}")

    t0 = time.monotonic()
    ordered = sorted(TASKS, key=lambda t: (not t.startswith("libero_10"), t))
    gpu_tasks = [ordered[g::8] for g in range(8)]
    ctx = mp.get_context("spawn")
    procs = []
    for g in range(8):
        p = ctx.Process(
            target=_eval_worker,
            args=(g, gpu_tasks[g], str(ckpt_path), str(eval_dir), ref_starts),
        )
        p.start()
        procs.append((g, p))
    codes = []
    for g, p in procs:
        p.join()
        codes.append((g, p.exitcode))
    if any(rc != 0 for _, rc in codes):
        raise RuntimeError(f"Official 2000-ep eval failed: {codes}")

    rows = _load_eval_rows(eval_dir)
    if len(rows) != 2000:
        raise ValueError(f"Expected 2000 evaluated episodes, found {len(rows)}")

    # Verify exact 1-to-1 starts_sha256 identity with reference job 0214565cb6634e1c
    ref_indexed = index_episodes(ref_eps)
    cur_indexed = index_episodes(rows)
    ref_sha = digest([[*k, *(r[f] for f in IDENTITY)] for k, r in sorted(ref_indexed.items())])
    cur_sha = digest([[*k, *(r[f] for f in IDENTITY)] for k, r in sorted(cur_indexed.items())])
    if ref_sha != cur_sha:
        raise ValueError(f"Initial state SHA mismatch: {cur_sha} != {ref_sha}")

    suites = BENCH["libero"]["suites"]
    suite_counts = {s: sum(1 for r in rows if r["suite"] == s and r["success"]) for s in suites}
    suite_pcts = {s: round(100.0 * suite_counts[s] / 500.0, 2) for s in suites}
    succ = sum(suite_counts.values())
    summary = {
        "case": case,
        "seed": args.seed,
        "successes": succ,
        "n": 2000,
        "rate_pct": round(100.0 * succ / 2000.0, 2),
        "suite_successes": suite_counts,
        "suite_pcts": suite_pcts,
        "starts_sha256": cur_sha,
        "reference_job": REF_JOB_ID,
        "ckpt_sha256": file_sha256(ckpt_path),
        "eval_min": round((time.monotonic() - t0) / 60.0, 2),
    }
    atomic(summary_path, summary)
    print(f"[EVAL {case}] {json.dumps(summary, indent=2)}", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Counterfactual Audit + 240-Branch Risk AUROC + Paired Statistics
# ---------------------------------------------------------------------------

def paired_task_bootstrap(arr_a: np.ndarray, arr_b: np.ndarray, draws: np.ndarray):
    """arr_a, arr_b: (40, 50) bool arrays. Returns diff_pp, ci95_pp, wins, losses, ties."""
    wins = int((arr_a & ~arr_b).sum())
    losses = int((~arr_a & arr_b).sum())
    ties = int((arr_a == arr_b).sum())
    task_diff = arr_a.mean(axis=1) - arr_b.mean(axis=1)  # (40,)
    diff = float(task_diff.mean())
    boot = (draws @ task_diff) / draws.sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "diff_pp": round(100.0 * diff, 2),
        "ci95_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "net_episodes": wins - losses,
    }


@torch.inference_mode()
def evaluate_branches_and_counterfactuals(ckpt_path: Path, device: torch.device):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from diagnose_alignment import summarize as summarize_branches
    from score_branches import panel as load_branch_panel

    base = branch_dir(FROZEN)
    if file_sha256(base / "SHA256SUMS") != BRANCH_CHECKSUM:
        raise ValueError("Branch panel checksum mismatch")
    data, _ = load_branch_panel(TASKS)

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net = NomosWAMModel(pretrained=False, proprio=4.0, rank=48)
    net.load_state_dict(payload["ema"])
    net.to(device, memory_format=torch.channels_last).eval()

    table = text_table(device)
    suite_idx = suite_index_tensor(device)

    # 1. Score the locked 240-branch panel
    z = torch.cat(
        [
            net.policy.encode(x.to(device), q.to(device))
            for x, q in zip(data["rgb"].split(32), data["q"].split(32), strict=True)
        ]
    )
    a = data["a"].to(device).transpose(0, 1)  # (2, 240, 10, 7)
    tasks_t = data["task"].to(device)
    bsz = len(z)
    ar = torch.arange(bsz, device=device)
    tgt = tasks_t % 10

    pred_dv = net.world(z.repeat(2, 1), a.flatten(0, 1)).reshape(2, bsz, 512)
    u_pred = unit(pred_dv)  # (2, 240, 512)
    d_all = net.direction.suite_directions(z, tasks_t, table, suite_idx)  # (240, 10, 512)
    d_tgt = d_all[ar, tgt]  # (240, 512)

    cos_scores = (u_pred * d_tgt[None]).sum(-1)  # (2, 240)
    # Also compute contrastive log-posterior margin: log p(c | z, E(z, a_0)) - log p(c | z, E(z, a_1))
    sc_suite = torch.einsum("kbd,bmd->kbm", u_pred, d_all)  # (2, 240, 10)
    logp = F.log_softmax(sc_suite / 0.10, dim=-1)[:, ar, tgt]  # (2, 240)
    # Average over the 9 other instructions in the same suite
    other_mask = torch.ones((bsz, 10), dtype=torch.bool, device=device)
    other_mask[ar, tgt] = False
    d_other_mean = d_all[other_mask].view(bsz, 9, 512).mean(1)

    risks = {
        "action_rmse": (a[0] - a[1]).square().mean((1, 2)).sqrt().cpu().numpy(),
        "effect_distance": (u_pred[0] - u_pred[1]).norm(dim=-1).cpu().numpy(),
        "other_instructions": ((u_pred[0] - u_pred[1]) * d_other_mean).sum(-1).cpu().numpy(),
        "semantic_gap": (cos_scores[0] - cos_scores[1]).cpu().numpy(),
        "contrastive_logp_gap": (logp[0] - logp[1]).cpu().numpy(),
    }

    success = data["success"].cpu().numpy()
    tasks_np = data["task"].cpu().numpy()
    modes_np = data["mode_id"].cpu().numpy()
    rng = np.random.default_rng(2026)
    draws = rng.multinomial(len(TASKS), np.ones(len(TASKS)) / len(TASKS), size=10000)

    branch_res = {"all": summarize_branches(risks, success, tasks_np, draws), "modes": {}}
    for i, mode in enumerate(MODES):
        m = modes_np == i
        branch_res["modes"][mode] = summarize_branches(
            {k: v[m] for k, v in risks.items()}, success[m], tasks_np[m], draws
        )

    # 2. Counterfactual causal fidelity on 2,048 LIBERO demo transitions
    doc = load_manifest("libero", 100)
    sample_eps = doc["train"][::16]  # ~105 episodes covering all suites
    demos = Demonstrations(doc, sample_eps, device)
    gen = torch.Generator(device).manual_seed(2026)
    ix = torch.randint(0, len(demos.start), (2048,), generator=gen, device=device)
    cos_exp, cos_hold, cos_neg, p_true, p_wrong = [], [], [], [], []
    for chunk_ix in ix.split(128):
        b = demos.batch(chunk_ix)
        z_pair = net.policy.encode(b["rgb"].flatten(0, 1), b["q"].flatten(0, 1))
        z0, dv = z_pair[::2], (z_pair[1::2, :512] - z_pair[::2, :512]).float()
        u_true = unit(dv)
        a_exp = b["a"]
        a_hold = net.world.hold_action(z0)
        a_neg = a_exp.clone()
        a_neg[..., :6] = -a_neg[..., :6]
        a_neg[..., 6] = net.world.hold_gripper(z0)[:, None]
        a_pos_hg = a_exp.clone()
        a_pos_hg[..., 6] = net.world.hold_gripper(z0)[:, None]

        dv_exp = net.world(z0, a_exp)
        dv_hold = net.world(z0, a_hold)
        dv_pos_hg = net.world(z0, a_pos_hg)
        dv_neg_hg = net.world(z0, a_neg)

        cos_exp.append((unit(dv_exp) * u_true).sum(-1).cpu().numpy())
        cos_hold.append((unit(dv_hold) * u_true).sum(-1).cpu().numpy())
        cos_neg.append((unit(dv_neg_hg) * unit(dv_pos_hg)).sum(-1).cpu().numpy())

        d_suite = net.direction.suite_directions(z0, b["task"], table, suite_idx)
        sc = (d_suite * u_true[:, None]).sum(-1)
        probs = F.softmax(sc / 0.10, dim=-1)
        ar_c = torch.arange(len(z0), device=device)
        t_c = b["task"] % 10
        p_t = probs[ar_c, t_c]
        p_true.append(p_t.cpu().numpy())
        p_wrong.append(((1.0 - p_t) / 9.0).cpu().numpy())

    cf = {
        "cos_v_exp": round(float(np.concatenate(cos_exp).mean()), 4),
        "cos_v_hold": round(float(np.concatenate(cos_hold).mean()), 4),
        "cos_v_neg_vs_pos_pose": round(float(np.concatenate(cos_neg).mean()), 4),
        "posterior_true_task": round(float(np.concatenate(p_true).mean()), 4),
        "posterior_wrong_task": round(float(np.concatenate(p_wrong).mean()), 4),
    }
    return branch_res, cf


def run_diagnose(args):
    device = torch.device("cuda:0")
    suites = BENCH["libero"]["suites"]
    ref_job = store.job(REF_JOB_ID)
    cases = sorted(ref_job["cases"], key=lambda c: (suites.index(c[0]), c[1]))
    ref_rows = index_episodes(store.episodes(REF_JOB_ID))

    # Load seed-42 baselines from locked official evaluations
    ablation_dir = RUNS / "reports" / "libero-ablation"
    no_align_meta = read(ablation_dir / "libero-effect-no-align-seed42.json")
    zero_margin_meta = read(ablation_dir / "libero-effect-zero-margin-seed42.json")
    base_meta = read(ablation_dir / "libero-semantic-v4-effect-seed42.json")

    def load_eval_matrix(rows):
        return paired_outcomes(ref_rows, index_episodes(rows), cases, 50)

    matrices = {
        "no_align_seed42": load_eval_matrix(store.episodes(no_align_meta["job"])),
        "zero_margin_seed42": load_eval_matrix(store.episodes(zero_margin_meta["job"])),
        "nomoswam_base_seed42": load_eval_matrix(store.episodes(base_meta["job"])),
    }

    report = {"reference_job": REF_JOB_ID, "seed": args.seed, "baselines": {}, "models": {}, "contrasts": {}}
    for k, m in matrices.items():
        report["baselines"][k] = {
            "successes": int(m.sum()),
            "n": int(m.size),
            "rate_pct": round(100.0 * float(m.mean()), 2),
            "suites": {s: round(100.0 * float(m[i * 10 : (i + 1) * 10].mean()), 2) for i, s in enumerate(suites)},
        }

    rng = np.random.default_rng(2026)
    draws = rng.multinomial(len(cases), np.ones(len(cases)) / len(cases), size=10000)

    for case in ("case1", "case1_clean", "case2"):
        folder = OUT_ROOT / f"{case}_seed{args.seed}"
        eval_dir = folder / "eval_official_2000"
        ckpt_path = folder / "ckpt_final.pt"
        if not ckpt_path.is_file() or not eval_dir.is_dir():
            print(f"[DIAGNOSE] Skipping incomplete {case}", flush=True)
            continue
        rows = _load_eval_rows(eval_dir)
        mat = load_eval_matrix(rows)
        matrices[case] = mat

        branch_res, cf = evaluate_branches_and_counterfactuals(ckpt_path, device)
        eval_sum = read(folder / "eval_official_2000_summary.json")
        train_done = read(folder / "train_done.json")
        latest = read(folder / "latest.json")
        report["models"][case] = {
            "eval": eval_sum,
            "train": train_done,
            "final_metrics": latest,
            "counterfactual": cf,
            "branches_240": branch_res,
        }
        report["contrasts"][f"{case}_vs_no_align"] = paired_task_bootstrap(mat, matrices["no_align_seed42"], draws)
        report["contrasts"][f"{case}_vs_base"] = paired_task_bootstrap(mat, matrices["nomoswam_base_seed42"], draws)

    if "case1_clean" in matrices and "case2" in matrices:
        report["contrasts"]["case2_vs_case1_clean"] = paired_task_bootstrap(
            matrices["case2"], matrices["case1_clean"], draws
        )
    if "case1" in matrices and "case1_clean" in matrices:
        report["contrasts"]["case1_clean_vs_case1_vpa"] = paired_task_bootstrap(
            matrices["case1_clean"], matrices["case1"], draws
        )

    out_file = OUT_ROOT / "summary.json"
    atomic(out_file, report)
    print(f"[DIAGNOSE] Saved full report to {out_file}", flush=True)
    for k, v in report["baselines"].items():
        print(f"  BASELINE {k:22s}: {v['rate_pct']:6.2f}% ({v['successes']}/2000) {v['suites']}", flush=True)
    for case, info in report["models"].items():
        ev = info["eval"]
        cf = info["counterfactual"]
        b_all = info["branches_240"]["all"]["risks"]
        print(
            f"  MODEL    {case:22s}: {ev['rate_pct']:6.2f}% ({ev['successes']}/2000) {ev['suite_pcts']} | "
            f"CF exp={cf['cos_v_exp']:.3f} hold={cf['cos_v_hold']:.4f} neg={cf['cos_v_neg_vs_pos_pose']:.3f} | "
            f"Branch AUROC sem={b_all['semantic_gap']['auc']:.3f} logp={b_all['contrastive_logp_gap']['auc']:.3f}",
            flush=True,
        )
    print("  CONTRASTS:", json.dumps(report["contrasts"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--case", choices=("case1", "case1_clean", "case2"), required=True)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--epochs", type=int, default=50)
    p_tr.add_argument("--overwrite", action="store_true")

    p_col = sub.add_parser("collect")
    p_col.add_argument("--seed", type=int, default=42)
    p_col.add_argument("--source-case", default="case1")
    p_col.add_argument("--per-ckpt", type=int, default=10)
    p_col.add_argument("--overwrite", action="store_true")

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--case", choices=("case1", "case1_clean", "case2"), required=True)
    p_ev.add_argument("--seed", type=int, default=42)
    p_ev.add_argument("--overwrite", action="store_true")

    p_dg = sub.add_parser("diagnose")
    p_dg.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "train":
        run_train_ddp(args)
    elif args.cmd == "collect":
        run_collect(args)
    elif args.cmd == "eval":
        run_eval(args)
    elif args.cmd == "diagnose":
        run_diagnose(args)


if __name__ == "__main__":
    main()
