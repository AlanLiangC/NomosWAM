"""RoboTwin 2.0 Cross-Scale NomosWAM Study (6.02B 3-Camera Dual-Arm FastWAM).

Subcommands:
  train-verifier  Train DualArmControlAffineVisualWorld + DualArmContrastiveDirection on cached
                  Wan2.2 VAE latents across all 50 RoboTwin tasks (~5 min on 1 GPU).
  audit           Compare legacy VisualEffect (rt_wam_effect.py) vs Double-Deconfounded NomosWAM
                  on 250 held-out RoboTwin validation episodes, 62 arm-word episodes, and real
                  autonomous dual-arm rollouts (counterfactuals, wrong-task, action-corruption, failures).
  collect         Collect 600 leak-free autonomous rollouts on the 12 hardest RoboTwin tasks
                  (trials 50..74, strictly disjoint from eval trials 0..24) using Fast Batched Eval.
  train-lora      8-GPU DDP LoRA training on 6.02B FastWAM for naive_lora, dir_only_lora, nomoswam_lora.
  eval-all        Evaluate release_base + all 3 LoRA arms on 600 locked official RoboTwin starts
                  (12 hardest tasks x Clean & Randomized x trials 0..24) + paired bootstrap report.
"""

import argparse
import copy
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nomoswam.config import BENCH, PROMPT, RUNS, atomic, read
from nomoswam.data.manifest import load_manifest, tasks as benchmark_tasks
from nomoswam.data.samples import context
from nomoswam.evaluation.fast_robotwin import OFFICIAL_RT_JOB, load_archived_starts
from nomoswam.semantic.effect_train import GradientMean, smooth
from nomoswam.semantic.model import sentence
from nomoswam.semantic.rt_c2 import DualArmContrastiveDirection, DualArmControlAffineVisualWorld, verify_dual_arm
from nomoswam.semantic.rt_wam import DTYPE, LENGTH, REPLAN, SHA, WEIGHTS, Codec, adapt, backbone, prefill, velocity
from nomoswam.semantic.rt_wam_data import LATENT, cache_dir, cache_path, controls, frames, read_episode, windows
from nomoswam.semantic.rt_wam_effect import FEATURES, VisualEffect, unit, visual

OUT_ROOT = RUNS / "reports" / "robotwin-nomoswam"
ALL_TASKS = tuple(benchmark_tasks("robotwin"))
HARD_12_TASKS = (
    "hanging_mug",
    "place_can_basket",
    "move_stapler_pad",
    "turn_switch",
    "stack_bowls_three",
    "place_object_basket",
    "pick_diverse_bottles",
    "put_bottles_dustbin",
    "stamp_seal",
    "handover_block",
    "press_stapler",
    "put_object_cabinet",
)
STRIDE = 8
OFFSET = REPLAN // STRIDE  # 3


def compute_task_sentence_table(doc, device):
    """(50, 4096) mean T5 sentence embedding per RoboTwin task from cached training prompts."""
    by_task = defaultdict(list)
    for ep in doc["train"]:
        if len(by_task[ep["task"]]) < 16:
            by_task[ep["task"]].append(ep["instruction"])
    rows = []
    for t in ALL_TASKS:
        vecs = [sentence(context("robotwin", PROMPT.format(task=inst))) for inst in sorted(set(by_task[t]))]
        rows.append(torch.stack(vecs, dim=0).mean(0))
    return torch.stack(rows, dim=0).to(device)  # (50, 4096)


def load_pooled_windows(doc, episodes, max_per_ep=None, *, keep_full_latent=False):
    """Load pre-cached Wan2.2 VAE latents from disk (zero video decoding!)."""
    folder = cache_dir(doc, STRIDE)
    codec = Codec()
    task_to_id = {t: i for i, t in enumerate(ALL_TASKS)}

    def load_one(ep):
        _, z, (q, a, valid) = read_episode(ep, STRIDE, folder, codec)
        if z.dtype != DTYPE:
            raise ValueError(f"Expected cached BF16 latent for episode {ep['id']}")
        m = windows(ep, STRIDE)
        idx = np.arange(m)
        if max_per_ep is not None and m > max_per_ep:
            idx = np.linspace(0, m - 1, max_per_ep).round().astype(int)
        z_now = z[idx]
        z_fut = z[idx + OFFSET]
        v_now = visual(z_now)  # (k, 1440) float32
        v_fut = visual(z_fut)  # (k, 1440) float32
        sent = sentence(context("robotwin", PROMPT.format(task=ep["instruction"])))  # (4096,)
        out = {
            "v_now": v_now,
            "dv": (v_fut - v_now),
            "q": torch.from_numpy(q[idx]),
            "a": torch.from_numpy(a[idx]),
            "valid": torch.from_numpy(valid[idx]),
            "task": torch.full((len(idx),), task_to_id[ep["task"]], dtype=torch.long),
            "sent": sent[None].expand(len(idx), -1).clone(),
            "ep_id": ep["id"],
            "instruction": ep["instruction"],
        }
        if keep_full_latent:
            out["z_now"] = z_now  # (k, 48, 1, 24, 20) BF16
            out["ctx"] = context("robotwin", PROMPT.format(task=ep["instruction"]))
        return out

    t0 = time.monotonic()
    with ThreadPoolExecutor(24) as pool:
        items = list(pool.map(load_one, episodes))

    res = {
        "v_now": torch.cat([x["v_now"] for x in items], dim=0),
        "dv": torch.cat([x["dv"] for x in items], dim=0),
        "q": torch.cat([x["q"] for x in items], dim=0),
        "a": torch.cat([x["a"] for x in items], dim=0),
        "valid": torch.cat([x["valid"] for x in items], dim=0),
        "task": torch.cat([x["task"] for x in items], dim=0),
        "sent": torch.cat([x["sent"] for x in items], dim=0),
    }
    if keep_full_latent:
        res["z_now"] = torch.cat([x["z_now"] for x in items], dim=0)
        # Map unique instructions to compact table to save RAM
        uniq = sorted({x["instruction"] for x in items})
        u_map = {s: i for i, s in enumerate(uniq)}
        res["ctx_table"] = torch.stack([context("robotwin", PROMPT.format(task=s)) for s in uniq], dim=0)
        res["ctx_idx"] = torch.cat([torch.full((len(x["v_now"]),), u_map[x["instruction"]], dtype=torch.long) for x in items])
    print(f"Loaded {len(res['v_now'])} RoboTwin windows from {len(episodes)} cached eps in {time.monotonic()-t0:.1f}s", flush=True)
    return res


def auc_score(pos, neg):
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    sorted_s = scores[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    n1, n0 = len(pos), len(neg)
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# ---------------------------------------------------------------------------
# Subcommand 1: Train Dual-Arm Double-Deconfounded Verifier (all 50 tasks)
# ---------------------------------------------------------------------------

def cmd_train_verifier(args):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ckpt_path = OUT_ROOT / "dual_arm_verifier.pt"
    if ckpt_path.is_file() and not args.overwrite:
        print(f"[VERIFIER] Reusing existing {ckpt_path}", flush=True)
        return

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    doc = load_manifest("robotwin", 100)
    by_task = defaultdict(list)
    for ep in doc["train"]:
        by_task[ep["task"]].append(ep)
    # 50 episodes per task x 50 tasks = 2,500 episodes (~60k windows) loaded straight from VAE cache!
    train_eps = [ep for t in ALL_TASKS for ep in by_task[t][: args.eps_per_task]]
    data = load_pooled_windows(doc, train_eps)
    task_table = compute_task_sentence_table(doc, device)  # (50, 4096)

    v_now = data["v_now"].to(device)
    dv = data["dv"].to(device)
    q = data["q"].to(device)
    a = data["a"].to(device)
    task_ids = data["task"].to(device)
    sent = data["sent"].to(device)
    n = len(v_now)

    world = DualArmControlAffineVisualWorld(FEATURES, hidden=768, rank=64, bins=6).to(device)
    direction = DualArmContrastiveDirection(FEATURES, hidden=768).to(device)
    direction.set_center(task_table)
    ema_world = copy.deepcopy(world).requires_grad_(False).eval()
    ema_dir = copy.deepcopy(direction).requires_grad_(False).eval()

    opt = torch.optim.AdamW(
        list(world.parameters()) + list(direction.parameters()),
        lr=3e-4,
        weight_decay=0.01,
        betas=(0.9, 0.99),
        fused=True,
    )

    t0 = time.monotonic()
    steps = args.steps
    bsz = args.batch
    tau = 0.10
    history = []
    rw = rd = rpos = 0.0
    log_every = 1000
    for step in range(1, steps + 1):
        mult = min(step / 400, 1.0) * (0.55 + 0.45 * math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = 3e-4 * mult
        ix = torch.randint(0, n, (bsz,), device=device)
        vn, dvt, qt, at, tk, st = v_now[ix], dv[ix], q[ix], a[ix], task_ids[ix], sent[ix]
        u_true = unit(dvt)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred_dv = world(vn, qt, at)
            w_loss = F.mse_loss(pred_dv, dvt) + (1.0 - (unit(pred_dv) * u_true).sum(-1).mean())

            # 50-task contrastive InfoNCE + instance-prompt positive alignment
            d_all = direction.all_task_directions(vn, qt, task_table)  # (B, 50, 1440)
            sc = (d_all * u_true[:, None, :]).sum(-1)  # (B, 50)
            pos_sc = sc[torch.arange(bsz, device=device), tk]
            d_inst = direction.forward_sent(vn, qt, st)
            pos_inst = (d_inst * u_true).sum(-1)
            d_loss = 0.5 * (1.0 - pos_sc).mean() + 0.5 * (1.0 - pos_inst).mean() + 0.5 * F.cross_entropy(sc / tau, tk)

            loss = w_loss + d_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(world.parameters()) + list(direction.parameters()), 1.0)
        opt.step()
        smooth(ema_world, world, step, 0.99)
        smooth(ema_dir, direction, step, 0.99)

        rw += w_loss.item()
        rd += d_loss.item()
        rpos += pos_sc.mean().item()
        if step % log_every == 0 or step == steps:
            rec = {
                "step": step,
                "world_loss": round(rw / log_every, 4),
                "dir_loss": round(rd / log_every, 4),
                "pos_cos": round(rpos / log_every, 4),
                "elapsed_s": round(time.monotonic() - t0, 1),
            }
            history.append(rec)
            print(f"[RT-VERIFIER step {step:5d}/{steps}] {rec}", flush=True)
            rw = rd = rpos = 0.0

    torch.save(
        {
            "world": {k: v.cpu() for k, v in ema_world.state_dict().items()},
            "direction": {k: v.cpu() for k, v in ema_dir.state_dict().items()},
            "task_table": task_table.cpu(),
            "tasks": ALL_TASKS,
            "history": history,
            "elapsed_s": round(time.monotonic() - t0, 1),
        },
        ckpt_path,
    )
    print(f"[VERIFIER] Saved {ckpt_path} in {(time.monotonic()-t0)/60.0:.2f} min", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: Comprehensive Audit (Old VisualEffect vs Double-Deconfounded NomosWAM)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def cmd_audit(args):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    doc = load_manifest("robotwin", 100)

    v_ckpt = torch.load(OUT_ROOT / "dual_arm_verifier.pt", map_location="cpu", weights_only=True)
    world = DualArmControlAffineVisualWorld(FEATURES, hidden=768, rank=64, bins=6).to(device).eval()
    world.load_state_dict(v_ckpt["world"])
    direction = DualArmContrastiveDirection(FEATURES, hidden=768).to(device).eval()
    direction.load_state_dict(v_ckpt["direction"])
    task_table = v_ckpt["task_table"].to(device)

    # Load legacy VisualEffect from robotwin-wam-visual-v2-seed42/resume.pt for head-to-head audit!
    old_ckpt_path = RUNS / "experiments" / "robotwin-wam-visual-v2-seed42" / "resume.pt"
    old_proxy = None
    if old_ckpt_path.is_file():
        old_state = torch.load(old_ckpt_path, map_location="cpu", weights_only=True)["ema"]
        proxy_sd = {k[len("proxy."):]: v for k, v in old_state.items() if k.startswith("proxy.")}
        old_proxy = VisualEffect().to(device).eval()
        old_proxy.load_state_dict(proxy_sd)

    # 1. Held-out validation set (all 250 validation episodes = 5 per task x 50 tasks)
    val_data = load_pooled_windows(doc, doc["validation"])
    n_val = len(val_data["v_now"])
    rng = np.random.default_rng(2026)

    v_now = val_data["v_now"].to(device)
    dv = val_data["dv"].to(device)
    q = val_data["q"].to(device)
    a = val_data["a"].to(device)
    tk = val_data["task"].to(device)
    u_true = unit(dv)

    # Counterfactual actions: exact hold & exact negated dual-arm pose velocities (at hold gripper)
    a_hold = world.hold_action(q)
    hold_q = (q * world.scale + world.offset)[:, None, :]
    a_pos_hg = a[:, :REPLAN].clone()
    a_pos_hg[..., 6] = hold_q[..., 6]
    a_pos_hg[..., 13] = hold_q[..., 13]
    a_neg_hg = hold_q + (hold_q - a_pos_hg)  # exact -(a - hold) for all 12 pose joints, 0 for grippers!

    # Wrong-task indices and mismatched actions
    wrong_tk = (tk + torch.randint(1, len(ALL_TASKS), (n_val,), device=device)) % len(ALL_TASKS)
    perm_mis = torch.randperm(n_val, device=device)
    # Ensure mismatched action comes from a different task
    same_mask = tk[perm_mis] == tk
    if same_mask.any():
        perm_mis[same_mask] = (perm_mis[same_mask] + 137) % n_val
    a_mis = a[perm_mis]

    # Evaluate NomosWAM verifier in batches
    cos_exp, cos_hold, cos_neg_vs_pos = [], [], []
    p_true, p_wrong = [], []
    w_obs_clean, w_obs_wrong, w_obs_mis, w_obs_neg, w_obs_hold = [], [], [], [], []
    w_c2_clean, w_c2_wrong, w_c2_mis, w_c2_neg, w_c2_hold = [], [], [], [], []

    old_cos_exp, old_cos_hold, old_cos_neg = [], [], []
    old_obs_true, old_obs_wrong = [], []

    for st in range(0, n_val, 128):
        ed = min(st + 128, n_val)
        vn, dvt, ut, qt, at = v_now[st:ed], dv[st:ed], u_true[st:ed], q[st:ed], a[st:ed]
        t_cur, t_wrg = tk[st:ed], wrong_tk[st:ed]
        ah, ap, an, am = a_hold[st:ed], a_pos_hg[st:ed], a_neg_hg[st:ed], a_mis[st:ed]

        pred_e = world(vn, qt, at)
        pred_h = world(vn, qt, ah)
        pred_p = world(vn, qt, ap)
        pred_n = world(vn, qt, an)
        cos_exp.append((unit(pred_e) * ut).sum(-1).cpu().numpy())
        cos_hold.append((unit(pred_h) * ut).sum(-1).cpu().numpy())
        cos_neg_vs_pos.append((unit(pred_n) * unit(pred_p)).sum(-1).cpu().numpy())

        d_all = direction.all_task_directions(vn, qt, task_table)
        sc = (d_all * ut[:, None, :]).sum(-1)
        probs = F.softmax(sc / 0.10, dim=-1)
        ar = torch.arange(len(vn), device=device)
        p_true.append(probs[ar, t_cur].cpu().numpy())
        p_wrong.append(probs[ar, t_wrg].cpu().numpy())

        for t_arg, a_arg, wo_l, wc_l in (
            (t_cur, at, w_obs_clean, w_c2_clean),
            (t_wrg, at, w_obs_wrong, w_c2_wrong),
            (t_cur, am, w_obs_mis, w_c2_mis),
            (t_cur, an, w_obs_neg, w_c2_neg),
            (t_cur, ah, w_obs_hold, w_c2_hold),
        ):
            wo, _ = verify_dual_arm(vn, dvt, qt, t_arg, a_arg, world, direction, task_table, use_world=False)
            wc, _ = verify_dual_arm(vn, dvt, qt, t_arg, a_arg, world, direction, task_table, use_world=True)
            wo_l.append(wo.cpu().numpy())
            wc_l.append(wc.cpu().numpy())

        if old_proxy is not None:
            # Measure legacy VisualEffect raw world output & noop-subtracted output + direction gap
            ref_in = old_proxy.inputs(vn, qt, at)
            noop_in = old_proxy.inputs(vn, qt, ah)
            neg_in = old_proxy.inputs(vn, qt, an)
            raw_noop = old_proxy.world(noop_in).float()
            raw_ref = old_proxy.world(ref_in).float()
            raw_neg = old_proxy.world(neg_in).float()
            eff_ref = raw_ref - raw_noop
            eff_neg = raw_neg - raw_noop
            old_cos_exp.append((unit(eff_ref) * ut).sum(-1).cpu().numpy())
            old_cos_hold.append((unit(raw_noop) * ut).sum(-1).cpu().numpy())  # raw MLP hold confounding!
            old_cos_neg.append((unit(eff_neg) * unit(eff_ref)).sum(-1).cpu().numpy())

            # Legacy direction score on true vs wrong task sentence embedding
            d_true = F.normalize(old_proxy.direction(torch.cat([vn, qt, old_proxy.language(task_table[t_cur])], 1)).float(), dim=1)
            d_wrg = F.normalize(old_proxy.direction(torch.cat([vn, qt, old_proxy.language(task_table[t_wrg])], 1)).float(), dim=1)
            old_obs_true.append((d_true * ut).sum(-1).cpu().numpy())
            old_obs_wrong.append((d_wrg * ut).sum(-1).cpu().numpy())

    woc, wow, wom, won, woh = map(np.concatenate, (w_obs_clean, w_obs_wrong, w_obs_mis, w_obs_neg, w_obs_hold))
    wcc, wcw, wcm, wcn, wch = map(np.concatenate, (w_c2_clean, w_c2_wrong, w_c2_mis, w_c2_neg, w_c2_hold))

    report = {
        "n_val_windows": n_val,
        "nomoswam_dual_arm": {
            "cos_v_exp": round(float(np.concatenate(cos_exp).mean()), 4),
            "cos_v_hold": round(float(np.concatenate(cos_hold).mean()), 4),
            "cos_v_neg_vs_pos_pose": round(float(np.concatenate(cos_neg_vs_pos).mean()), 4),
            "posterior_true_task": round(float(np.concatenate(p_true).mean()), 4),
            "posterior_wrong_task": round(float(np.concatenate(p_wrong).mean()), 4),
            "auroc_true_vs_wrong_task": round(auc_score(wcc, wcw), 4),
            "auroc_dir_only_vs_wrong_task": round(auc_score(woc, wow), 4),
            "auroc_dir_only_vs_action_mismatch": round(auc_score(woc, wom), 4),
            "auroc_dir_only_vs_action_reversed": round(auc_score(woc, won), 4),
            "auroc_dir_only_vs_action_hold": round(auc_score(woc, woh), 4),
            "auroc_nomoswam_vs_action_mismatch": round(auc_score(wcc, wcm), 4),
            "auroc_nomoswam_vs_action_reversed": round(auc_score(wcc, wcn), 4),
            "auroc_nomoswam_vs_action_hold": round(auc_score(wcc, wch), 4),
            "mean_weights": {
                "dir_only": {"clean": round(float(woc.mean()), 4), "wrong_task": round(float(wow.mean()), 4), "act_mismatch": round(float(wom.mean()), 4), "act_reversed": round(float(won.mean()), 4), "act_hold": round(float(woh.mean()), 4)},
                "nomoswam": {"clean": round(float(wcc.mean()), 4), "wrong_task": round(float(wcw.mean()), 4), "act_mismatch": round(float(wcm.mean()), 4), "act_reversed": round(float(wcn.mean()), 4), "act_hold": round(float(wch.mean()), 4)},
            },
        },
    }
    if old_proxy is not None:
        ot, ow = np.concatenate(old_obs_true), np.concatenate(old_obs_wrong)
        report["legacy_visual_effect"] = {
            "cos_v_exp_noop_sub": round(float(np.concatenate(old_cos_exp).mean()), 4),
            "cos_v_raw_mlp_hold": round(float(np.concatenate(old_cos_hold).mean()), 4),
            "cos_v_neg_vs_pos_noop_sub": round(float(np.concatenate(old_cos_neg).mean()), 4),
            "mean_dir_true_task": round(float(ot.mean()), 4),
            "mean_dir_wrong_task": round(float(ow.mean()), 4),
            "auroc_true_vs_wrong_task": round(auc_score(ot, ow), 4),
        }

    # 2. If real autonomous rollouts have been collected, also audit reward-free success vs failure separation!
    rollout_dir = OUT_ROOT / "rollouts_hard12_t50_74"
    if rollout_dir.is_dir():
        files = sorted(rollout_dir.glob("*.pt"))
        if files:
            task_to_id = {t: i for i, t in enumerate(ALL_TASKS)}
            w_succ_tr, w_fail_tr = [], []
            ep_succ_mean, ep_fail_mean = [], []
            for f in files:
                d = torch.load(f, map_location="cpu", weights_only=True)
                lats = d["latents"].to(device)  # (K+1, 48, 1, 24, 20)
                k_steps = len(d["q"])
                if k_steps < 1 or len(lats) < k_steps + 1:
                    continue
                vn = visual(lats[:k_steps])
                dvt = visual(lats[1 : k_steps + 1]) - vn
                qt = d["q"].to(device)
                at = d["a"].to(device)
                tk_e = torch.full((k_steps,), task_to_id[d["task"]], dtype=torch.long, device=device)
                w, _ = verify_dual_arm(vn, dvt, qt, tk_e, at, world, direction, task_table, use_world=True)
                w_np = w.cpu().numpy()
                if bool(d["success"]):
                    w_succ_tr.append(w_np)
                    ep_succ_mean.append(float(w_np.mean()))
                else:
                    w_fail_tr.append(w_np)
                    ep_fail_mean.append(float(w_np.mean()))
            if w_succ_tr and w_fail_tr:
                ws, wf = np.concatenate(w_succ_tr), np.concatenate(w_fail_tr)
                es, ef = np.asarray(ep_succ_mean), np.asarray(ep_fail_mean)
                report["real_autonomous_rollouts_reward_free_audit"] = {
                    "n_succ_eps": len(es),
                    "n_fail_eps": len(ef),
                    "n_succ_transitions": len(ws),
                    "n_fail_transitions": len(wf),
                    "mean_w_succ_transition": round(float(ws.mean()), 4),
                    "mean_w_fail_transition": round(float(wf.mean()), 4),
                    "transition_auroc": round(auc_score(ws, wf), 4),
                    "episode_mean_w_succ": round(float(es.mean()), 4),
                    "episode_mean_w_fail": round(float(ef.mean()), 4),
                    "episode_auroc": round(auc_score(es, ef), 4),
                }

    atomic(OUT_ROOT / "audit_b1.json", report)
    print("\n=== [ROBOTWIN AUDIT B1] Legacy vs Double-Deconfounded Dual-Arm NomosWAM ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: Collect 600 Leak-Free Dual-Arm Rollouts (trials 50..74 on 12 hardest tasks)
# ---------------------------------------------------------------------------

def cmd_collect(args):
    from eval_robotwin_fast import run_multi_gpu_eval

    rollout_dir = OUT_ROOT / "rollouts_hard12_t50_74"
    meta_dir = OUT_ROOT / "rollouts_hard12_t50_74_meta"
    if (meta_dir / "summary.json").is_file() and not args.overwrite:
        print(f"[RT-COLLECT] Reusing existing rollouts in {rollout_dir}", flush=True)
        return

    # Strictly trials 50..74 (DISJOINT from eval trials 0..24!)
    cases = load_archived_starts(
        OFFICIAL_RT_JOB, tasks=HARD_12_TASKS, trials=list(range(50, 50 + args.trials))
    )
    print(f"[RT-COLLECT] Collecting {len(cases)} leak-free dual-arm rollouts (trials 50..{50+args.trials-1})...", flush=True)
    summary, _ = run_multi_gpu_eval(
        cases,
        meta_dir,
        adapter_path=None,  # Released 6.02B FastWAM generates rich natural successes + failures!
        gpus=args.gpus,
        lanes_per_gpu=args.lanes,
        batch_wait_ms=5.0,
        record_rollout_dir=rollout_dir,
        verify_initial_hash=False,
        extra_seed_offset=99999,  # Extra sampling diversity
    )
    print(f"[RT-COLLECT] Done: {json.dumps(summary, indent=2)}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 4: 8-GPU DDP 6.02B LoRA Training on Uncurated Dual-Arm Pool
# ---------------------------------------------------------------------------

def cmd_train_lora_ddp(args):
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    dist.init_process_group("nccl", device_id=device)

    try:
        arm = args.arm  # naive_lora | dir_only_lora | nomoswam_lora
        arm_dir = OUT_ROOT / f"lora_{arm}"
        ckpt_file = arm_dir / "policy.pt"
        if rank == 0:
            arm_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        if ckpt_file.is_file() and not args.overwrite:
            if rank == 0:
                print(f"[RT-LORA] {ckpt_file} already exists, skipping.", flush=True)
            return

        doc = load_manifest("robotwin", 100)
        task_to_id = {t: i for i, t in enumerate(ALL_TASKS)}
        v_ckpt = torch.load(OUT_ROOT / "dual_arm_verifier.pt", map_location="cpu", weights_only=True)
        verifier_world = DualArmControlAffineVisualWorld(FEATURES, hidden=768, rank=64, bins=6).to(device).eval().requires_grad_(False)
        verifier_world.load_state_dict(v_ckpt["world"])
        verifier_dir = DualArmContrastiveDirection(FEATURES, hidden=768).to(device).eval().requires_grad_(False)
        verifier_dir.load_state_dict(v_ckpt["direction"])
        task_table = v_ckpt["task_table"].to(device)

        # 1. Small clean anchor demos (8 demos/task on the 12 hard tasks = 96 eps, sharded across 8 GPUs)
        by_task = defaultdict(list)
        for ep in doc["train"]:
            if ep["task"] in HARD_12_TASKS:
                by_task[ep["task"]].append(ep)
        anchor_eps = [ep for t in HARD_12_TASKS for ep in by_task[t][:8]]
        # Clean pool demos (24 demos/task = 288 eps, disjoint from anchor!)
        clean_pool_eps = [ep for t in HARD_12_TASKS for ep in by_task[t][8:32]]

        anchor_shard = anchor_eps[rank::world_size]
        clean_shard = clean_pool_eps[rank::world_size]
        anchor_data = load_pooled_windows(doc, anchor_shard, max_per_ep=16, keep_full_latent=True)
        clean_data = load_pooled_windows(doc, clean_shard, max_per_ep=12, keep_full_latent=True)

        # 2. Load real autonomous rollouts from trials 50..74 (sharded across 8 GPUs!)
        # Separate into failed-only buffer for controlled 50% clean / 25% real-fail / 25% wrong-or-corrupt mixture
        # (NEVER passing success/kind labels to the model or verifier!)
        rollout_files = sorted((OUT_ROOT / "rollouts_hard12_t50_74").glob("*.pt"))
        r_shard = rollout_files[rank::world_size]
        fail_z, fail_vn, fail_dv, fail_q, fail_a, fail_val, fail_tk, fail_insts = [], [], [], [], [], [], [], []
        succ_z, succ_vn, succ_dv, succ_q, succ_a, succ_val, succ_tk, succ_insts = [], [], [], [], [], [], [], []
        for f in r_shard:
            d = torch.load(f, map_location="cpu", weights_only=True)
            k_s = len(d["q"])
            if k_s < 1 or len(d["latents"]) < k_s + 1:
                continue
            zn = d["latents"][:k_s]
            vn = visual(zn)
            dvt = visual(d["latents"][1 : k_s + 1]) - vn
            qt = d["q"].float()
            at = d["a"].float()
            vl = d["valid"].bool()
            tk_e = torch.full((k_s,), task_to_id[d["task"]], dtype=torch.long)
            insts = [d["instruction"]] * k_s
            if bool(d["success"]):
                succ_z.append(zn); succ_vn.append(vn); succ_dv.append(dvt); succ_q.append(qt)
                succ_a.append(at); succ_val.append(vl); succ_tk.append(tk_e); succ_insts.extend(insts)
            else:
                fail_z.append(zn); fail_vn.append(vn); fail_dv.append(dvt); fail_q.append(qt)
                fail_a.append(at); fail_val.append(vl); fail_tk.append(tk_e); fail_insts.extend(insts)

        def pack_rollouts(zl, vnl, dvl, ql, al, vall, tkl, instl):
            uniq = sorted(set(instl))
            u_map = {s: i for i, s in enumerate(uniq)}
            return {
                "z_now": torch.cat(zl, dim=0),
                "v_now": torch.cat(vnl, dim=0),
                "dv": torch.cat(dvl, dim=0),
                "q": torch.cat(ql, dim=0),
                "a": torch.cat(al, dim=0),
                "valid": torch.cat(vall, dim=0),
                "task": torch.cat(tkl, dim=0),
                "ctx_table": torch.stack([context("robotwin", PROMPT.format(task=s)) for s in uniq], dim=0),
                "ctx_idx": torch.tensor([u_map[s] for s in instl], dtype=torch.long),
            }

        # Guarantee non-empty failed shard even on lucky rank splits
        if not fail_z:
            for f in rollout_files:
                d = torch.load(f, map_location="cpu", weights_only=True)
                if not bool(d["success"]) and len(d["q"]) >= 1 and len(d["latents"]) >= len(d["q"]) + 1:
                    k_s = len(d["q"])
                    zn = d["latents"][:k_s]
                    vn = visual(zn)
                    fail_z.append(zn); fail_vn.append(vn); fail_dv.append(visual(d["latents"][1:k_s+1]) - vn)
                    fail_q.append(d["q"].float()); fail_a.append(d["a"].float()); fail_val.append(d["valid"].bool())
                    fail_tk.append(torch.full((k_s,), task_to_id[d["task"]], dtype=torch.long))
                    fail_insts.extend([d["instruction"]] * k_s)
                    if len(fail_z) >= 8:
                        break
        fail_data = pack_rollouts(fail_z, fail_vn, fail_dv, fail_q, fail_a, fail_val, fail_tk, fail_insts)
        succ_data = pack_rollouts(succ_z, succ_vn, succ_dv, succ_q, succ_a, succ_val, succ_tk, succ_insts)
        print(
            f"[RT-LORA GPU {rank}] anchor={len(anchor_data['q'])} clean_demo={len(clean_data['q'])} "
            f"rollout_succ={len(succ_data['q'])} rollout_fail={len(fail_data['q'])}",
            flush=True,
        )

        # Load frozen 6.02B FastWAM + fresh rank-16/12-layer LoRA adapter
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        net = backbone(device)
        lora_cfg = {"layers": 12, "rank": 16, "release": SHA[WEIGHTS]}
        adapter = adapt(net, lora_cfg).to(device)
        ema_adapter = copy.deepcopy(adapter).requires_grad_(False).eval()
        reducer = GradientMean(adapter)
        opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.99), fused=True)

        scheduler = net.train_action_scheduler
        steps = args.steps
        # Per-GPU microbatch: 2 anchor + 6 uncurated (3 clean [demo+succ rollout] + 1 real fail + 1 wrong-task + 1 action-corrupt)
        # Global batch across 8 GPUs = 64 (16 anchor + 48 uncurated)
        b_anc = 2
        b_u_clean = 3
        b_u_fail = 1
        b_u_wrong = 1
        b_u_actcor = 1
        rng = np.random.default_rng(args.seed + 100 * rank)

        def fetch_sub(buf, idxs):
            ix = torch.as_tensor(idxs, dtype=torch.long)
            return (
                buf["z_now"][ix].to(device, non_blocking=True),
                buf["v_now"][ix].to(device, non_blocking=True),
                buf["dv"][ix].to(device, non_blocking=True),
                buf["q"][ix].to(device, non_blocking=True),
                buf["a"][ix].to(device, non_blocking=True),
                buf["valid"][ix].to(device, non_blocking=True),
                buf["task"][ix].to(device, non_blocking=True),
                buf["ctx_table"][buf["ctx_idx"][ix]].to(device, dtype=DTYPE, non_blocking=True),
            )

        dist.barrier()
        t0 = time.monotonic()
        running = torch.zeros(8, device=device)  # anc_fm, u_fm, w_clean, w_fail, w_wrong, w_actcor, gnorm, n_steps
        history = []
        log_every = 100

        for step in range(1, steps + 1):
            mult = min(step / 100.0, 1.0) * (0.55 + 0.45 * math.cos(math.pi * step / steps))
            opt.param_groups[0]["lr"] = args.lr * mult
            torch.cuda.manual_seed(args.seed + step * world_size + rank)

            # Sample anchor
            ia = rng.integers(0, len(anchor_data["q"]), size=b_anc)
            az, _, _, aq, aa, aval, _, actx = fetch_sub(anchor_data, ia)

            # Sample uncurated pool (50% clean [half demo, half succ rollout], 16.7% real fail, 16.7% wrong-task, 16.7% action-corrupt)
            ic_d = rng.integers(0, len(clean_data["q"]), size=2)
            ic_r = rng.integers(0, len(succ_data["q"]), size=1)
            c1 = fetch_sub(clean_data, ic_d)
            c2 = fetch_sub(succ_data, ic_r)

            if_ix = rng.integers(0, len(fail_data["q"]), size=b_u_fail)
            cf = fetch_sub(fail_data, if_ix)

            # Wrong-task clip: take clean transition, pair with a DIFFERENT hard-12 task's instruction/id
            iw_ix = rng.integers(0, len(clean_data["q"]), size=b_u_wrong)
            cw = list(fetch_sub(clean_data, iw_ix))
            alt_ix = rng.integers(0, len(clean_data["q"]), size=b_u_wrong)
            while clean_data["task"][alt_ix[0]] == clean_data["task"][iw_ix[0]]:
                alt_ix = rng.integers(0, len(clean_data["q"]), size=b_u_wrong)
            cw[6] = clean_data["task"][alt_ix].to(device)
            cw[7] = clean_data["ctx_table"][clean_data["ctx_idx"][alt_ix]].to(device, dtype=DTYPE)
            cw = tuple(cw)

            # Action-corrupted clip: visually valid transition for true task, paired with reversed/mismatched dual-arm action!
            ik_ix = rng.integers(0, len(clean_data["q"]), size=b_u_actcor)
            ck = list(fetch_sub(clean_data, ik_ix))
            if step % 2 == 0:
                # Reversed dual-arm joint velocities around hold
                hold_q = (ck[3] * verifier_world.scale + verifier_world.offset)[:, None, :]
                ck[4] = hold_q + (hold_q - ck[4])
            else:
                # Mismatched action from another task
                m_ix = rng.integers(0, len(clean_data["q"]), size=b_u_actcor)
                ck[4] = clean_data["a"][m_ix].to(device)
            ck = tuple(ck)

            parts = [c1, c2, cf, cw, ck]
            uz = torch.cat([p[0] for p in parts], dim=0)
            uvn = torch.cat([p[1] for p in parts], dim=0)
            udv = torch.cat([p[2] for p in parts], dim=0)
            uq = torch.cat([p[3] for p in parts], dim=0)
            ua = torch.cat([p[4] for p in parts], dim=0)
            uval = torch.cat([p[5] for p in parts], dim=0)
            utk = torch.cat([p[6] for p in parts], dim=0)
            uctx = torch.cat([p[7] for p in parts], dim=0)
            # Hidden audit kinds ONLY (never seen by model or verifier!): 0=clean, 1=fail, 2=wrong, 3=act_corrupt
            kinds = torch.tensor([0, 0, 0, 1, 2, 3], device=device)

            with torch.no_grad():
                if arm == "naive_lora":
                    weights = torch.ones(len(uq), device=device)
                elif arm == "dir_only_lora":
                    weights, _ = verify_dual_arm(
                        uvn, udv, uq, utk, ua, verifier_world, verifier_dir, task_table, use_world=False
                    )
                elif arm == "nomoswam_strict_lora":
                    weights, _ = verify_dual_arm(
                        uvn,
                        udv,
                        uq,
                        utk,
                        ua,
                        verifier_world,
                        verifier_dir,
                        task_table,
                        cos_thresh=0.35,
                        cyc_thresh=0.45,
                        use_world=True,
                    )
                    # Hard-gate low-confidence outliers (< 0.15 -> 0) to prevent residual reversed-action leakage
                    weights = torch.where(weights >= 0.15, weights, torch.zeros_like(weights))
                else:
                    weights, _ = verify_dual_arm(
                        uvn, udv, uq, utk, ua, verifier_world, verifier_dir, task_table, use_world=True
                    )

            # Combined batched prefill + flow-matching loss on [anchor ; uncurated]
            all_z = torch.cat([az, uz], dim=0)
            all_q = torch.cat([aq, uq], dim=0).to(DTYPE)
            all_ctx = torch.cat([actx, uctx], dim=0)
            all_a = torch.cat([aa, ua], dim=0)
            all_val = torch.cat([aval, uval], dim=0)

            adapter.zero_grad(set_to_none=True)
            cache = prefill(net, all_z, all_q, all_ctx)
            t_fm = scheduler.sample_training_t(len(all_q), device, torch.float32)
            noise = torch.randn_like(all_a)
            x_t = scheduler.add_noise(all_a, noise, t_fm)
            v_pred = velocity(net, cache, x_t.to(DTYPE), t_fm.to(DTYPE)).float()
            err = (v_pred - (noise - all_a)).square().mean(2)  # (B, 32)
            per_sample = (err * all_val).sum(1) / all_val.sum(1).clamp_min(1) * scheduler.training_weight(t_fm)

            anc_fm = per_sample[:b_anc].mean()
            u_fm = (per_sample[b_anc:] * weights).mean()
            # Keep anchor & uncurated balanced (u_weight=1.0 unnormalized; bad samples get w ~ 0!)
            loss = anc_fm + args.u_weight * u_fm
            loss.backward()
            reducer()
            gnorm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, foreach=True)
            opt.step()
            smooth(ema_adapter, adapter, step, 0.99)

            running[0] += anc_fm.detach()
            running[1] += u_fm.detach()
            running[2] += weights[kinds == 0].mean()
            running[3] += weights[kinds == 1].mean()
            running[4] += weights[kinds == 2].mean()
            running[5] += weights[kinds == 3].mean()
            running[6] += gnorm.detach()
            running[7] += 1.0

            if step % log_every == 0 or step == steps:
                dist.all_reduce(running)
                if rank == 0:
                    d_cnt = running[7].item()
                    rec = {
                        "step": step,
                        "anc_fm": round(running[0].item() / d_cnt, 4),
                        "u_fm": round(running[1].item() / d_cnt, 4),
                        "w_clean": round(running[2].item() / d_cnt, 4),
                        "w_fail": round(running[3].item() / d_cnt, 4),
                        "w_wrong": round(running[4].item() / d_cnt, 4),
                        "w_actcor": round(running[5].item() / d_cnt, 4),
                        "grad_norm": round(running[6].item() / d_cnt, 4),
                        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
                    }
                    history.append(rec)
                    print(
                        f"[RT-LORA {arm} step {step:4d}/{steps}] anc={rec['anc_fm']:.4f} u={rec['u_fm']:.4f} "
                        f"w_cln/fail/wrg/act={rec['w_clean']:.3f}/{rec['w_fail']:.3f}/{rec['w_wrong']:.3f}/{rec['w_actcor']:.3f} "
                        f"gn={rec['grad_norm']:.3f} ({rec['elapsed_min']:.1f}m)",
                        flush=True,
                    )
                running.zero_()

        if rank == 0:
            tmp = ckpt_file.with_suffix(".tmp")
            torch.save({k: v.cpu() for k, v in ema_adapter.state_dict().items()}, tmp)
            tmp.replace(ckpt_file)
            atomic(
                arm_dir / "train_summary.json",
                {
                    "arm": arm,
                    "steps": steps,
                    "lr": args.lr,
                    "u_weight": args.u_weight,
                    "seed": args.seed,
                    "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
                    "history": history,
                },
            )
            print(f"[RT-LORA] Finished {arm} -> {ckpt_file} in {(time.monotonic()-t0)/60.0:.2f} min", flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Subcommand 5: Fast 8-GPU Evaluation of ALL 4 Arms + Paired Bootstrap Report
# ---------------------------------------------------------------------------

def cmd_eval_all(args):
    from eval_robotwin_fast import run_multi_gpu_eval

    # Locked official starts: 12 hardest tasks x 2 suites x 25 trials (0..24) = 600 paired episodes!
    cases = load_archived_starts(
        OFFICIAL_RT_JOB, tasks=HARD_12_TASKS, trials=list(range(0, args.trials))
    )
    print(f"[RT-EVAL] Evaluating 4 arms on {len(cases)} locked official RoboTwin starts (trials 0..{args.trials-1})", flush=True)

    arms = [
        ("release_base", None),
        ("naive_lora", OUT_ROOT / "lora_naive_lora" / "policy.pt"),
        ("dir_only_lora", OUT_ROOT / "lora_dir_only_lora" / "policy.pt"),
        ("nomoswam_lora", OUT_ROOT / "lora_nomoswam_lora" / "policy.pt"),
        ("nomoswam_strict_lora", OUT_ROOT / "lora_nomoswam_strict_lora" / "policy.pt"),
    ]
    eval_root = OUT_ROOT / f"eval_hard12_n{len(cases)}"
    arm_summaries = {}
    arm_rows = {}
    for name, ckpt in arms:
        if ckpt is not None and not ckpt.is_file():
            print(f"[RT-EVAL] Skipping missing {name}: {ckpt}", flush=True)
            continue
        out_dir = eval_root / name
        summary, rows = run_multi_gpu_eval(
            cases,
            out_dir,
            adapter_path=ckpt,
            gpus=args.gpus,
            lanes_per_gpu=args.lanes,
            batch_wait_ms=5.0,
            verify_initial_hash=True,
        )
        arm_summaries[name] = summary
        arm_rows[name] = rows
        print(f"[RT-EVAL] {name:16s}: {summary['rate_pct']:6.2f}% ({summary['success']}/{summary['n']}) {summary['suites']} [{summary['elapsed_s']}s, {summary['eps_per_min']} eps/m]", flush=True)

    # Compute exact paired task-cluster bootstrap contrasts across the 12 tasks
    task_list = list(HARD_12_TASKS)
    def to_task_matrix(rows):
        # (12 tasks, 2*trials episodes per task)
        by_t = {t: [] for t in task_list}
        for r in sorted(rows, key=lambda x: (x["task"], x["suite"], x["trial"])):
            by_t[r["task"]].append(bool(r["success"]))
        return np.asarray([by_t[t] for t in task_list], dtype=bool)

    mats = {k: to_task_matrix(v) for k, v in arm_rows.items()}
    rng = np.random.default_rng(2026)
    draws = rng.multinomial(len(task_list), np.ones(len(task_list)) / len(task_list), size=10000)

    def paired_boot(a, b):
        wins = int((a & ~b).sum())
        losses = int((~a & b).sum())
        t_diff = a.mean(axis=1) - b.mean(axis=1)
        boot = (draws @ t_diff) / len(task_list)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return {
            "diff_pp": round(100.0 * float(t_diff.mean()), 2),
            "task_ci95_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
            "wins": wins,
            "losses": losses,
            "net": wins - losses,
        }

    contrasts = {}
    for ours in ("nomoswam_lora", "nomoswam_strict_lora"):
        if ours in mats:
            for other in ("naive_lora", "dir_only_lora", "release_base"):
                if other in mats:
                    contrasts[f"{ours}_vs_{other}"] = paired_boot(mats[ours], mats[other])
    if "dir_only_lora" in mats and "naive_lora" in mats:
        contrasts["dir_only_vs_naive"] = paired_boot(mats["dir_only_lora"], mats["naive_lora"])

    # Per-task breakdown
    per_task = {}
    for i, t in enumerate(task_list):
        per_task[t] = {k: round(100.0 * float(m[i].mean()), 1) for k, m in mats.items()}

    report = {
        "n_episodes_per_arm": len(cases),
        "tasks": task_list,
        "arms": arm_summaries,
        "contrasts": contrasts,
        "per_task_pct": per_task,
    }
    atomic(OUT_ROOT / "closed_loop_b2_summary.json", report)
    print("\n=== [ROBOTWIN CLOSED-LOOP B2 SUMMARY] ===", flush=True)
    print(json.dumps(contrasts, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("train-verifier")
    p1.add_argument("--seed", type=int, default=42)
    p1.add_argument("--eps-per-task", type=int, default=50)
    p1.add_argument("--steps", type=int, default=10000)
    p1.add_argument("--batch", type=int, default=256)
    p1.add_argument("--overwrite", action="store_true")

    p2 = sub.add_parser("audit")

    p3 = sub.add_parser("collect")
    p3.add_argument("--trials", type=int, default=25)
    p3.add_argument("--gpus", type=int, default=8)
    p3.add_argument("--lanes", type=int, default=6)
    p3.add_argument("--overwrite", action="store_true")

    p4 = sub.add_parser("train-lora")
    p4.add_argument("--arm", choices=("naive_lora", "dir_only_lora", "nomoswam_lora", "nomoswam_strict_lora"), required=True)
    p4.add_argument("--seed", type=int, default=42)
    p4.add_argument("--steps", type=int, default=800)
    p4.add_argument("--lr", type=float, default=3e-5)
    p4.add_argument("--u-weight", type=float, default=1.0)
    p4.add_argument("--overwrite", action="store_true")

    p5 = sub.add_parser("eval-all")
    p5.add_argument("--trials", type=int, default=25)
    p5.add_argument("--gpus", type=int, default=8)
    p5.add_argument("--lanes", type=int, default=6)

    args = parser.parse_args()
    if args.cmd == "train-verifier":
        cmd_train_verifier(args)
    elif args.cmd == "audit":
        cmd_audit(args)
    elif args.cmd == "collect":
        cmd_collect(args)
    elif args.cmd == "train-lora":
        cmd_train_lora_ddp(args)
    elif args.cmd == "eval-all":
        cmd_eval_all(args)


if __name__ == "__main__":
    main()
