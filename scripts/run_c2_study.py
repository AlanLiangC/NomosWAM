"""Full 3-seed paired validation study for NomosWAM-C2 (Double-Deconfounded Semantic Alignment).

Pre-registered protocol (mirrors configs/experiment/libero_ablation.yaml):
- Training seeds: [42, 73, 137] (each seed trains its own independent GenerativeIDM on 10% labeled data)
- 6 conditions x 3 seeds = 18 independently trained models (12,000 steps, batch 128):
    1. bc_10pct        - Pure 10% labeled BC baseline (131 demos = 2-4 per task)
    2. clean_gen_idm   - Clean 90% action-free videos: Gen-IDM + VPA (no verifier)
    3. clean_c2        - OURS (NomosWAM-C2) on clean 90% action-free videos
    4. uncur_gen_idm   - 50% uncurated videos (50% clean / 25% real failed / 25% wrong-task): Naive Gen-IDM + VPA
    5. uncur_dir_only  - 50% uncurated videos: Contrastive Direction filter only (ablates Control-Affine WAM)
    6. uncur_c2        - OURS (NomosWAM-C2) on 50% uncurated videos (Contrastive D + Control-Affine WAM)
- Evaluation: ALL 40 LIBERO tasks x 25 official trials = 1,000 paired official episodes per model
  (3,000 paired episodes per condition, 18,000 total official LIBERO episodes).
- Resumable: completed IDMs, models, and rollout JSONs are automatically preserved and skipped.
"""

import argparse
import copy
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Lock

import numpy as np
import pyarrow.parquet as pq

from nomoswam.config import EVAL, RUNS, atomic, read
from nomoswam.data.manifest import file_of, load_manifest, task_labels
from nomoswam.data.samples import normalize
from nomoswam.orchestration import store
from nomoswam.semantic.data import TASKS
from nomoswam.semantic.frames import HORIZON, path as frame_path, render, root as frame_root, shape as frame_shape

S2_ROLLOUTS = RUNS / "reports" / "icml-explore" / "screen2-libero10pct" / "autonomous_rollouts_400"
STUDY_DIR = RUNS / "reports" / "libero-c2-study"
SEEDS = (42, 73, 137)
CONDITIONS = (
    {"cond": "bc_10pct", "dirty_frac": 0.0, "mode": "bc", "M": 0, "u_w": 0.0},
    {"cond": "clean_gen_idm", "dirty_frac": 0.0, "mode": "idm_naive", "M": 1, "u_w": 0.6},
    {"cond": "clean_c2", "dirty_frac": 0.0, "mode": "c2", "M": 4, "u_w": 0.8},
    {"cond": "uncur_gen_idm", "dirty_frac": 0.50, "mode": "idm_naive", "M": 1, "u_w": 0.6},
    {"cond": "uncur_dir_only", "dirty_frac": 0.50, "mode": "dir_only", "M": 1, "u_w": 1.0},
    {"cond": "uncur_c2", "dirty_frac": 0.50, "mode": "c2", "M": 4, "u_w": 1.0},
)

_SHARED = {}


def preload_host_dataset(doc100, stats, episodes, *, labeled: bool):
    folder = frame_root(doc100)
    total = sum(ep["length"] for ep in episodes)
    rgb = np.empty((total, 2, 224, 224, 3), dtype=np.uint8)
    q_all = np.empty((total, 8), dtype=np.float32)
    a_all = np.empty((total, 7), dtype=np.float32) if labeled else None

    offsets, cur = [], 0
    for ep in episodes:
        offsets.append(cur)
        cur += ep["length"]

    cols = ["observation.state", "action", "frame_index"] if labeled else ["observation.state", "frame_index"]

    def load_one(item):
        ep, off = item
        n = ep["length"]
        rgb[off : off + n] = np.fromfile(frame_path(folder, ep), np.uint8).reshape(frame_shape(ep))
        tbl = pq.read_table(file_of(ep), columns=cols, use_threads=False)
        q_all[off : off + n] = normalize(
            np.asarray(tbl["observation.state"].to_pylist(), np.float32), stats["state"], "libero"
        )
        if labeled:
            a_all[off : off + n] = normalize(
                np.asarray(tbl["action"].to_pylist(), np.float32), stats["action"], "libero"
            )

    t0 = time.monotonic()
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(load_one, zip(episodes, offsets)))

    starts, stops, tasks = [], [], []
    for ep, off in zip(episodes, offsets):
        n = ep["length"]
        c = n - HORIZON
        starts.append(np.arange(off, off + c, dtype=np.int32))
        stops.append(np.full(c, off + n, dtype=np.int32))
        tasks.append(np.full(c, TASKS.index(ep["task"]), dtype=np.int64))

    print(
        f"Preloaded {'labeled' if labeled else 'unlabeled'}: {len(episodes)} eps, "
        f"{total} frames ({rgb.nbytes / 2**30:.2f} GiB RAM) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "rgb": rgb,
        "q": q_all,
        "a": a_all,
        "start": np.concatenate(starts),
        "stop": np.concatenate(stops),
        "task": np.concatenate(tasks),
    }


def load_failed_rollout_clips(rollouts_dir: Path):
    files = sorted(rollouts_dir.glob("*.npz"))
    rgb_now, rgb_fut, q_now, tasks = [], [], [], []
    n_fail_ep = 0
    for f in files:
        with np.load(f) as d:
            if bool(d["success"]):
                continue
            rgb, q = d["rgb"], d["q"]
            T = len(rgb) - 1
            if T < 1:
                continue
            n_fail_ep += 1
            rgb_now.append(rgb[:T])
            rgb_fut.append(rgb[1 : T + 1])
            q_now.append(q[:T])
            tasks.append(np.full(T, int(d["task"]), dtype=np.int64))
    out = {
        "rgb_now": np.concatenate(rgb_now),
        "rgb_fut": np.concatenate(rgb_fut),
        "q_now": np.concatenate(q_now),
        "task": np.concatenate(tasks),
    }
    print(f"Loaded {n_fail_ep} failed rollouts ({len(out['task'])} action-free failure clips)", flush=True)
    return out


def train_seed_idm_worker(gpu_id, seed, save_path_str, idm_steps=6000):
    save_path = Path(save_path_str)
    if save_path.is_file():
        print(f"[IDM seed={seed}] reusing existing {save_path}", flush=True)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    import torch
    from nomoswam.semantic.c2 import GenerativeIDM
    from nomoswam.semantic.effect_train import smooth

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")

    L = _SHARED["labeled"]
    l_rgb = torch.from_numpy(L["rgb"]).to(device)
    l_q = torch.from_numpy(L["q"]).to(device)
    l_a = torch.from_numpy(L["a"]).to(device)
    l_start = torch.from_numpy(L["start"]).to(device)
    offsets = torch.arange(HORIZON, device=device)
    n_l = len(l_start)

    net = GenerativeIDM(pretrained=True, proprio=4.0).to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    vis, oth = [], []
    for nm, p in net.named_parameters():
        (vis if "backbone" in nm else oth).append(p)
    opt = torch.optim.AdamW(
        [{"params": vis, "lr": 3e-5}, {"params": oth, "lr": 3e-4}],
        weight_decay=0.01, betas=(0.9, 0.99), fused=True,
    )
    t0 = time.monotonic()
    for step in range(1, idm_steps + 1):
        mult = min(step / 400, 1.0) * (0.6 + 0.4 * math.cos(math.pi * step / idm_steps))
        opt.param_groups[0]["lr"] = 3e-5 * mult
        opt.param_groups[1]["lr"] = 3e-4 * mult
        idx = torch.randint(0, n_l, (128,), device=device)
        s = l_start[idx]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net.loss(l_rgb[s], l_q[s], l_rgb[s + HORIZON], l_a[s[:, None] + offsets])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        smooth(ema, net, step, 0.99)
        if step % 2000 == 0 or step == idm_steps:
            print(f"[IDM seed={seed}] step {step}/{idm_steps} loss={loss.item():.5f} ({time.monotonic()-t0:.1f}s)", flush=True)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": ema.state_dict(), "seed": seed, "steps": idm_steps}, save_path.with_suffix(".tmp"))
    save_path.with_suffix(".tmp").replace(save_path)


def gpu_queue_worker(gpu_id, assigned_jobs, steps, eval_trials, study_dir_str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    study_dir = Path(study_dir_str)
    log_path = study_dir / f"worker_gpu{gpu_id}.log"
    log_f = log_path.open("a", buffering=1)
    os.dup2(log_f.fileno(), 1)
    os.dup2(log_f.fileno(), 2)

    import torch
    import torch.nn.functional as F

    from nomoswam.evaluation.client import Simulator
    from nomoswam.evaluation.worker import checked_reset
    from nomoswam.semantic.c2 import (
        ContrastiveDirection,
        ControlAffineVisualWorld,
        GenerativeIDM,
        verify_proposals,
    )
    from nomoswam.semantic.data import text_table
    from nomoswam.semantic.effect import EffectPolicy, unit
    from nomoswam.semantic.effect_train import smooth
    from nomoswam.semantic.feedback import commands
    from nomoswam.semantic.model import supervision_times

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")

    doc10 = load_manifest("libero", 10)
    stats = doc10["stats"]
    table = text_table(device)
    labels = task_labels("libero")
    suite_idx = torch.tensor([[s * 10 + j for j in range(10)] for s in range(4) for _ in range(10)], device=device)

    L = _SHARED["labeled"]
    l_rgb = torch.from_numpy(L["rgb"]).to(device)
    l_q = torch.from_numpy(L["q"]).to(device)
    l_a = torch.from_numpy(L["a"]).to(device)
    l_start = torch.from_numpy(L["start"]).to(device)
    l_stop = torch.from_numpy(L["stop"]).to(device)
    l_task = torch.from_numpy(L["task"]).to(device)
    offsets = torch.arange(HORIZON, device=device)
    ends = torch.tensor([0, HORIZON], device=device)
    n_l = len(l_start)

    U = _SHARED["unlabeled"]
    F_clips = _SHARED["failed"]
    n_u = len(U["start"])
    n_f = len(F_clips["task"])

    suite_tasks = {}
    for tid, tname in enumerate(TASKS):
        suite_tasks.setdefault(tname.split("/")[0], []).append(tid)
    alt_tasks = {tid: [x for x in tids if x != tid] for tids in suite_tasks.values() for tid in tids}

    def sample_labeled(idx):
        s = l_start[idx, None]
        e = s + ends
        ns = s + HORIZON + offsets
        st = l_stop[idx, None]
        return {
            "rgb": l_rgb[e],
            "q": l_q[e],
            "a": l_a[s + offsets],
            "next_a": l_a[torch.minimum(ns, st - 1)],
            "next_mask": ns < st,
            "task": l_task[idx],
        }

    for job in assigned_jobs:

        cond = job["cond"]
        seed = job["seed"]
        tag = f"{cond}-seed{seed}"
        folder = study_dir / tag
        folder.mkdir(parents=True, exist_ok=True)
        cfg = dict(job, steps=steps, batch=128, eval_trials=eval_trials)
        print(f"\n=== [GPU {gpu_id}] Starting {tag} ===", flush=True)

        if not (folder / "train.json").is_file():
            t0 = time.monotonic()
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            need_u = cfg["mode"] != "bc"

            def sample_unlabeled(rng_np, bsz):
                df = cfg["dirty_frac"]
                if df == 0.0:
                    ix = rng_np.integers(0, n_u, size=bsz)
                    s = U["start"][ix]
                    rgb_pair = np.stack([U["rgb"][s], U["rgb"][s + HORIZON]], axis=1)
                    q0 = U["q"][s]
                    tasks = U["task"][ix]
                    kinds = np.zeros(bsz, dtype=np.int8)
                else:
                    n_clean = int(round(bsz * (1.0 - df)))
                    n_fail = (bsz - n_clean) // 2
                    n_wrong = bsz - n_clean - n_fail

                    ix_c = rng_np.integers(0, n_u, size=n_clean)
                    sc = U["start"][ix_c]
                    rgb_c = np.stack([U["rgb"][sc], U["rgb"][sc + HORIZON]], axis=1)
                    q_c = U["q"][sc]
                    t_c = U["task"][ix_c]

                    ix_f = rng_np.integers(0, n_f, size=n_fail)
                    rgb_f = np.stack([F_clips["rgb_now"][ix_f], F_clips["rgb_fut"][ix_f]], axis=1)
                    q_f = F_clips["q_now"][ix_f]
                    t_f = F_clips["task"][ix_f]

                    ix_w = rng_np.integers(0, n_u, size=n_wrong)
                    sw = U["start"][ix_w]
                    rgb_w = np.stack([U["rgb"][sw], U["rgb"][sw + HORIZON]], axis=1)
                    q_w = U["q"][sw]
                    orig_tw = U["task"][ix_w]
                    t_w = np.array(
                        [alt_tasks[int(t)][rng_np.integers(0, len(alt_tasks[int(t)]))] for t in orig_tw],
                        dtype=np.int64,
                    )
                    rgb_pair = np.concatenate([rgb_c, rgb_f, rgb_w], axis=0)
                    q0 = np.concatenate([q_c, q_f, q_w], axis=0)
                    tasks = np.concatenate([t_c, t_f, t_w], axis=0)
                    kinds = np.concatenate(
                        [np.zeros(n_clean, np.int8), np.ones(n_fail, np.int8), np.full(n_wrong, 2, np.int8)]
                    )
                return {
                    "rgb": torch.from_numpy(rgb_pair).to(device, non_blocking=True),
                    "q": torch.from_numpy(np.stack([q0, q0], axis=1)).to(device, non_blocking=True),
                    "task": torch.from_numpy(tasks).to(device, non_blocking=True),
                    "kind": torch.from_numpy(kinds).to(device, non_blocking=True),
                }

            idm = None
            if need_u:
                idm = GenerativeIDM(pretrained=False, proprio=4.0).to(device, memory_format=torch.channels_last).eval()
                idm_ckpt = torch.load(study_dir / f"gen_idm_seed{seed}.pt", map_location=device, weights_only=True)
                idm.load_state_dict(idm_ckpt["state_dict"])
                idm.requires_grad_(False)

            policy = EffectPolicy(pretrained=True, endpoint=True, proprio=4.0).to(device, memory_format=torch.channels_last)
            policy.language.center.copy_(table.mean(0))

            direction = ContrastiveDirection(520, 512).to(device) if need_u else None
            if direction is not None:
                direction.language.center.copy_(table.mean(0))
            world = ControlAffineVisualWorld(520, 512).to(device) if cfg["mode"] == "c2" else None

            ema_policy = copy.deepcopy(policy).requires_grad_(False).eval()
            ema_world = copy.deepcopy(world).requires_grad_(False).eval() if world is not None else None
            ema_dir = copy.deepcopy(direction).requires_grad_(False).eval() if direction is not None else None

            vis_params, other_params = [], []
            for nm, p in policy.named_parameters():
                (vis_params if nm.startswith("backbone.") else other_params).append(p)
            if world is not None:
                other_params.extend(world.parameters())
            if direction is not None:
                other_params.extend(direction.parameters())
            all_params = vis_params + other_params

            opt = torch.optim.AdamW(
                [{"params": vis_params, "lr": 3e-5}, {"params": other_params, "lr": 3e-4}],
                weight_decay=0.01, betas=(0.9, 0.99), fused=True,
            )

            rng = np.random.default_rng(seed)
            pool_exec = ThreadPoolExecutor(max_workers=2) if need_u else None
            if need_u:
                u_fut = pool_exec.submit(sample_unlabeled, rng, cfg["batch"])

            warmup_u = 1500
            tau_c = 0.10
            history = []
            running = {"act": 0.0, "u_loss": 0.0, "world": 0.0, "dir": 0.0, "wc": 0.0, "wf": 0.0, "ww": 0.0}
            log_every = 2000
            t_log = time.monotonic()

            for step in range(1, steps + 1):
                mult = min(step / 500, 1.0) * (0.6 + 0.4 * math.cos(math.pi * step / steps))
                opt.param_groups[0]["lr"] = 3e-5 * mult
                opt.param_groups[1]["lr"] = 3e-4 * mult

                lb = sample_labeled(torch.randint(0, n_l, (cfg["batch"],), device=device))
                if need_u:
                    ub = u_fut.result()
                    if step < steps:
                        u_fut = pool_exec.submit(sample_unlabeled, rng, cfg["batch"])

                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zl = policy.encode(lb["rgb"].flatten(0, 1), lb["q"].flatten(0, 1))
                    l_now, l_fut_z = zl[::2], zl[1::2]
                    l_txt = table[lb["task"]]
                    l_lang = policy.language(l_txt)
                    l_cond = torch.cat([l_now, l_lang], dim=-1)
                    l_after = torch.cat([l_fut_z, l_lang], dim=-1)
                    act_loss = 0.5 * (
                        policy.imitation(l_cond, lb["a"])
                        + policy.imitation(l_after, lb["next_a"], lb["next_mask"])
                    )
                    loss = act_loss
                    w_val = d_val = u_val = wc_val = wf_val = ww_val = 0.0

                    if need_u:
                        with torch.no_grad():
                            zl_e = ema_policy.encode(lb["rgb"].flatten(0, 1), lb["q"].flatten(0, 1))
                            l_now_e, dv_l = zl_e[::2], (zl_e[1::2, :512] - zl_e[::2, :512]).float()
                            zu_e = ema_policy.encode(ub["rgb"].flatten(0, 1), ub["q"].flatten(0, 1))
                            u_now_e, dv_u = zu_e[::2], (zu_e[1::2, :512] - zu_e[::2, :512]).float()
                            u_true_l = unit(dv_l)
                            u_true_u = unit(dv_u)

                        u_txt = table[ub["task"]]
                        u_now_live = policy.encode(ub["rgb"][:, 0], ub["q"][:, 0])

                        if world is not None:
                            pred_dv_l = world(l_now_e, lb["a"])
                            w_loss = F.mse_loss(pred_dv_l, dv_l) + (1.0 - (unit(pred_dv_l) * u_true_l).sum(-1).mean())
                            loss = loss + 0.25 * w_loss
                            w_val = w_loss.item()

                        if cfg["mode"] == "idm_naive":
                            d_l = direction(l_now, l_txt)
                            d_u = direction(u_now_live, u_txt)
                            d_loss = 0.5 * ((1.0 - (d_l * u_true_l).sum(-1).mean()) + (1.0 - (d_u * u_true_u).sum(-1).mean()))
                            loss = loss + 0.25 * d_loss
                            d_val = d_loss.item()
                            if step > warmup_u:
                                ramp = min((step - warmup_u) / 1000.0, 1.0)
                                with torch.no_grad():
                                    chosen_a = idm.sample_multi(ub["rgb"][:, 0], ub["q"][:, 0], ub["rgb"][:, 1], 1)[0]
                                u_cond = torch.cat([u_now_live, policy.language(u_txt)], dim=-1)
                                u_loss = policy.imitation(u_cond, chosen_a)
                                loss = loss + ramp * cfg["u_w"] * u_loss
                                u_val = u_loss.item()
                                wc_val = wf_val = ww_val = 1.0
                        else:
                            d_all_l = direction.suite_directions(l_now_e, lb["task"], table, suite_idx)
                            sc_l = (d_all_l * u_true_l[:, None]).sum(-1)
                            tgt_l = lb["task"] % 10
                            pos_l = sc_l[torch.arange(len(l_now), device=device), tgt_l]
                            d_contr_l = (1.0 - pos_l).mean() + 0.5 * F.cross_entropy(sc_l / tau_c, tgt_l)
                            vpa_l = (1.0 - (direction(l_now, l_txt) * u_true_l).sum(-1)).mean()

                            if step <= warmup_u:
                                loss = loss + 0.25 * (0.5 * d_contr_l + 0.5 * vpa_l)
                                d_val = d_contr_l.item()
                            else:
                                ramp = min((step - warmup_u) / 1000.0, 1.0)
                                with torch.no_grad():
                                    cands = idm.sample_multi(ub["rgb"][:, 0], ub["q"][:, 0], ub["rgb"][:, 1], cfg["M"])
                                    chosen_a, weights, _ = verify_proposals(
                                        u_now_e,
                                        dv_u,
                                        ub["task"],
                                        cands,
                                        ema_world,
                                        ema_dir,
                                        table,
                                        suite_idx,
                                        tau=tau_c,
                                        use_world=(cfg["mode"] == "c2"),
                                    )
                                vpa_u = ((1.0 - (direction(u_now_live, u_txt) * u_true_u).sum(-1)) * weights).mean()
                                loss = loss + 0.25 * (0.5 * d_contr_l + 0.25 * vpa_l + 0.5 * vpa_u)
                                d_val = d_contr_l.item()

                                u_cond = torch.cat([u_now_live, policy.language(u_txt)], dim=-1)
                                end = chosen_a.flatten(1)
                                nz = torch.randn_like(end)
                                t_fm = supervision_times(len(end), device)
                                pred_end = policy.velocity(u_cond, torch.lerp(nz, end, t_fm), t_fm)
                                per_err = (pred_end - end).square().mean(1)
                                u_loss = (per_err * weights).mean()
                                loss = loss + ramp * cfg["u_w"] * u_loss
                                u_val = u_loss.item()

                                k = ub["kind"]
                                wc_val = weights[k == 0].mean().item() if (k == 0).any() else 0.0
                                wf_val = weights[k == 1].mean().item() if (k == 1).any() else 0.0
                                ww_val = weights[k == 2].mean().item() if (k == 2).any() else 0.0

                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 1.0, foreach=True)
                opt.step()
                smooth(ema_policy, policy, step, 0.99)
                if world is not None:
                    smooth(ema_world, world, step, 0.99)
                if direction is not None:
                    smooth(ema_dir, direction, step, 0.99)

                running["act"] += act_loss.item()
                running["u_loss"] += u_val
                running["world"] += w_val
                running["dir"] += d_val
                running["wc"] += wc_val
                running["wf"] += wf_val
                running["ww"] += ww_val
                if step % log_every == 0 or step == steps:
                    row = {k: round(v / log_every, 5) for k, v in running.items()}
                    row["step"] = step
                    row["sec"] = round(time.monotonic() - t_log, 1)
                    history.append(row)
                    print(f"[{tag}] {row}", flush=True)
                    running = {k: 0.0 for k in running}
                    t_log = time.monotonic()

            if need_u:
                pool_exec.shutdown(wait=False)

            diag = {}
            if ema_world is not None:
                with torch.no_grad():
                    lb = sample_labeled(torch.arange(0, min(512, n_l), device=device))
                    ze = ema_policy.encode(lb["rgb"].flatten(0, 1), lb["q"].flatten(0, 1))
                    now_e, fut_e = ze[::2], ze[1::2]
                    td = (fut_e[:, :512] - now_e[:, :512]).float()
                    a_exp = lb["a"]
                    a_hold = ema_world.hold_action(now_e)
                    a_neg = a_exp.clone(); a_neg[..., :6] *= -1
                    def cv(a_in):
                        p = ema_world(now_e, a_in)
                        return F.cosine_similarity(p, td).mean().item() if p.norm() > 1e-6 else 0.0
                    diag = {
                        "cos_v_exp": round(cv(a_exp), 4),
                        "cos_v_hold": round(cv(a_hold), 4),
                        "cos_v_neg_pose": round(cv(a_neg), 4),
                    }
                    print(f"[{tag}] causal diag: {diag}", flush=True)

            payload = {"cfg": cfg, "policy": ema_policy.state_dict(), "diag": diag}
            if ema_world is not None:
                payload["world"] = ema_world.state_dict()
            if ema_dir is not None:
                payload["direction"] = ema_dir.state_dict()
            torch.save(payload, folder / "model.tmp")
            (folder / "model.tmp").replace(folder / "model.pt")
            atomic(
                folder / "train.json",
                {"cfg": cfg, "history": history, "diag": diag, "seconds": round(time.monotonic() - t0, 1)},
            )
            del policy, ema_policy, world, ema_world, direction, ema_dir, idm, opt
            torch.cuda.empty_cache()

        # Evaluation on 40 tasks x eval_trials official LIBERO initial states (exact paired identity!)
        if not (folder / "eval_summary.json").is_file():
            payload = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            policy = EffectPolicy(pretrained=False, endpoint=True, proprio=4.0)
            policy.load_state_dict(payload["policy"])
            policy = policy.to(device, memory_format=torch.channels_last).eval()
            lock = Lock()
            init_dir = study_dir / f"initial_{eval_trials}"
            init_dir.mkdir(parents=True, exist_ok=True)

            @torch.inference_mode()
            def rollout_task(task):
                tid = TASKS.index(task)
                with closing(Simulator("libero")) as sim:
                    for trial in range(eval_trials):
                        out_file = folder / "rollouts" / f"{tid:02}-{trial:02}.json"
                        if out_file.exists():
                            continue
                        suite = task.split("/")[0]
                        # Fixed evaluation seed = 42, completely independent of training seed!
                        scene_seed = 42 + tid * 100 + trial
                        conf = {
                            "dev": False,
                            "render_size": EVAL["libero"]["render_size"],
                            "language": labels[task],
                            "scene_seed": scene_seed,
                            "settle": EVAL["libero"]["settle"],
                            "suite": suite,
                            "task": task,
                            "trial": trial,
                            "limit": EVAL["libero"]["max_steps"][suite],
                        }
                        canonical = init_dir / out_file.name
                        if canonical.exists():
                            expected = read(canonical)
                            try:
                                obs, key, _ = checked_reset(sim, conf, expected)
                            except ValueError:
                                # Transient EGL 1-bit pixel jitter: retry on a fresh Simulator instance
                                with closing(Simulator("libero")) as fresh_sim:
                                    obs, key, _ = checked_reset(fresh_sim, conf, expected)
                                    # Execute rollout on fresh_sim directly!
                                    noise_seed = 42 + 10000 * trial
                                    for step in range(0, conf["limit"], HORIZON):
                                        rgb = render(obs["images"])
                                        q = normalize(obs["state"], stats["state"], "libero")
                                        with lock, torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                                            noise = torch.randn(
                                                1, HORIZON, 7, device=device,
                                                generator=torch.Generator(device).manual_seed(noise_seed + step),
                                            )
                                            a = policy(
                                                torch.as_tensor(rgb, device=device)[None],
                                                torch.as_tensor(q, device=device)[None],
                                                table[tid, None],
                                                noise,
                                            )[0].float().cpu().numpy()
                                        act = commands(a, stats)
                                        obs = fresh_sim.request("chunk", act)
                                        count = obs["executed"]
                                        if obs["done"]:
                                            break
                                    rec = {
                                        "task": task, "suite": suite, "trial": trial,
                                        "identity": key, "success": bool(obs["success"]), "steps": step + count,
                                    }
                                    atomic(out_file, rec)
                                    continue
                        else:
                            obs, key, _ = checked_reset(sim, conf, None)
                            temp = canonical.with_suffix(f".{os.getpid()}.pending")
                            atomic(temp, key)
                            try:
                                os.link(temp, canonical)
                            except FileExistsError:
                                expected = read(canonical)
                                if expected != key:
                                    obs, key, _ = checked_reset(sim, conf, expected)
                            finally:
                                temp.unlink(missing_ok=True)

                        noise_seed = 42 + 10000 * trial
                        for step in range(0, conf["limit"], HORIZON):
                            rgb = render(obs["images"])
                            q = normalize(obs["state"], stats["state"], "libero")
                            with lock, torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                                noise = torch.randn(
                                    1, HORIZON, 7, device=device,
                                    generator=torch.Generator(device).manual_seed(noise_seed + step),
                                )
                                a = policy(
                                    torch.as_tensor(rgb, device=device)[None],
                                    torch.as_tensor(q, device=device)[None],
                                    table[tid, None],
                                    noise,
                                )[0].float().cpu().numpy()
                            act = commands(a, stats)
                            obs = sim.request("chunk", act)
                            count = obs["executed"]
                            if obs["done"]:
                                break
                        rec = {
                            "task": task, "suite": suite, "trial": trial,
                            "identity": key, "success": bool(obs["success"]), "steps": step + count,
                        }
                        atomic(out_file, rec)

            t0 = time.monotonic()
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(rollout_task, sorted(TASKS, key=lambda t: not t.startswith("libero_10"))))
            rows = [read(f) for f in sorted((folder / "rollouts").glob("*.json"))]
            succ = sum(r["success"] for r in rows)
            suites = {
                s: round(100.0 * sum(r["success"] for r in rows if r["suite"] == s) / sum(1 for r in rows if r["suite"] == s), 2)
                for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
            }
            summary = {
                "cond": cond, "seed": seed, "success": succ, "n": len(rows),
                "rate_pct": round(100.0 * succ / len(rows), 2),
                "suites": suites, "eval_sec": round(time.monotonic() - t0, 1),
            }
            atomic(folder / "eval_summary.json", summary)
            print(f"[EVAL {tag}] {summary}", flush=True)
            del policy
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--eval-trials", type=int, default=25)
    parser.add_argument("--only-gpu", type=int, default=None)
    parser.add_argument("--no-lease", action="store_true")
    args = parser.parse_args()

    from contextlib import nullcontext
    lease_ctx = nullcontext(True) if args.no_lease else store.lease(True)
    with lease_ctx as got:
        if not got:
            raise RuntimeError("GPU busy")
        STUDY_DIR.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()

        doc100 = load_manifest("libero", 100)
        doc10 = load_manifest("libero", 10)
        _SHARED["labeled"] = preload_host_dataset(doc100, doc10["stats"], doc10["train"], labeled=True)
        _SHARED["unlabeled"] = preload_host_dataset(doc100, doc10["stats"], doc10["unlabelled"], labeled=False)
        _SHARED["failed"] = load_failed_rollout_clips(S2_ROLLOUTS)

        # Stage 1: Train 3 independent GenerativeIDMs (seeds 42, 73, 137) in parallel on GPUs 0, 1, 2 (~10 min!)
        ctx = mp.get_context("fork")
        idm_procs = []
        for idx, seed in enumerate(SEEDS):
            p = ctx.Process(
                target=train_seed_idm_worker,
                args=(idx, seed, str(STUDY_DIR / f"gen_idm_seed{seed}.pt"), 6000),
            )
            p.start()
            idm_procs.append((seed, p))
        for seed, p in idm_procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"IDM seed {seed} failed with {p.exitcode}")
        print(f"All 3 seed IDMs ready in {time.monotonic() - started:.1f}s", flush=True)

        # Stage 2: Dynamic 8-GPU work queue across all 18 (condition x seed) models!
        # Schedule slower models first, fast bc_10pct models last for optimal load balancing across 8 GPUs.
        jobs = []
        for c in CONDITIONS:
            if c["mode"] != "bc":
                for s in SEEDS:
                    jobs.append(dict(c, seed=s))
        for c in CONDITIONS:
            if c["mode"] == "bc":
                for s in SEEDS:
                    jobs.append(dict(c, seed=s))

        # Deterministic balanced assignment across 8 GPUs (zero Queue feeder race!):
        # 15 semi-sup jobs (2 on GPUs 0..6, 1 on GPU 7) + 3 fast bc_10pct jobs (on GPUs 5, 6, 7 or 0, 1, 7 -> balanced!)
        gpu_jobs = [[] for _ in range(8)]
        for idx, j in enumerate(jobs):
            gpu_jobs[idx % 8].append(j)

        active_gpus = [args.only_gpu] if args.only_gpu is not None else list(range(8))
        workers = []
        for g in active_gpus:
            p = ctx.Process(target=gpu_queue_worker, args=(g, gpu_jobs[g], args.steps, args.eval_trials, str(STUDY_DIR)))
            p.start()
            workers.append((g, p))
        print(
            f"Launched {len(active_gpus)} balanced GPU workers for {len(jobs)} jobs: "
            + ", ".join(f"gpu{g}:{len(gpu_jobs[g])}" for g in active_gpus),
            flush=True,
        )
        codes = []
        for g, p in workers:
            p.join()
            codes.append((g, p.exitcode))
        print(f"Study finished in {time.monotonic() - started:.1f}s, codes: {codes}", flush=True)
        if any(rc != 0 for _, rc in codes):
            raise RuntimeError(f"Worker failed: {codes}")


if __name__ == "__main__":
    main()
