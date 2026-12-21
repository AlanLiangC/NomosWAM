"""LIBERO Gap A: Proving the irreplaceable role of Control-Affine World Model E_phi over dir_only.

Two complementary experiments on the exact locked LIBERO-10% protocol (seeds 42, 73, 137;
131 labeled demos + 1,541 remaining trajectories; locked 1,000 official LIBERO episodes in
runs/reports/libero-c2-study/initial_25):

  Exp A1 (Action-Side Corruption / Retargeting-Mismatch Stress Test — 9 models x 1,000 eps = 9,000 eps):
      Every video transition (rgb_t, rgb_{t+H}) in D_U is visually valid for the true task c,
      so an action-blind visual verifier D_psi^contr(z, c, Delta_v) assigns high w_obs to ALL clips.
      However, 50% of paired action proposals are corrupted (25% wrong-task mismatched actions +
      25% reversed/stalled retargeting failures), with ZERO quality labels:
        - act_naive     : Distill all action proposals blindly (no verifier)
        - act_dir_only  : Filter using ContrastiveDirection D_psi^contr ONLY (blind to action A!)
        - act_nomoswam  : Full Double-Deconfounded NomosWAM (D_psi^contr + ControlAffineVisualWorld E_phi)

  Exp A2 (Pure Action-Free IDM Multi-Proposal Selection Audit — 3 seeds x 4,096 unseen clips):
      Reuses the 3 independent GenerativeIDMs + clean_c2 models from runs/reports/libero-c2-study/
      to quantify action RMSE, true-effect cosine, and action-corruption AUROC for M in {1, 4, 8},
      comparing M=1 (forced by dir_only), Control-Affine E_phi selection, and Oracle Best-of-M.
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
import pyarrow.parquet as pq

from nomoswam.config import EVAL, RUNS, atomic, read
from nomoswam.data.manifest import file_of, load_manifest, task_labels
from nomoswam.data.samples import normalize
from nomoswam.evaluation.client import Simulator
from nomoswam.evaluation.worker import checked_reset
from nomoswam.semantic.c2 import ControlAffineVisualWorld, ContrastiveDirection, GenerativeIDM, verify_proposals
from nomoswam.semantic.data import TASKS, text_table
from nomoswam.semantic.effect import EffectPolicy, unit
from nomoswam.semantic.effect_train import smooth
from nomoswam.semantic.feedback import commands
from nomoswam.semantic.frames import HORIZON, path as frame_path, render, root as frame_root, shape as frame_shape
from nomoswam.semantic.model import supervision_times

C2_DIR = RUNS / "reports" / "libero-c2-study"
OUT_DIR = RUNS / "reports" / "libero-action-ablation"
INIT_DIR = C2_DIR / "initial_25"
SEEDS = (42, 73, 137)
CONDITIONS = (
    {"cond": "act_naive", "mode": "naive", "u_w": 0.8},
    {"cond": "act_dir_only", "mode": "dir_only", "u_w": 1.0},
    {"cond": "act_nomoswam", "mode": "c2", "u_w": 1.0},
)

_SHARED = {}


def preload_split(doc100, stats, episodes, label_name):
    folder = frame_root(doc100)
    total = sum(ep["length"] for ep in episodes)
    rgb = np.empty((total, 2, 224, 224, 3), dtype=np.uint8)
    q_all = np.empty((total, 8), dtype=np.float32)
    a_all = np.empty((total, 7), dtype=np.float32)

    offsets, cur = [], 0
    for ep in episodes:
        offsets.append(cur)
        cur += ep["length"]

    cols = ["observation.state", "action", "frame_index"]

    def load_one(item):
        ep, off = item
        n = ep["length"]
        rgb[off : off + n] = np.fromfile(frame_path(folder, ep), np.uint8).reshape(frame_shape(ep))
        tbl = pq.read_table(file_of(ep), columns=cols, use_threads=False)
        q_all[off : off + n] = normalize(
            np.asarray(tbl["observation.state"].to_pylist(), np.float32), stats["state"], "libero"
        )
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
        f"Preloaded {label_name}: {len(episodes)} eps, {total} frames "
        f"({rgb.nbytes / 2**30:.2f} GiB RAM) in {time.monotonic() - t0:.1f}s",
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


def worker_fn(gpu_id, assigned_jobs, steps, eval_trials):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    import torch
    import torch.nn.functional as F

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")

    doc10 = load_manifest("libero", 10)
    stats = doc10["stats"]
    labels = task_labels("libero")
    table = text_table(device)
    suite_idx = torch.arange(len(TASKS), device=device).view(4, 10).repeat_interleave(10, dim=0)

    L = _SHARED["labeled"]
    U = _SHARED["unlabeled"]
    l_rgb = torch.from_numpy(L["rgb"]).to(device)
    l_q = torch.from_numpy(L["q"]).to(device)
    l_a = torch.from_numpy(L["a"]).to(device)
    l_start = torch.from_numpy(L["start"]).to(device)
    l_stop = torch.from_numpy(L["stop"]).to(device)
    l_task = torch.from_numpy(L["task"]).to(device)
    n_l = len(l_start)
    n_u = len(U["start"])
    offsets = torch.arange(HORIZON, device=device)
    ends = torch.tensor([0, HORIZON], device=device)

    # Pre-index U starts by suite for cross-task action mismatch sampling
    u_suites = U["task"] // 10
    suite_indices = [np.flatnonzero(u_suites == s) for s in range(4)]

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

    def sample_action_corrupted(rng_np, bsz):
        """100% visually valid transitions; 50% clean actions, 25% mismatched actions, 25% reversed/stalled."""
        n_clean = bsz // 2
        n_mis = bsz // 4
        n_cor = bsz - n_clean - n_mis

        ix = rng_np.integers(0, n_u, size=bsz)
        s = U["start"][ix]
        rgb_pair = np.stack([U["rgb"][s], U["rgb"][s + HORIZON]], axis=1)
        q0 = U["q"][s]
        tasks = U["task"][ix]
        a_idx = s[:, None] + np.arange(HORIZON)[None, :]
        actions = U["a"][a_idx].copy()
        kinds = np.zeros(bsz, dtype=np.int8)

        # 25% mismatched actions from a different transition in the same suite (different task!)
        for k in range(n_clean, n_clean + n_mis):
            su = int(tasks[k] // 10)
            pool_idx = suite_indices[su]
            for _ in range(8):
                alt_ix = int(pool_idx[rng_np.integers(0, len(pool_idx))])
                if U["task"][alt_ix] != tasks[k]:
                    break
            alt_s = int(U["start"][alt_ix])
            actions[k] = U["a"][alt_s : alt_s + HORIZON]
            kinds[k] = 1

        # 25% retargeting/IDM failure: half pose-reversed (-u, g), half stationary hold (0, g_hold)
        half_cor = n_cor // 2
        for j, k in enumerate(range(n_clean + n_mis, bsz)):
            if j < half_cor:
                actions[k, :, :6] = -actions[k, :, :6]
            else:
                actions[k, :, :6] = 0.0
                hold_g = np.tanh(3.0 * ((q0[k, 6] - q0[k, 7]) - 0.7))
                actions[k, :, 6] = 1.0 if hold_g > 0 else -1.0
            kinds[k] = 2

        return {
            "rgb": torch.from_numpy(rgb_pair).to(device, non_blocking=True),
            "q": torch.from_numpy(np.stack([q0, q0], axis=1)).to(device, non_blocking=True),
            "a": torch.from_numpy(actions).to(device, non_blocking=True),
            "task": torch.from_numpy(tasks).to(device, non_blocking=True),
            "kind": torch.from_numpy(kinds).to(device, non_blocking=True),
        }

    for job in assigned_jobs:
        cond = job["cond"]
        seed = job["seed"]
        tag = f"{cond}-seed{seed}"
        folder = OUT_DIR / tag
        folder.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [GPU {gpu_id}] Starting {tag} ===", flush=True)

        if not (folder / "train.json").is_file():
            t0 = time.monotonic()
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)

            policy = EffectPolicy(pretrained=True, endpoint=True, proprio=4.0).to(
                device, memory_format=torch.channels_last
            )
            policy.language.center.copy_(table.mean(0))
            direction = ContrastiveDirection(520, 512).to(device)
            direction.language.center.copy_(table.mean(0))
            world = ControlAffineVisualWorld(520, 512).to(device) if job["mode"] == "c2" else None

            ema_policy = copy.deepcopy(policy).requires_grad_(False).eval()
            ema_world = copy.deepcopy(world).requires_grad_(False).eval() if world is not None else None
            ema_dir = copy.deepcopy(direction).requires_grad_(False).eval()

            vis_params, other_params = [], []
            for nm, p in policy.named_parameters():
                (vis_params if nm.startswith("backbone.") else other_params).append(p)
            if world is not None:
                other_params.extend(world.parameters())
            other_params.extend(direction.parameters())
            all_params = vis_params + other_params

            opt = torch.optim.AdamW(
                [{"params": vis_params, "lr": 3e-5}, {"params": other_params, "lr": 3e-4}],
                weight_decay=0.01,
                betas=(0.9, 0.99),
                fused=True,
            )

            rng = np.random.default_rng(seed + 1000)
            pool_exec = ThreadPoolExecutor(max_workers=2)
            u_fut = pool_exec.submit(sample_action_corrupted, rng, 128)

            warmup_u = 1500
            tau_c = 0.10
            history = []
            running = {"act": 0.0, "u_loss": 0.0, "world": 0.0, "dir": 0.0, "wc": 0.0, "wm": 0.0, "wk": 0.0}
            log_every = 2000
            t_log = time.monotonic()

            for step in range(1, steps + 1):
                mult = min(step / 500, 1.0) * (0.6 + 0.4 * math.cos(math.pi * step / steps))
                opt.param_groups[0]["lr"] = 3e-5 * mult
                opt.param_groups[1]["lr"] = 3e-4 * mult

                lb = sample_labeled(torch.randint(0, n_l, (128,), device=device))
                ub = u_fut.result()
                if step < steps:
                    u_fut = pool_exec.submit(sample_action_corrupted, rng, 128)

                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zl = policy.encode(lb["rgb"].flatten(0, 1), lb["q"].flatten(0, 1))
                    l_now, l_fut_z = zl[::2], zl[1::2]
                    l_txt = table[lb["task"]]
                    l_lang = policy.language(l_txt)
                    act_loss = 0.5 * (
                        policy.imitation(torch.cat([l_now, l_lang], dim=-1), lb["a"])
                        + policy.imitation(torch.cat([l_fut_z, l_lang], dim=-1), lb["next_a"], lb["next_mask"])
                    )
                    loss = act_loss

                    with torch.no_grad():
                        zl_e = ema_policy.encode(lb["rgb"].flatten(0, 1), lb["q"].flatten(0, 1))
                        l_now_e, dv_l = zl_e[::2], (zl_e[1::2, :512] - zl_e[::2, :512]).float()
                        zu_e = ema_policy.encode(ub["rgb"].flatten(0, 1), ub["q"].flatten(0, 1))
                        u_now_e, dv_u = zu_e[::2], (zu_e[1::2, :512] - zu_e[::2, :512]).float()
                        u_true_l = unit(dv_l)
                        u_true_u = unit(dv_u)

                    u_txt = table[ub["task"]]
                    u_now_live = policy.encode(ub["rgb"][:, 0], ub["q"][:, 0])

                    w_val = d_val = u_val = wc_val = wm_val = wk_val = 0.0
                    if world is not None:
                        pred_dv_l = world(l_now_e, lb["a"])
                        w_loss = F.mse_loss(pred_dv_l, dv_l) + (1.0 - (unit(pred_dv_l) * u_true_l).sum(-1).mean())
                        loss = loss + 0.25 * w_loss
                        w_val = w_loss.item()

                    if job["mode"] == "naive":
                        d_l = direction(l_now, l_txt)
                        d_u = direction(u_now_live, u_txt)
                        d_loss = 0.5 * (
                            (1.0 - (d_l * u_true_l).sum(-1).mean()) + (1.0 - (d_u * u_true_u).sum(-1).mean())
                        )
                        loss = loss + 0.25 * d_loss
                        d_val = d_loss.item()
                        if step > warmup_u:
                            ramp = min((step - warmup_u) / 1000.0, 1.0)
                            u_cond = torch.cat([u_now_live, policy.language(u_txt)], dim=-1)
                            u_loss = policy.imitation(u_cond, ub["a"])
                            loss = loss + ramp * job["u_w"] * u_loss
                            u_val = u_loss.item()
                            wc_val = wm_val = wk_val = 1.0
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
                                chosen_a, weights, _ = verify_proposals(
                                    u_now_e,
                                    dv_u,
                                    ub["task"],
                                    ub["a"][None],
                                    ema_world,
                                    ema_dir,
                                    table,
                                    suite_idx,
                                    tau=tau_c,
                                    use_world=(job["mode"] == "c2"),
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
                            loss = loss + ramp * job["u_w"] * u_loss
                            u_val = u_loss.item()

                            k = ub["kind"]
                            wc_val = weights[k == 0].mean().item()
                            wm_val = weights[k == 1].mean().item()
                            wk_val = weights[k == 2].mean().item()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 1.0, foreach=True)
                opt.step()
                smooth(ema_policy, policy, step, 0.99)
                if world is not None:
                    smooth(ema_world, world, step, 0.99)
                smooth(ema_dir, direction, step, 0.99)

                running["act"] += act_loss.item()
                running["u_loss"] += u_val
                running["world"] += w_val
                running["dir"] += d_val
                running["wc"] += wc_val
                running["wm"] += wm_val
                running["wk"] += wk_val

                if step % log_every == 0 or step == steps:
                    rec = {k: round(v / log_every, 4) for k, v in running.items()}
                    rec["step"] = step
                    rec["sec"] = round(time.monotonic() - t_log, 1)
                    history.append(rec)
                    print(
                        f"[{tag} step {step:5d}] act={rec['act']:.4f} u={rec['u_loss']:.4f} "
                        f"w={rec['world']:.3f} d={rec['dir']:.3f} "
                        f"w_clean/mis/cor={rec['wc']:.3f}/{rec['wm']:.3f}/{rec['wk']:.3f} ({rec['sec']}s)",
                        flush=True,
                    )
                    for k in running:
                        running[k] = 0.0
                    t_log = time.monotonic()

            pool_exec.shutdown(wait=True)
            payload = {"policy": {k: v.cpu() for k, v in ema_policy.state_dict().items()}}
            if ema_world is not None:
                payload["world"] = {k: v.cpu() for k, v in ema_world.state_dict().items()}
            payload["direction"] = {k: v.cpu() for k, v in ema_dir.state_dict().items()}
            torch.save(payload, folder / "model.pt")
            atomic(
                folder / "train.json",
                {"cond": cond, "seed": seed, "steps": steps, "train_sec": round(time.monotonic() - t0, 1), "history": history},
            )
            del policy, ema_policy, world, ema_world, direction, ema_dir, opt
            torch.cuda.empty_cache()

        # Evaluate on locked 1,000 official LIBERO episodes (exact initial_25 from libero-c2-study!)
        if not (folder / "eval_summary.json").is_file():
            payload = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            policy = EffectPolicy(pretrained=False, endpoint=True, proprio=4.0)
            policy.load_state_dict(payload["policy"])
            policy = policy.to(device, memory_format=torch.channels_last).eval()
            lock = Lock()
            (folder / "rollouts").mkdir(parents=True, exist_ok=True)

            @torch.inference_mode()
            def rollout_task(task):
                tid = TASKS.index(task)
                suite = task.split("/")[0]
                with closing(Simulator("libero")) as sim:
                    for trial in range(eval_trials):
                        out_file = folder / "rollouts" / f"{tid:02}-{trial:02}.json"
                        if out_file.is_file():
                            continue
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
                        expected = read(INIT_DIR / out_file.name)
                        active_sim = sim
                        fresh_sim = None
                        try:
                            obs, key, _ = checked_reset(sim, conf, expected)
                        except ValueError:
                            fresh_sim = Simulator("libero")
                            active_sim = fresh_sim
                            obs, key, _ = checked_reset(fresh_sim, conf, expected)
                        try:
                            noise_seed = 42 + 10000 * trial
                            step = 0
                            while step < conf["limit"]:
                                rgb = render(obs["images"])
                                q = normalize(obs["state"], stats["state"], "libero")
                                with lock, torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                                    noise = torch.randn(
                                        1,
                                        HORIZON,
                                        7,
                                        device=device,
                                        generator=torch.Generator(device).manual_seed(noise_seed + step),
                                    )
                                    a = (
                                        policy(
                                            torch.as_tensor(rgb, device=device)[None],
                                            torch.as_tensor(q, device=device)[None],
                                            table[tid, None],
                                            noise,
                                        )[0]
                                        .float()
                                        .cpu()
                                        .numpy()
                                    )
                                act = commands(a, stats)
                                obs = active_sim.request("chunk", act[: min(HORIZON, conf["limit"] - step)])
                                step += int(obs["executed"])
                                if obs["done"]:
                                    break
                            atomic(
                                out_file,
                                {
                                    "task": task,
                                    "suite": suite,
                                    "trial": trial,
                                    "identity": key,
                                    "success": bool(obs["success"]),
                                    "steps": step,
                                },
                            )
                        finally:
                            if fresh_sim is not None:
                                fresh_sim.close()

            t0 = time.monotonic()
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(rollout_task, sorted(TASKS, key=lambda t: not t.startswith("libero_10"))))
            rows = [read(f) for f in sorted((folder / "rollouts").glob("*.json"))]
            succ = sum(r["success"] for r in rows)
            suites = {
                s: round(
                    100.0 * sum(r["success"] for r in rows if r["suite"] == s) / sum(1 for r in rows if r["suite"] == s),
                    2,
                )
                for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
            }
            summary = {
                "cond": cond,
                "seed": seed,
                "success": succ,
                "n": len(rows),
                "rate_pct": round(100.0 * succ / len(rows), 2),
                "suites": suites,
                "eval_sec": round(time.monotonic() - t0, 1),
            }
            atomic(folder / "eval_summary.json", summary)
            print(f"[EVAL {tag}] {summary}", flush=True)
            del policy
            torch.cuda.empty_cache()


def run_exp_a2_idm_audit():
    """Exp A2: Pure action-free multi-proposal IDM selection (M=1 vs 4 vs 8) + action-corruption AUROC."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    table = text_table(device)
    suite_idx = torch.arange(len(TASKS), device=device).view(4, 10).repeat_interleave(10, dim=0)
    U = _SHARED["unlabeled"]
    n_u = len(U["start"])
    u_suites = U["task"] // 10
    suite_indices = [np.flatnonzero(u_suites == s) for s in range(4)]

    rng = np.random.default_rng(2026)
    n_eval = 4096
    ix = rng.integers(0, n_u, size=n_eval)
    s = U["start"][ix]
    rgb_now = U["rgb"][s]
    rgb_fut = U["rgb"][s + HORIZON]
    q_now = U["q"][s]
    q_fut = U["q"][s + HORIZON]
    a_true = U["a"][s[:, None] + np.arange(HORIZON)[None, :]]
    tasks_np = U["task"][ix]

    # Build mismatched & corrupted actions for pairwise action-error detection AUROC
    a_mis = a_true.copy()
    a_rev = a_true.copy()
    a_rev[:, :, :6] = -a_rev[:, :, :6]
    a_hold = a_true.copy()
    a_hold[:, :, :6] = 0.0
    for i in range(n_eval):
        su = int(tasks_np[i] // 10)
        pool_idx = suite_indices[su]
        for _ in range(8):
            alt_ix = int(pool_idx[rng.integers(0, len(pool_idx))])
            if U["task"][alt_ix] != tasks_np[i]:
                break
        alt_s = int(U["start"][alt_ix])
        a_mis[i] = U["a"][alt_s : alt_s + HORIZON]
        hold_g = np.tanh(3.0 * ((q_now[i, 6] - q_now[i, 7]) - 0.7))
        a_hold[i, :, 6] = 1.0 if hold_g > 0 else -1.0

    def auc_score(pos, neg):
        # Exact Mann-Whitney U via rank sorting
        scores = np.concatenate([pos, neg])
        labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        order = np.argsort(scores)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(scores) + 1)
        # Handle ties cleanly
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

    per_seed = {}
    with torch.inference_mode():
        for seed in SEEDS:
            torch.manual_seed(seed + 2026)
            idm = GenerativeIDM(pretrained=False, proprio=4.0).to(device, memory_format=torch.channels_last).eval()
            idm.load_state_dict(torch.load(C2_DIR / f"gen_idm_seed{seed}.pt", map_location=device, weights_only=True)["state_dict"])

            c2_ckpt = torch.load(C2_DIR / f"clean_c2-seed{seed}" / "model.pt", map_location=device, weights_only=True)
            pol = EffectPolicy(pretrained=False, endpoint=True, proprio=4.0).to(device, memory_format=torch.channels_last).eval()
            pol.load_state_dict(c2_ckpt["policy"])
            world = ControlAffineVisualWorld(520, 512).to(device).eval()
            world.load_state_dict(c2_ckpt["world"])
            direction = ContrastiveDirection(520, 512).to(device).eval()
            direction.load_state_dict(c2_ckpt["direction"])

            rmse_m1, rmse_e4, rmse_e8, rmse_o4, rmse_o8 = [], [], [], [], []
            w_obs_clean, w_obs_mis, w_obs_rev, w_obs_hold = [], [], [], []
            w_c2_clean, w_c2_mis, w_c2_rev, w_c2_hold = [], [], [], []
            cyc_clean, cyc_mis, cyc_rev, cyc_hold = [], [], [], []

            bsz = 64
            for st in range(0, n_eval, bsz):
                ed = min(st + bsz, n_eval)
                r0 = torch.from_numpy(rgb_now[st:ed]).to(device)
                r1 = torch.from_numpy(rgb_fut[st:ed]).to(device)
                q0 = torch.from_numpy(q_now[st:ed]).to(device)
                q1 = torch.from_numpy(q_fut[st:ed]).to(device)
                at = torch.from_numpy(a_true[st:ed]).to(device)
                am = torch.from_numpy(a_mis[st:ed]).to(device)
                ar_t = torch.from_numpy(a_rev[st:ed]).to(device)
                ah = torch.from_numpy(a_hold[st:ed]).to(device)
                tk = torch.from_numpy(tasks_np[st:ed]).to(device)

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z0 = pol.encode(r0, q0)
                    z1 = pol.encode(r1, q1)
                    dv = (z1[:, :512] - z0[:, :512]).float()
                    cands8 = idm.sample_multi(r0, q0, r1, 8)  # (8, B, 10, 7)

                # Multi-proposal selection: M=1 vs M=4 vs M=8
                err_all = (cands8 - at[None]).square().mean(dim=(2, 3)).sqrt()  # (8, B)
                rmse_m1.append(err_all[0].cpu().numpy())
                rmse_o4.append(err_all[:4].min(dim=0).values.cpu().numpy())
                rmse_o8.append(err_all.min(dim=0).values.cpu().numpy())

                sel4, _, _ = verify_proposals(z0, dv, tk, cands8[:4], world, direction, table, suite_idx, use_world=True)
                sel8, _, _ = verify_proposals(z0, dv, tk, cands8, world, direction, table, suite_idx, use_world=True)
                rmse_e4.append((sel4 - at).square().mean(dim=(1, 2)).sqrt().cpu().numpy())
                rmse_e8.append((sel8 - at).square().mean(dim=(1, 2)).sqrt().cpu().numpy())

                # Action-corruption detection: dir_only (use_world=False) vs NomosWAM (use_world=True)
                for act_t, wo_lst, wc_lst, cy_lst in (
                    (at, w_obs_clean, w_c2_clean, cyc_clean),
                    (am, w_obs_mis, w_c2_mis, cyc_mis),
                    (ar_t, w_obs_rev, w_c2_rev, cyc_rev),
                    (ah, w_obs_hold, w_c2_hold, cyc_hold),
                ):
                    _, wo, _ = verify_proposals(z0, dv, tk, act_t[None], world, direction, table, suite_idx, use_world=False)
                    _, wc, _ = verify_proposals(z0, dv, tk, act_t[None], world, direction, table, suite_idx, use_world=True)
                    pred_dv = world(z0, act_t)
                    cy = (unit(dv) * unit(pred_dv)).sum(-1)
                    wo_lst.append(wo.cpu().numpy())
                    wc_lst.append(wc.cpu().numpy())
                    cy_lst.append(cy.cpu().numpy())

            m1 = np.concatenate(rmse_m1)
            e4 = np.concatenate(rmse_e4)
            e8 = np.concatenate(rmse_e8)
            o4 = np.concatenate(rmse_o4)
            o8 = np.concatenate(rmse_o8)
            woc, wom, wor, woh = map(np.concatenate, (w_obs_clean, w_obs_mis, w_obs_rev, w_obs_hold))
            wcc, wcm, wcr, wch = map(np.concatenate, (w_c2_clean, w_c2_mis, w_c2_rev, w_c2_hold))
            cc, cm, cr, ch = map(np.concatenate, (cyc_clean, cyc_mis, cyc_rev, cyc_hold))

            per_seed[str(seed)] = {
                "idm_rmse": {
                    "M1_dir_only": round(float(m1.mean()), 4),
                    "M4_E_phi": round(float(e4.mean()), 4),
                    "M8_E_phi": round(float(e8.mean()), 4),
                    "M4_oracle": round(float(o4.mean()), 4),
                    "M8_oracle": round(float(o8.mean()), 4),
                    "M4_win_rate_vs_M1_pct": round(100.0 * float((e4 < m1).mean()), 2),
                    "M8_win_rate_vs_M1_pct": round(100.0 * float((e8 < m1).mean()), 2),
                },
                "action_corruption_auroc": {
                    "dir_only_vs_mismatch": round(auc_score(woc, wom), 4),
                    "dir_only_vs_reversed": round(auc_score(woc, wor), 4),
                    "dir_only_vs_hold": round(auc_score(woc, woh), 4),
                    "nomoswam_vs_mismatch": round(auc_score(wcc, wcm), 4),
                    "nomoswam_vs_reversed": round(auc_score(wcc, wcr), 4),
                    "nomoswam_vs_hold": round(auc_score(wcc, wch), 4),
                },
                "mean_weights": {
                    "dir_only": {"clean": round(float(woc.mean()), 4), "mismatch": round(float(wom.mean()), 4), "reversed": round(float(wor.mean()), 4), "hold": round(float(woh.mean()), 4)},
                    "nomoswam": {"clean": round(float(wcc.mean()), 4), "mismatch": round(float(wcm.mean()), 4), "reversed": round(float(wcr.mean()), 4), "hold": round(float(wch.mean()), 4)},
                    "cycle_cos": {"clean": round(float(cc.mean()), 4), "mismatch": round(float(cm.mean()), 4), "reversed": round(float(cr.mean()), 4), "hold": round(float(ch.mean()), 4)},
                },
            }

    # Aggregate 3-seed means
    def mean_nested(path):
        vals = []
        for s_str in map(str, SEEDS):
            cur = per_seed[s_str]
            for k in path:
                cur = cur[k]
            vals.append(cur)
        return round(float(np.mean(vals)), 4)

    summary = {
        "n_unseen_clips": n_eval,
        "seeds": per_seed,
        "mean_3seed": {
            "idm_rmse": {k: mean_nested(["idm_rmse", k]) for k in per_seed["42"]["idm_rmse"]},
            "action_corruption_auroc": {k: mean_nested(["action_corruption_auroc", k]) for k in per_seed["42"]["action_corruption_auroc"]},
            "mean_weights": {
                g: {k: mean_nested(["mean_weights", g, k]) for k in per_seed["42"]["mean_weights"][g]}
                for g in ("dir_only", "nomoswam", "cycle_cos")
            },
        },
    }
    atomic(OUT_DIR / "exp_a2_idm_audit.json", summary)
    print("\n=== [EXP A2] 3-Seed Action-Free IDM Selection & Action-Corruption Audit ===", flush=True)
    print(json.dumps(summary["mean_3seed"], indent=2), flush=True)
    return summary


def summarize_exp_a1():
    """Exact paired 3-seed task x seed bootstrap report for Exp A1."""
    suites = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

    def load_matrix(root_dir, cond, seed):
        folder = root_dir / f"{cond}-seed{seed}" / "rollouts"
        arr = np.zeros((40, 25), dtype=bool)
        for tid in range(40):
            for tr in range(25):
                arr[tid, tr] = bool(read(folder / f"{tid:02}-{tr:02}.json")["success"])
        return arr

    # Also include locked bc_10pct from libero-c2-study on the EXACT same 1,000 initial states!
    raw = {"bc_10pct": np.stack([load_matrix(C2_DIR, "bc_10pct", s) for s in SEEDS])}
    for c in CONDITIONS:
        raw[c["cond"]] = np.stack([load_matrix(OUT_DIR, c["cond"], s) for s in SEEDS])

    rng = np.random.default_rng(2026)
    n_draws = 10000
    task_draws = rng.multinomial(40, np.ones(40) / 40, size=n_draws)
    seed_draws = rng.multinomial(3, np.ones(3) / 3, size=n_draws)

    def contrast(a, b):
        # a, b: (3, 40, 25)
        diff_st = a.mean(axis=2) - b.mean(axis=2)  # (3, 40)
        mean_diff = float(diff_st.mean())
        # Task-only CI (fixed seeds)
        t_diff = diff_st.mean(axis=0)  # (40,)
        t_boot = (task_draws @ t_diff) / 40.0
        # Crossed task x seed CI
        c_boot = np.einsum("ns,st,nt->n", seed_draws, diff_st, task_draws) / (3.0 * 40.0)
        per_seed = [round(100.0 * float(diff_st[i].mean()), 2) for i in range(3)]
        return {
            "diff_pp": round(100.0 * mean_diff, 2),
            "per_seed_pp": dict(zip(map(str, SEEDS), per_seed)),
            "task_ci95_pp": [round(100.0 * float(x), 2) for x in np.quantile(t_boot, [0.025, 0.975])],
            "crossed_ci95_pp": [round(100.0 * float(x), 2) for x in np.quantile(c_boot, [0.025, 0.975])],
            "wins": int((a & ~b).sum()),
            "losses": int((~a & b).sum()),
            "net": int((a & ~b).sum() - (~a & b).sum()),
        }

    cond_stats = {}
    for name, arr in raw.items():
        seed_rates = arr.mean(axis=(1, 2)) * 100.0
        suite_means = {s: round(float(arr[:, i * 10 : (i + 1) * 10].mean() * 100.0), 2) for i, s in enumerate(suites)}
        cond_stats[name] = {
            "successes": int(arr.sum()),
            "n": int(arr.size),
            "mean_pct": round(float(seed_rates.mean()), 2),
            "sd_pct": round(float(seed_rates.std(ddof=1)), 2),
            "per_seed_pct": {str(s): round(float(seed_rates[i]), 2) for i, s in enumerate(SEEDS)},
            "suites_pct": suite_means,
        }

    contrasts = {
        "nomoswam_vs_dir_only": contrast(raw["act_nomoswam"], raw["act_dir_only"]),
        "nomoswam_vs_naive": contrast(raw["act_nomoswam"], raw["act_naive"]),
        "nomoswam_vs_bc10pct": contrast(raw["act_nomoswam"], raw["bc_10pct"]),
        "dir_only_vs_naive": contrast(raw["act_dir_only"], raw["act_naive"]),
        "dir_only_vs_bc10pct": contrast(raw["act_dir_only"], raw["bc_10pct"]),
    }

    # Gather final verifier weights from train.json
    weights_audit = {}
    for c in ("act_dir_only", "act_nomoswam"):
        recs = [read(OUT_DIR / f"{c}-seed{s}" / "train.json")["history"][-1] for s in SEEDS]
        weights_audit[c] = {
            "w_clean": round(float(np.mean([r["wc"] for r in recs])), 4),
            "w_mismatch": round(float(np.mean([r["wm"] for r in recs])), 4),
            "w_corrupt": round(float(np.mean([r["wk"] for r in recs])), 4),
        }

    report = {
        "conditions": cond_stats,
        "contrasts": contrasts,
        "verifier_weights_final": weights_audit,
    }
    atomic(OUT_DIR / "exp_a1_summary.json", report)
    print("\n=== [EXP A1] 3-Seed Action-Side Corruption Stress Test (9,000 Official Episodes) ===", flush=True)
    for name, st in cond_stats.items():
        print(
            f"  {name:14s}: {st['mean_pct']:5.2f} ± {st['sd_pct']:4.2f}% ({st['successes']}/3000) "
            f"seeds={st['per_seed_pct']} suites={st['suites_pct']}",
            flush=True,
        )
    print("  WEIGHTS:", json.dumps(weights_audit, indent=2), flush=True)
    print("  CONTRASTS:", json.dumps(contrasts, indent=2), flush=True)
    return report


def _run_a2_proc():
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    run_exp_a2_idm_audit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--eval-trials", type=int, default=25)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    doc100 = load_manifest("libero", 100)
    doc10 = load_manifest("libero", 10)
    _SHARED["labeled"] = preload_split(doc100, doc10["stats"], doc10["train"], "labeled_10pct")
    _SHARED["unlabeled"] = preload_split(doc100, doc10["stats"], doc10["unlabelled"], "unlabeled_90pct")

    ctx = mp.get_context("fork")

    # Run Exp A2 in a forked child so parent process never initializes CUDA!
    p_a2 = ctx.Process(target=_run_a2_proc)
    p_a2.start()
    p_a2.join()
    if p_a2.exitcode != 0:
        raise RuntimeError(f"Exp A2 failed: {p_a2.exitcode}")
    if args.audit_only:
        return

    # Run Exp A1 across all 8 GPUs (9 jobs -> GPUs 0..6 get 1 job, GPU 7 gets 2 jobs)
    jobs = []
    for c in CONDITIONS:
        for s in SEEDS:
            jobs.append(dict(c, seed=s))
    order_jobs = [j for j in jobs if j["cond"] == "act_nomoswam"] + [j for j in jobs if j["cond"] == "act_dir_only"] + [j for j in jobs if j["cond"] == "act_naive"]
    gpu_jobs = [[order_jobs[i]] for i in range(7)] + [order_jobs[7:]]

    procs = []
    for g in range(8):
        p = ctx.Process(target=worker_fn, args=(g, gpu_jobs[g], args.steps, args.eval_trials))
        p.start()
        procs.append((g, p))
    codes = []
    for g, p in procs:
        p.join()
        codes.append((g, p.exitcode))
    if any(rc != 0 for _, rc in codes):
        raise RuntimeError(f"Exp A1 failed: {codes}")

    summarize_exp_a1()
    print(f"\n=== LIBERO Gap A completed in {(time.monotonic() - t0)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
