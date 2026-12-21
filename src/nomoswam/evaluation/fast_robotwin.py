"""High-throughput batched evaluator and rollout collector for 6B 3-camera FastWAM on RoboTwin.

Key optimizations over the legacy B=1 sequential-lock evaluator (rt_pairs.py / fast_libero.py):
1. Batched 6B GPU inference (BatchDeployment): batches Wan2.2 VAE encode + prefill + 10-step DiT
   action denoising across L parallel SAPIEN lanes per GPU using bucketed CUDA Graphs (B in {1,2,4,6}).
2. Zero expert seed-search overhead: reuses verified expert-feasible starts archived in official job
   8f97cdb39fe54589 (10,000 locked Clean + Randomized starts across all 50 tasks).
3. Pre-loaded T5 context cache: loads all required text tensors once into memory before spawning lanes,
   avoiding T5 VRAM residency and per-step cache locks.
4. Task-contiguous lane scheduling & zero video transcoding: keeps SAPIEN task assets hot per lane
   and skips H.264 video muxing during benchmarking.
5. Zero-copy latent recording (optional): saves the already-computed Wan2.2 VAE latents at each
   REPLAN=24 decision boundary directly during rollout collection for instant NomosWAM training.
"""

import os
import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from nomoswam.config import PROMPT, atomic, read
from nomoswam.data.samples import compose, context
from nomoswam.evaluation.client import Simulator
from nomoswam.evaluation.worker import Text, checked_reset
from nomoswam.orchestration import store
from nomoswam.semantic.rt_wam import DTYPE, LENGTH, REPLAN, REFERENCE, SHA, WEIGHTS, Codec, adapt, backbone, prefill, velocity

OFFICIAL_RT_JOB = "8f97cdb39fe54589"


class BatchDeployment:
    """Batched 3-camera FastWAM inference with bucketed CUDA Graphs for B in buckets."""

    def __init__(self, device, *, adapter_path=None, adapter_cfg=None, buckets=(1, 2, 4, 6)):
        self.codec = Codec()
        self.device = torch.device(device)
        self.buckets = tuple(sorted(set(buckets)))
        self.net = backbone(self.device)
        if adapter_path is not None:
            cfg = adapter_cfg or {"layers": 12, "rank": 16, "release": SHA[WEIGHTS]}
            if cfg.get("release", SHA[WEIGHTS]) != SHA[WEIGHTS]:
                raise ValueError("Mismatched FastWAM release hash")
            adapter = adapt(self.net, cfg)
            adapter.load_state_dict(torch.load(adapter_path, weights_only=True, map_location="cpu"))
            self.net.eval().requires_grad_(False)
        self.ts, self.dt = self.net.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=10, device=self.device, dtype=DTYPE
        )
        self._graphs = {}

    def _get_graph(self, bsz, latent_shape, text_shape):
        if bsz in self._graphs:
            return self._graphs[bsz]
        lat_buf = torch.empty((bsz, *latent_shape), device=self.device, dtype=DTYPE)
        q_buf = torch.empty((bsz, 14), device=self.device, dtype=DTYPE)
        ctx_buf = torch.empty((bsz, *text_shape), device=self.device, dtype=DTYPE)
        x_buf = torch.empty((bsz, LENGTH, 14), device=self.device, dtype=DTYPE)
        t_buf = torch.empty((bsz,), device=self.device, dtype=DTYPE)

        lat_buf.zero_()
        q_buf.zero_()
        ctx_buf.zero_()
        x_buf.zero_()
        t_buf.fill_(self.ts[0])

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(2):
                cache = prefill(self.net, lat_buf, q_buf, ctx_buf)
                velocity(self.net, cache, x_buf, t_buf)
            g_prefill = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_prefill, stream=stream):
                cache_buf = prefill(self.net, lat_buf, q_buf, ctx_buf)
            g_action = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_action, stream=stream):
                pred_buf = velocity(self.net, cache_buf, x_buf, t_buf)
        torch.cuda.current_stream().wait_stream(stream)
        entry = (g_prefill, g_action, lat_buf, q_buf, ctx_buf, x_buf, t_buf, pred_buf)
        self._graphs[bsz] = entry
        return entry

    @torch.inference_mode()
    def predict_batch(self, rgb_list, state_list, ctx_list, seed_list, return_latents=False):
        """Run batched VAE encode + bucketed CUDA-graph DiT denoising for B scenes."""
        n = len(rgb_list)
        bucket = next((b for b in self.buckets if b >= n), self.buckets[-1])
        if n > bucket:
            raise ValueError(f"Batch size {n} exceeds max bucket {bucket}")

        # 1. Batched Wan2.2 VAE encode (only on the real n frames; no wasted VAE compute on padding)
        rgb_np = np.stack(rgb_list, axis=0)  # (n, 384, 320, 3) uint8
        rgb_t = torch.from_numpy(rgb_np).to(self.device, dtype=DTYPE, non_blocking=True)
        rgb_t = rgb_t.permute(0, 3, 1, 2).unsqueeze(2).contiguous() * (2.0 / 255.0) - 1.0
        latents = self.net.vae.model.encode(rgb_t, self.net.vae.scale)  # (n, 48, 1, 24, 20) BF16

        q_np = np.stack([self.codec.normalize(s) for s in state_list], axis=0)
        q_t = torch.from_numpy(q_np).to(self.device, dtype=DTYPE, non_blocking=True)
        ctx_t = torch.stack(ctx_list, dim=0).to(self.device, dtype=DTYPE, non_blocking=True)

        # Exact per-episode deterministic noise identical to Deployment.__call__!
        noises = [
            torch.randn(1, LENGTH, 14, generator=torch.Generator().manual_seed(int(sd))) for sd in seed_list
        ]
        x_real = torch.cat(noises, dim=0).to(self.device, dtype=DTYPE, non_blocking=True)

        g_prefill, g_action, lat_buf, q_buf, ctx_buf, x_buf, t_buf, pred_buf = self._get_graph(
            bucket, latents.shape[1:], ctx_t.shape[1:]
        )

        # Pad tail slots with slot 0 so padded entries stay finite and well-conditioned
        lat_buf[:n].copy_(latents)
        q_buf[:n].copy_(q_t)
        ctx_buf[:n].copy_(ctx_t)
        x_cur = x_buf.clone()
        x_cur[:n].copy_(x_real)
        if n < bucket:
            lat_buf[n:].copy_(latents[:1].expand(bucket - n, -1, -1, -1, -1))
            q_buf[n:].copy_(q_t[:1].expand(bucket - n, -1))
            ctx_buf[n:].copy_(ctx_t[:1].expand(bucket - n, -1, -1))
            x_cur[n:].copy_(x_real[:1].expand(bucket - n, -1, -1))

        g_prefill.replay()
        for i in range(len(self.ts)):
            x_buf.copy_(x_cur)
            t_buf.fill_(self.ts[i])
            g_action.replay()
            x_cur.add_(pred_buf, alpha=float(self.dt[i]))

        pred_norm = x_cur[:n].float().cpu().numpy()
        cmds = [self.codec.decode(pred_norm[i]) for i in range(n)]
        for c in cmds:
            if c.shape != (LENGTH, 14) or not np.isfinite(c).all():
                raise FloatingPointError("Non-finite batched FastWAM action")
        if return_latents:
            return cmds, pred_norm, latents.cpu()
        return cmds, pred_norm, None


class BatchedInferenceServer:
    """Micro-batching server multiplexing L simulator lanes onto one BatchDeployment per GPU."""

    def __init__(self, deployment: BatchDeployment, max_batch: int = 6, wait_ms: float = 5.0):
        self.deployment = deployment
        self.max_batch = max_batch
        self.wait_s = wait_ms / 1000.0
        self._q = queue.Queue()
        self._stop = threading.Event()
        self._active_lock = threading.Lock()
        self._active_lanes = 0
        self.stats_batches = 0
        self.stats_items = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def register_lane(self):
        with self._active_lock:
            self._active_lanes += 1

    def unregister_lane(self):
        with self._active_lock:
            self._active_lanes = max(0, self._active_lanes - 1)

    def _loop(self):
        while not self._stop.is_set():
            try:
                first = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            if first is None:
                break
            batch = [first]
            deadline = time.monotonic() + self.wait_s
            while len(batch) < self.max_batch:
                with self._active_lock:
                    target = min(self.max_batch, max(1, self._active_lanes))
                if len(batch) >= target:
                    break
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    nxt = self._q.get(timeout=rem)
                    if nxt is None:
                        self._stop.set()
                        break
                    batch.append(nxt)
                except queue.Empty:
                    break

            rgb_l = [it["rgb"] for it in batch]
            st_l = [it["state"] for it in batch]
            ctx_l = [it["ctx"] for it in batch]
            sd_l = [it["seed"] for it in batch]
            need_lat = any(it["return_latent"] for it in batch)
            try:
                t0 = time.monotonic()
                cmds, norm_a, lats = self.deployment.predict_batch(
                    rgb_l, st_l, ctx_l, sd_l, return_latents=need_lat
                )
                ms = 1000.0 * (time.monotonic() - t0)
                self.stats_batches += 1
                self.stats_items += len(batch)
                for i, it in enumerate(batch):
                    it["result"] = (
                        cmds[i],
                        norm_a[i],
                        lats[i] if (need_lat and lats is not None) else None,
                        ms,
                        len(batch),
                    )
                    it["event"].set()
            except BaseException as exc:
                for it in batch:
                    it["error"] = exc
                    it["event"].set()

    def predict(self, images, state, ctx, seed, *, return_latent=False):
        item = {
            "rgb": compose(images, "robotwin"),
            "state": state,
            "ctx": ctx,
            "seed": seed,
            "return_latent": return_latent,
            "event": threading.Event(),
            "result": None,
            "error": None,
        }
        self._q.put(item)
        item["event"].wait()
        if item["error"] is not None:
            raise item["error"]
        return item["result"]

    def close(self):
        self._stop.set()
        self._q.put(None)
        self._thread.join(timeout=5.0)


def load_archived_starts(job_id=OFFICIAL_RT_JOB, *, tasks=None, suites=None, trials=None):
    """Load verified expert-feasible RoboTwin starts from official job 8f97cdb39fe54589."""
    eps = store.episodes(job_id)
    out = []
    task_set = set(tasks) if tasks is not None else None
    suite_set = set(suites) if suites is not None else None
    trial_set = set(trials) if trials is not None else None
    for r in eps:
        if task_set is not None and r["task"] not in task_set:
            continue
        if suite_set is not None and r["suite"] not in suite_set:
            continue
        if trial_set is not None and r["trial"] not in trial_set:
            continue
        out.append(
            {
                "task": r["task"],
                "suite": r["suite"],
                "trial": int(r["trial"]),
                "scene_seed": int(r["scene_seed"]),
                "instruction": r["instruction"],
                "initial_hash": r["initial_hash"],
                "limit": int(r["limit"]),
                "ref_success": bool(r["success"]),
            }
        )
    # Group contiguously by (task, suite, trial) so SAPIEN keeps task meshes/planners warm
    out.sort(key=lambda x: (x["task"], x["suite"], x["trial"]))
    return out


def preload_text_cache(instructions):
    """Pre-load T5 context tensors from disk (falling back to CPU T5 only on cache miss)."""
    unique = sorted(set(instructions))
    cache = {}
    missing = []
    for inst in unique:
        prompt = PROMPT.format(task=inst)
        try:
            cache[inst] = context("robotwin", prompt)
        except FileNotFoundError:
            missing.append(inst)
    if missing:
        enc = Text("cpu")
        for inst in missing:
            cache[inst] = enc("robotwin", inst)
    return cache


def evaluate_shard_on_gpu(
    gpu_id: int,
    assigned_cases: list,
    out_dir: Path,
    *,
    adapter_path=None,
    adapter_cfg=None,
    lanes: int = 6,
    batch_wait_ms: float = 5.0,
    record_rollout_dir: Path = None,
    verify_initial_hash: bool = True,
    extra_seed_offset: int = 0,
):
    """Run all assigned RoboTwin episodes on one GPU using L parallel SAPIEN lanes + batched inference."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if record_rollout_dir is not None:
        record_rollout_dir = Path(record_rollout_dir)
        record_rollout_dir.mkdir(parents=True, exist_ok=True)

    pending = [
        c
        for c in assigned_cases
        if not (out_dir / f"{c['task']}__{c['suite']}__{c['trial']:03d}.json").is_file()
    ]
    if not pending:
        return {"gpu": gpu_id, "done": 0, "skipped": len(assigned_cases)}

    # Group pending episodes by (task, suite) into dynamic work chunks (size <= 4) so lanes keep
    # SAPIEN task assets warm across consecutive trials while eliminating tail stragglers!
    groups = defaultdict(list)
    for c in pending:
        groups[(c["task"], c["suite"])].append(c)
    ordered_groups = sorted(
        groups.values(), key=lambda g: (-g[0]["limit"], -len(g), g[0]["task"], g[0]["suite"])
    )
    work_q = queue.Queue()
    n_lanes = min(lanes, len(pending))
    chunk_sz = max(1, min(4, len(pending) // max(n_lanes * 2, 1)))
    for g in ordered_groups:
        for i in range(0, len(g), chunk_sz):
            work_q.put(g[i : i + chunk_sz])

    text_cache = preload_text_cache([c["instruction"] for c in pending])
    buckets = tuple(b for b in (1, 2, 4, 6, 8) if b <= max(n_lanes, 1))
    if n_lanes not in buckets:
        buckets = tuple(sorted(set((*buckets, n_lanes))))

    t0 = time.monotonic()
    dep = BatchDeployment(
        "cuda:0", adapter_path=adapter_path, adapter_cfg=adapter_cfg, buckets=buckets
    )
    server = BatchedInferenceServer(dep, max_batch=n_lanes, wait_ms=batch_wait_ms)
    recycle_lock = threading.Lock()
    done_count = [0]
    done_lock = threading.Lock()

    def run_lane(lane_idx):
        server.register_lane()
        sim = Simulator("robotwin")
        try:
            while True:
                try:
                    cases = work_q.get_nowait()
                except queue.Empty:
                    break
                for c in cases:
                    task, suite, trial = c["task"], c["suite"], c["trial"]
                    out_file = out_dir / f"{task}__{suite}__{trial:03d}.json"
                    if out_file.is_file():
                        continue
                    cfg = {
                        "suite": suite,
                        "task": task,
                        "trial": trial,
                        "dev": False,
                        "fast_eval": True,
                        "instruction": "unseen",
                        "scene_seed": c["scene_seed"],
                        "fixed_prompt": c["instruction"],
                        "settle": None,
                        "limit": c["limit"],
                    }
                    expected = None
                    if verify_initial_hash and c.get("initial_hash"):
                        expected = {
                            "scene_seed": c["scene_seed"],
                            "instruction": c["instruction"],
                            "initial_hash": c["initial_hash"],
                        }
                    ep_t0 = time.monotonic()
                    obs, ident, retries = checked_reset(sim, cfg, expected)
                    ctx = text_cache[ident["instruction"]]
                    t = 0
                    limit = int(obs["limit"])
                    latencies = []
                    batch_sizes = []
                    rec_latents = []
                    rec_states = []
                    rec_actions_norm = []
                    rec_valid = []

                    while t < limit:
                        cmd, a_norm, lat, ms, bsz = server.predict(
                            obs["images"],
                            obs["state"],
                            ctx,
                            ident["scene_seed"] + t + extra_seed_offset,
                            return_latent=(record_rollout_dir is not None),
                        )
                        latencies.append(round(ms, 2))
                        batch_sizes.append(bsz)
                        n_exec_req = min(REPLAN, limit - t)
                        if record_rollout_dir is not None:
                            rec_latents.append(lat)  # (48, 1, 24, 20) BF16 CPU
                            rec_states.append(dep.codec.normalize(obs["state"]))
                            rec_actions_norm.append(a_norm.astype(np.float32))
                        obs = sim.request("advance", {"actions": cmd[:n_exec_req], "stride": n_exec_req})
                        executed = int(obs["executed"])
                        if record_rollout_dir is not None:
                            v_mask = np.arange(LENGTH) < min(LENGTH, executed)
                            rec_valid.append(v_mask)
                        t += executed
                        if obs["done"]:
                            break

                    # Record final latent on terminal boundary if collecting rollouts
                    if record_rollout_dir is not None and len(rec_latents) >= 1:
                        _, _, lat_end, _, _ = server.predict(
                            obs["images"],
                            obs["state"],
                            ctx,
                            ident["scene_seed"] + t + extra_seed_offset,
                            return_latent=True,
                        )
                        rec_latents.append(lat_end)
                        lat_stack = torch.stack(rec_latents, dim=0)  # (K+1, 48, 1, 24, 20) BF16
                        rollout_file = record_rollout_dir / f"{task}__{suite}__{trial:03d}.pt"
                        tmp_r = rollout_file.with_suffix(f".{os.getpid()}.tmp")
                        torch.save(
                            {
                                "task": task,
                                "suite": suite,
                                "trial": trial,
                                "instruction": ident["instruction"],
                                "scene_seed": ident["scene_seed"],
                                "latents": lat_stack,
                                "q": torch.from_numpy(np.stack(rec_states, axis=0)),
                                "a": torch.from_numpy(np.stack(rec_actions_norm, axis=0)),
                                "valid": torch.from_numpy(np.stack(rec_valid, axis=0)),
                                "success": bool(obs["success"]),
                                "steps": t,
                            },
                            tmp_r,
                        )
                        tmp_r.replace(rollout_file)

                    row = {
                        "task": task,
                        "suite": suite,
                        "trial": trial,
                        "identity": ident,
                        "success": bool(obs["success"]),
                        "steps": t,
                        "limit": limit,
                        "reset_retries": retries,
                        "elapsed_s": round(time.monotonic() - ep_t0, 2),
                        "mean_batch": round(float(np.mean(batch_sizes)), 2) if batch_sizes else 1.0,
                        "mean_step_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
                    }
                    atomic(out_file, row)
                    with done_lock:
                        done_count[0] += 1
                        dc = done_count[0]
                    if dc % 10 == 0 or dc == len(pending):
                        print(
                            f"[RT-FAST GPU {gpu_id}] {dc}/{len(pending)} "
                            f"({task}/{suite}/{trial} succ={row['success']} {row['elapsed_s']}s B={row['mean_batch']})",
                            flush=True,
                        )

                    # Safe VRAM check: recycle SAPIEN process only if free VRAM drops below 6 GiB
                    with recycle_lock:
                        free_b, _ = torch.cuda.mem_get_info()
                        if free_b < 6 * 2**30:
                            sim.close()
                            sim = Simulator("robotwin")
        finally:
            server.unregister_lane()
            sim.close()

    try:
        with ThreadPoolExecutor(max_workers=n_lanes) as pool:
            futs = [pool.submit(run_lane, i) for i in range(n_lanes)]
            for f in futs:
                f.result()
    finally:
        server.close()

    elapsed = time.monotonic() - t0
    avg_b = server.stats_items / max(server.stats_batches, 1)
    print(
        f"[RT-FAST GPU {gpu_id}] Finished {len(pending)} eps in {elapsed:.1f}s "
        f"({len(pending)/max(elapsed/60.0, 1e-6):.1f} eps/min, avg_batch={avg_b:.2f})",
        flush=True,
    )
    return {
        "gpu": gpu_id,
        "done": len(pending),
        "elapsed_s": round(elapsed, 2),
        "avg_batch": round(avg_b, 2),
    }
