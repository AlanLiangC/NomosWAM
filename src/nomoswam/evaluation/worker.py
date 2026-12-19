"""One CUDA device per worker. Every rollout goes through the actual simulator."""

import hashlib
import os
import sys
import time
from collections import deque
from contextlib import closing, nullcontext
from functools import lru_cache
from threading import Lock

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

from nomoswam.config import BENCH, EVAL, MODEL, PROMPT, RUNS, atomic
from nomoswam.data.samples import compose, context, normalize, text_file
from nomoswam.evaluation.client import Simulator, scene
from nomoswam.models.prepare import encode, encoder
from nomoswam.orchestration import store


def pretrained_init():
    # Restricted to the evaluation subprocess. Wan loads the pinned video/VAE
    # and text weights. Nomos.restore validates all action and adapter keys.
    if os.getenv("NOMOS_FAST_EVAL_LOAD", "1") != "1":
        return nullcontext()
    from transformers.modeling_utils import no_init_weights

    return no_init_weights()


# A worker owns one GPU. Simulators run concurrently, but both policies
# must share a single inference lane and must not share autocast temporaries.
_inference = Lock()


class Policy:
    def __init__(self, entry, gate=False, *, device="cuda:0"):
        meta, folder = entry
        self.stats, self.bench = meta["stats"], meta["benchmark"]
        self.semantic = meta["variant"] == "Semantic"
        self.device = torch.device(device)
        if self.semantic:
            if "wam_policy" in meta:
                from nomoswam.semantic.rt_wam import LENGTH, REPLAN, Deployment

                if self.bench != "robotwin":
                    raise ValueError("Three-camera policy requires RoboTwin")
                self.scorer = None
                self.forecast, self.replan = LENGTH, REPLAN
                self.wam = Deployment(self.device, meta, folder)
                self.net, self.codec = self.wam.net, self.wam.codec
                return
            from nomoswam.semantic.model import Policy as JointPolicy

            self.scorer = None
            weights = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
            if "effect_policy" in meta:
                from nomoswam.semantic.effect import EffectPolicy

                self.net = EffectPolicy(**meta["effect_policy"])
                if self.bench == "robotwin":
                    from nomoswam.semantic.rt_data import JointCodec

                    self.codec = JointCodec(self.stats, **meta["joint_codec"])
                    self.execution = meta.get("execution", "chunk")
                    if self.execution not in ("chunk", "overlap") or (
                        self.execution == "overlap" and self.codec.spacing != 2
                    ):
                        raise ValueError("Unsupported RoboTwin execution mode")
            else:
                self.net = JointPolicy(centered="language.center" in weights)
            self.net.load_state_dict(weights)
            self.net.to(self.device, memory_format=torch.channels_last).eval()
            return

        from nomoswam.models.bridge import merge
        from nomoswam.models.nomos import create

        with pretrained_init():
            net = create(self.bench, meta["variant"], str(self.device), inference=True)
        net.restore(torch.load(folder / "policy.pt", map_location="cpu", weights_only=True, mmap=True))
        self.scorer = net.eval() if gate else None
        if not gate:
            merge(net.core.video_expert)
        self.net = net.core.eval()

    @torch.inference_mode()
    def __call__(self, image, state, ctx, seed, *, history=None):
        if self.semantic:
            from nomoswam.semantic.feedback import commands
            from nomoswam.semantic.frames import HORIZON
            from nomoswam.semantic.model import sentence

            if not np.isfinite(state).all():
                raise FloatingPointError("Non-finite proprioception")
            if self.bench == "robotwin":
                from nomoswam.semantic.rt_policy import predict

                with _inference:
                    if hasattr(self, "wam"):
                        return self.wam(image, state, ctx, seed)
                    return predict(
                        self.net, self.codec, image, state, sentence(ctx), seed, self.device, history
                    )
            with _inference:
                p = normalize(state, self.stats["state"], "libero")
                rgb = torch.as_tensor(np.stack(np.split(image, 2, axis=1)), device=self.device)[None]
                noise = torch.randn(
                    (1, HORIZON, 7),
                    generator=torch.Generator(self.device).manual_seed(seed),
                    device=self.device,
                )
                text = sentence(ctx).to(self.device)[None]
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda", cache_enabled=False
                ):
                    out = self.net(rgb, torch.as_tensor(p, device=self.device)[None], text, noise)[0]
                action = commands(out.float().cpu().numpy(), self.stats)
                if not np.isfinite(action).all():
                    raise FloatingPointError("Non-finite semantic policy action")
                return action

        x = torch.from_numpy(image).permute(2, 0, 1).float() / 127.5 - 1
        p = normalize(state, self.stats["state"], self.bench)
        out = self.net.infer_action(
            None,
            x,
            32,
            proprio=torch.from_numpy(p),
            context=ctx,
            context_mask=torch.ones(len(ctx), dtype=torch.bool),
            num_inference_steps=MODEL["action_steps"],
            sigma_shift=1.0,
            seed=seed,
        )["action"].numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError("Non-finite policy action")
        action = normalize(out, self.stats["action"], self.bench, True)
        if self.bench == "libero":
            action[:, 6] = np.where(action[:, 6] > 0.5, -1.0, 1.0)
        return action


class Text:
    def __init__(self, device="cpu"):
        self.t5 = None
        self.device = device

    def __call__(self, bench, instruction):
        prompt = PROMPT.format(task=instruction)
        try:
            return context(bench, prompt)
        except FileNotFoundError:
            # Novel instructions are encoded once. Never substitute the empty prompt.
            if self.t5 is None:
                with pretrained_init():
                    self.t5 = encoder(self.device)
            dst = text_file(bench, prompt, True)
            dst.parent.mkdir(exist_ok=True, parents=True)
            tmp = dst.with_suffix(f".{os.getpid()}.tmp")
            torch.save(encode(prompt, self.t5, self.device), tmp)
            tmp.replace(dst)
            return context(bench, prompt)


def initial(obs):
    x = np.r_[obs["state"], obs["scene_state"]]
    if not np.isfinite(x).all():
        raise ValueError("Simulator reset produced an invalid scene")
    return hashlib.sha256(np.rint(x * 1e4).astype("<i8").tobytes()).hexdigest()


def publish(base, rank, arm, image, progress):
    file = base / f"{rank}-{arm}.jpg"
    temp = file.with_suffix(".tmp")
    Image.fromarray(image).save(temp, "JPEG", quality=86)
    temp.replace(file)
    atomic(file.with_suffix(".json"), progress)


def check_terminal_pair(sim, c, ep, states, actions, frames, ctx, policy, folder):
    """Replay the prefix, then hold for 32 steps. Only actual failures count as negatives."""
    from nomoswam.evaluation.probe import write_video
    from nomoswam.training.semantic import score_clip

    obs = sim.request("reset", {**c, "scene_seed": ep["scene_seed"], "fixed_prompt": ep["instruction"]})
    if initial(obs) != ep["initial_hash"] or obs["instruction"] != ep["instruction"]:
        raise ValueError("Semantic pair reset mismatch")
    for a in actions[:-32]:
        obs = sim.request("step", np.array(a, np.float32))
        if obs["done"]:
            return
    if not np.allclose(states[-33], obs["state"], atol=1e-4) or not np.allclose(
        compose(obs["images"], policy.bench), frames[0], atol=1
    ):
        return
    hold = obs["state"].copy()
    if policy.bench == "libero":
        hold = np.zeros(7, np.float32)
        hold[-1] = actions[-33][-1] if len(actions) > 32 else -1.0
    control = [frames[0]]
    for k in range(1, 33):
        obs = sim.request("step", hold)
        if obs["success"] or (obs["done"] and k < 32):
            return
        if k % 4 == 0:
            control.append(compose(obs["images"], policy.bench))
    real = list(frames)[::4]
    pos = score_clip(policy.scorer, real, ctx)
    neg = score_clip(policy.scorer, control, ctx)
    ep.update(semantic_win=int(pos > neg), semantic_success_score=pos, semantic_hold_score=neg)
    write_video(folder / "semantic.mp4", np.stack(real), np.stack(control))


def checked_reset(sim, cfg, expected):
    """Retry a nondeterministic reset before inference, never reroll an outcome."""
    # Even one 8-bit channel at a single wrist pixel can vary across EGL renders.
    # Require an exact match, allowing extra renders only for observation-only drift.
    for attempt in range(32):
        obs = sim.request("reset", dict(cfg, rebuild=True) if attempt else cfg)
        if "render_size" in cfg and (
            obs["render_size"] != cfg["render_size"]
            or obs["instruction"] != cfg["language"]
            or obs["scene_seed"] != cfg["scene_seed"]
        ):
            raise ValueError("Unexpected LIBERO camera, language or seed")
        digest = initial(obs)
        identity = {
            "initial_hash": digest,
            "scene_seed": obs["scene_seed"],
            "instruction": obs["instruction"],
        }
        if "render_size" in cfg:
            identity.update({k: obs[k] for k in ("render_size", "layout_hash", "observation_hash")})
        if expected is None or all(expected[k] == v for k, v in identity.items()):
            return obs, identity, attempt
        if "render_size" not in cfg:
            break
        different = [k for k, v in identity.items() if v != expected[k]]
        print(
            "Initial mismatch",
            cfg["task"],
            cfg["trial"],
            different,
            attempt + 1,
            flush=True,
        )
        if attempt >= 2 and different != ["observation_hash"]:
            break
    raise ValueError("Could not reproduce requested initial state")


def rollout(j, idx, c, sim, policy, text, rank, ref, *, preview=True):
    bench = policy.bench
    jid = j["id"]
    eid = f"{jid}-{idx:05d}"
    arm = "AB"[idx % len(j["checkpoints"])]
    base = RUNS / "evaluations" / jid
    folder = base / eid
    folder.mkdir(exist_ok=True, parents=True)
    if rank == 0 and preview:
        store.update(jid, current=f"{c['suite']} · {c['task']} · {c['trial'] + 1} · {arm}")
    if ref:
        c = {**c, "fixed_prompt": ref["instruction"], "scene_seed": ref["scene_seed"]}
    started = time.monotonic()
    obs, identity, retries = checked_reset(sim, c, ref)
    ep = {
        "id": eid,
        "job": jid,
        "arm": arm,
        "suite": c["suite"],
        "task": c["task"],
        "trial": c["trial"],
        **identity,
        "reset_retries": retries,
        "expert_restarts": obs.get("expert_restarts", 0),
        "limit": int(obs["limit"]),
        "fps": BENCH[bench]["fps"],
        "reset_s": time.monotonic() - started,
    }
    ctx = text(bench, ep["instruction"])
    trace_extra = {}
    if policy.semantic:
        from .fast_libero import execute

        def show(image, progress):
            publish(base, rank, arm, image, progress)

        obs, states, actions, latency, video_steps = execute(
            sim, policy, ctx, obs, ep, folder, j.get("video_stride", 1), show if preview else None
        )
        trace_extra = {"video_steps": video_steps}
        if bench == "libero":
            trace_extra["render_size"] = ep["render_size"]
    else:
        actions, states, latency = [], [], []
        terminal = deque(maxlen=33)
        height, width = BENCH[bench]["size"]
        video = imageio_ffmpeg.write_frames(
            str(folder / "video.mp4"),
            (width, height),
            fps=ep["fps"],
            codec="libx264",
            quality=7,
            macro_block_size=1,
            ffmpeg_log_level="error",
            output_params=["-threads", "2", "-movflags", "+faststart"],
        )
        video.send(None)
        last = 0
        try:
            for step in range(ep["limit"]):
                image = compose(obs["images"], bench)
                if policy.scorer is not None:
                    terminal.append(image)
                video.send(np.ascontiguousarray(image))
                if time.monotonic() - last > 0.12 or step == 0:
                    publish(base, rank, arm, image, {**ep, "step": step, "latency": latency[-1:]})
                    last = time.monotonic()
                off = step % EVAL[bench]["replan"]
                if not off:
                    if store.job(jid)["state"] != "running":
                        raise InterruptedError("Cancelled")
                    start = time.perf_counter()
                    chunk = policy(image, obs["state"], ctx, ep["scene_seed"] + step)
                    latency.append(round(1000 * (time.perf_counter() - start), 3))
                a = chunk[off]
                states.append(obs["state"].tolist())
                actions.append(a.tolist())
                obs = sim.request("step", a)
                if obs["done"]:
                    break
            video.send(compose(obs["images"], bench))
        finally:
            video.close()
        states.append(obs["state"].tolist())
    atomic(
        folder / "trace.json",
        {"states": states, "actions": actions, "latency": latency, "fps": ep["fps"], **trace_extra},
    )
    rough = float(np.abs(np.diff(actions, n=2, axis=0)).mean()) if len(actions) > 2 else None
    if obs["success"]:
        idxs = np.linspace(0, len(states) - 1, 16).round().astype(int)
        stats = policy.stats["state"]
        std = np.maximum(stats["std"], 1e-5)
        path = (np.asarray(states)[idxs] - np.asarray(states)[0]) / std
        ep["path"] = np.round(path, 5).tolist()
        if policy.scorer is not None and len(actions) >= 32:
            terminal.append(compose(obs["images"], bench))
            check_terminal_pair(sim, c, ep, states, actions, terminal, ctx, policy, folder)
    ep.update(
        success=bool(obs["success"]),
        steps=len(actions),
        latency=latency,
        roughness=rough,
        final_state=states[-1],
        elapsed_s=time.monotonic() - started,
        completed=time.time(),
    )
    store.record(jid, idx, ep)
    print(eid, ep["task"], ep["steps"], ep["success"], flush=True)
    return ep


def main(jid, rank, world):
    j = store.job(jid)
    reg = store.models()
    n = len(j["checkpoints"])
    completed = {r["id"]: r for r in store.episodes(jid)}
    starts = {}
    if j.get("reference"):
        # Reproduce the archived reset before acting. Read only identifying fields.
        fields = (
            "scene_seed",
            "instruction",
            "initial_hash",
            "render_size",
            "layout_hash",
            "observation_hash",
        )
        starts = {
            (r["suite"], r["task"], r["trial"]): {k: r[k] for k in fields}
            for r in store.episodes(j["reference"])
        }
        if len(starts) != j["total"] or n != 1:
            raise ValueError("Incomplete LIBERO scene reference")
    if j["benchmark"] == "libero" and any(
        not r.get("layout_hash") or not r.get("observation_hash") for r in completed.values()
    ):
        raise ValueError("Legacy scenes cannot be resumed safely. Start a new evaluation.")

    def needs_gate(meta):
        return (
            j["auto"]
            and j["preset"] == "dev"
            and meta["stage"] == 1
            and meta.get("semantic_gate")
            and meta["validation"].get("gate", {}).get("passed")
        )

    policies = [Policy(reg[x], needs_gate(reg[x][0])) for x in j["checkpoints"]]
    semantic = all(p.semantic for p in policies)
    two_wam = sum(hasattr(p, "wam") for p in policies) == 2
    encoder = Text("cuda" if semantic and j["benchmark"] == "robotwin" and not two_wam else "cpu")

    @lru_cache(maxsize=64)
    def text(benchmark, instruction):
        # Parallel scenes can request unseen instructions at the same time.
        with _inference:
            return encoder(benchmark, instruction)

    def evaluate(sim, i, preview):
        suite, task = j["cases"][i // j["trials"]]
        c = scene(j, suite, task, i % j["trials"])
        ref = starts[(suite, task, c["trial"])] if starts else None
        for side, policy in enumerate(policies):
            idx = i * n + side
            row = completed.get(f"{jid}-{idx:05d}")
            if row is None:
                row = rollout(j, idx, c, sim, policy, text, rank, ref, preview=preview)
            elif row.get("render_size", 256) != j.get("render_size", 256):
                raise ValueError("Cannot resume across camera protocols")
            ref = row

    if semantic:
        from .fast_libero import parallel

        parallel(j, rank, world, completed, policies, text, evaluate, initial)
    else:
        with closing(Simulator(j["benchmark"], [s for s, t in j["cases"]])) as sim:
            for i in range(rank, len(j["cases"]) * j["trials"], world):
                evaluate(sim, i, True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
