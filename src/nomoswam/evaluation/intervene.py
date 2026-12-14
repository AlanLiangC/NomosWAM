"""Matched development-only simulator interventions. No training or test resets."""

import re
from collections import deque
from contextlib import closing

import imageio_ffmpeg
import numpy as np
import torch

from nomoswam.config import BENCH, EVAL, RUNS, read
from nomoswam.data.manifest import task_labels
from nomoswam.data.samples import compose, normalize
from nomoswam.objectives import flow
from nomoswam.training.semantic import paired_noise, score_clip

from .probe import write_video
from .worker import Text, initial


def contrasting_prompt(bench, task, instruction):
    if task in {"place_a2b_left", "place_a2b_right"}:
        side = task.rsplit("_", 1)[1]
        wrong = "right" if side == "left" else "left"
        result, n = re.subn(
            r"\b" + side + r"(?= (?:side )?of\b)", wrong, instruction, count=1, flags=re.IGNORECASE
        )
        if n:
            return result
    labels = task_labels(bench)
    if task in ("libero_goal/3", "libero_goal/4"):
        return labels["libero_goal/4" if task.endswith("3") else "libero_goal/3"]
    return next(v for k, v in labels.items() if k != task and v != instruction)


def task_result(clips, margin):
    pos = [c for c in clips if c["success"] and c["score"] is not None]
    neg = [c for c in clips if not c["success"] and c["score"] is not None]
    pairs = [int(x["score"] > y["score"]) for x in pos for y in neg]
    paths = [c["path"] for c in pos]
    return {
        "success_count": sum(int(c["success"]) for c in clips),
        "coverage": sum(int(c["success"]) for c in clips) / len(clips),
        "acceptance": float(np.mean([x["score"] >= margin for x in pos]))
        if margin is not None and len(pos) > 1
        else None,
        "ranking": float(np.mean(pairs)) if pairs else None,
        "pairs": len(pairs),
        "diversity": float(np.sqrt(2 * np.var(paths, axis=0, ddof=1).mean()))
        if len(paths) > 1
        else None,
    }


def gradient_win(a, b):
    if a["success"] != b["success"]:
        return float(a["success"])
    if a["progress"] is None or abs(a["progress"] - b["progress"]) < 1e-4:
        return None
    return float(a["progress"] > b["progress"])


def near_miss(sim, reset, reference, bench, scores, dest, states, frames):
    """Find a verified miss at the original completion time with a short frozen suffix."""
    actions = np.asarray(reference["actions"], np.float32)
    for delay in (1, 4, 8, 16, 32):
        obs = reset()
        tail = deque([compose(obs["images"], bench)], maxlen=33)
        altered = actions.copy()
        for j in range(len(altered)):
            if j == len(actions) - delay:
                if not np.allclose(obs["state"], states[j], atol=1e-4) or not np.allclose(
                    tail[-1], frames[-delay - 1], atol=1
                ):
                    break
                hold = obs["state"].copy()
                if bench == "libero":
                    hold = np.zeros(7, np.float32)
                    hold[-1] = actions[j - 1, -1] if j else -1.0
                altered[j:] = hold
            obs = sim.request("step", altered[j])
            tail.append(compose(obs["images"], bench))
            if obs["done"]:
                break
        if obs["success"] or len(tail) < 33 or j + 1 != len(actions) or not np.any(altered != actions):
            continue
        clip = np.stack(list(tail)[::4])
        name = "near-miss.mp4"
        write_video(dest / name, clip)
        return dict(
            file=name,
            label=f"末尾保持 {delay} 步",
            controlled=True,
            reference=reference["label"],
            actions=altered[-32:].tolist(),
            success=False,
            **scores(tail),
        )
    return None


def examine(net, meta, sim, scene, mode, prefix, dest, seed):
    bench, task = meta["benchmark"], scene["task"]
    stats = meta["stats"]
    if mode == "gradient" and net.kind == "none":
        raise ValueError("Gradient probe requires action conditioning")
    net.set_stage(2)
    obs = sim.request("reset", scene)
    sid = initial(obs)
    scene.update(fixed_prompt=obs["instruction"], scene_seed=obs["scene_seed"])
    text = Text()
    ctx = text(bench, obs["instruction"])
    wrong = contrasting_prompt(bench, task, obs["instruction"])
    bad = text(bench, wrong)
    horizon = obs["limit"]
    margins = RUNS / "experiments" / meta["experiment"] / "margins.json"
    margin = read(margins)["margins"][task] if margins.is_file() else None
    report = {
        "mode": mode,
        "checkpoint": meta["id"],
        "seed": seed,
        "prefix": prefix,
        "scene": scene,
        "initial_hash": sid,
        "contrast": wrong,
        "margin": margin,
        "clips": [],
    }
    clips = report["clips"]
    replan = EVAL[bench]["replan"]

    def reset():
        o = sim.request("reset", scene)
        if initial(o) != sid or o["instruction"] != scene["fixed_prompt"]:
            raise ValueError("Probe initial state or prompt changed")
        return o

    def propose(o, key):
        img = compose(o["images"], bench)
        first = net.latent(
            {"video": torch.from_numpy(img).permute(2, 0, 1)[None, :, None].float() / 127.5 - 1}
        )
        state = normalize(o["state"], stats["state"], bench)
        fn, _ = net.field(first, {"context": ctx[None], "proprio": torch.from_numpy(state)[None]})
        torch.manual_seed(key)
        x = torch.randn((1, 32, BENCH[bench]["action_dim"]), device=first.device, dtype=first.dtype)
        return first, flow.integrate(x, net.core.infer_action_scheduler, net.cfg["action_steps"], 0, fn)

    def commands(a):
        raw = normalize(a[0].float().cpu().numpy(), stats["action"], bench, True)
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite actions")
        if bench == "libero":
            raw[:, 6] = np.where(raw[:, 6] > 0.5, -1.0, 1.0)
        return raw

    def scores(frames):
        if len(frames) != 33:
            return {"score": None, "wrong_score": None}
        clip = list(frames)[::4]
        return {"score": score_clip(net, clip, ctx), "wrong_score": score_clip(net, clip, bad)}

    if mode == "equivalence":
        # Change only the policy sampling seed. Every trial keeps the exact reset.
        h, w = BENCH[bench]["size"]
        reference = None
        for i in range(8):
            if i:
                obs = reset()
            key = seed + i * 100000
            name = f"sample-{i}.mp4"
            tail = deque(maxlen=33)
            states, actions = [], []
            with closing(
                imageio_ffmpeg.write_frames(
                    str(dest / name),
                    (w, h),
                    fps=BENCH[bench]["fps"],
                    codec="libx264",
                    macro_block_size=1,
                    ffmpeg_log_level="error",
                    output_params=["-threads", "2"],
                )
            ) as out:
                out.send(None)
                for k in range(horizon):
                    tail.append(compose(obs["images"], bench))
                    out.send(tail[-1])
                    if k % replan == 0:
                        chunk = commands(propose(obs, key + k)[1])
                    action = chunk[k % replan]
                    states.append(obs["state"])
                    actions.append(action.tolist())
                    obs = sim.request("step", action)
                    if obs["done"]:
                        break
                tail.append(compose(obs["images"], bench))
                out.send(tail[-1])
                states.append(obs["state"])
            idx = np.linspace(0, len(states) - 1, 16).round().astype(int)
            path = (np.asarray(states)[idx] - states[0]) / np.maximum(stats["state"]["std"], 1e-5)
            clips.append(
                dict(
                    file=name,
                    label=f"采样 {i + 1}",
                    actions=actions,
                    policy_seed=key,
                    success=obs["success"],
                    path=path.tolist(),
                    **scores(tail),
                )
            )
            if reference is None and clips[-1]["success"] and clips[-1]["score"] is not None:
                reference = clips[-1], states, tail
        report.update(task_result(clips, margin))
        if reference:
            item, states, tail = reference
            alt = near_miss(sim, reset, item, bench, scores, dest, states, tail)
            if alt:
                report["near_win"] = int(item["score"] > alt["score"])
                clips.append(alt)
        return report

    if prefix + 32 > horizon:
        raise ValueError("Intervention exceeds episode budget")
    history = []
    for k in range(prefix):
        if k % replan == 0:
            chunk = commands(propose(obs, seed + k)[1])
        history.append(chunk[k % replan])
        obs = sim.request("step", history[-1])
        if obs["done"]:
            raise ValueError("Task completed before the requested prefix")
    start = obs["state"].copy()
    first, base = propose(obs, seed + prefix)
    proposals = [("original", base)]
    torch.manual_seed(seed + 723)
    noise = torch.randn_like(first.expand(-1, -1, 2, -1, -1))
    if mode == "gradient":
        with torch.enable_grad():
            a = base.detach().float().requires_grad_(True)
            imagined = net.imagine(first, net.move(a), net.cfg["backprop_steps"], noise)
            g, _, _ = net.semantic_gradient(
                first, imagined, net.move(ctx[None]), noise=paired_noise(net, imagined, 2026)
            )
            (ga,) = torch.autograd.grad(imagined, a, g)
        norm = ga.square().mean().sqrt().item()
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid action direction")
        delta = 0.02 * ga / norm
        report["gradient_rms"] = norm
        proposals.extend([("improve", base.float() - delta), ("reverse", base.float() + delta)])
    for idx, (label, proposal) in enumerate(proposals):
        if idx:
            obs = reset()
            for action in history:
                obs = sim.request("step", action)
                if obs["done"]:
                    raise ValueError("Non-reproducible prefix")
            if not np.allclose(start, obs["state"], atol=1e-4):
                raise ValueError("Non-reproducible intervention state")
        actions = commands(proposal)
        frames = [compose(obs["images"], bench)]
        for k, action in enumerate(actions, 1):
            obs = sim.request("step", action)
            frames.append(compose(obs["images"], bench))
            if obs["done"]:
                break
        progress = sim.request("progress", task)["progress"]
        row = dict(
            file=label + ".mp4",
            label=label,
            actions=actions[:k].tolist(),
            success=obs["success"],
            progress=progress,
            paired=net.kind != "none",
            **scores(frames),
        )
        real = np.stack((frames + [frames[-1]] * (33 - len(frames)))[::4])
        pred = None
        if row["paired"]:
            f = net.imagine(first, net.move(proposal), noise=noise)
            v = net.core.vae
            x = v.model.decode(torch.cat((first, f), 2), v.scale)
            pred = ((x[0].float().permute(1, 2, 3, 0) + 1) * 127.5).clamp(0, 255).byte().cpu().numpy()
        write_video(dest / row["file"], real, pred)
        clips.append(row)
    if mode == "gradient":
        report["direction_win"] = gradient_win(clips[1], clips[2])
    if clips[0]["success"] and clips[0]["score"] is not None:
        report["prompt_win"] = int(clips[0]["score"] > clips[0]["wrong_score"])
    return report
