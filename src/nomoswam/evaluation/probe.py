"""Paired interventions in a development scene. This is a diagnostic, never a task score."""

from contextlib import closing

import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F

from nomoswam.config import BENCH, RUNS, atomic
from nomoswam.data.manifest import tasks
from nomoswam.data.samples import compose, normalize
from nomoswam.evaluation.client import Simulator, scene
from nomoswam.evaluation.worker import initial
from nomoswam.models.nomos import diagnostic_model
from nomoswam.orchestration.store import lease, models


def interventions(bench, state):
    """Opposite Cartesian deltas in LIBERO or opposite joint target ramps in RoboTwin."""
    for sign in (-1, 0, 1):
        if bench == "libero":
            actions = np.zeros((32, 7), np.float32)
            actions[:, 0] = sign * 0.2
            actions[:, -1] = 1.0
        else:
            actions = np.tile(state, (32, 1))
            actions[:, 0] += sign * np.linspace(0, 0.2, 32)
        yield actions


def write_video(file, real, pred=None):
    h = real.shape[1]
    frames = real if pred is None else np.concatenate([real, pred], axis=2)
    with closing(
        imageio_ffmpeg.write_frames(
            str(file),
            (frames.shape[2], h),
            fps=4,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_log_level="error",
        )
    ) as out:
        out.send(None)
        for frame in frames:
            out.send(np.ascontiguousarray(frame))


@torch.no_grad()
def probe(checkpoint, suite, task, seed, mode="response", prefix=0):
    meta, path = models()[checkpoint]
    bench = meta["benchmark"]
    if (
        not 0 <= seed <= 9999
        or prefix < 0
        or mode not in {"response", "gradient", "equivalence", "semantic"}
        or (prefix and mode not in {"gradient", "semantic"})
        or suite not in BENCH[bench]["suites"]
        or task not in tasks(bench)
        or (bench == "libero" and not task.startswith(suite + "/"))
    ):
        raise ValueError("Choose a compatible benchmark suite and task")
    config = {"benchmark": bench, "preset": "dev", "seed": seed, "instruction": "unseen"}
    c = scene(config, suite, task, 0)
    dest = RUNS / "probes" / checkpoint / suite / task / str(seed)
    if mode != "response":
        dest = dest / f"{mode}-{prefix}"
    dest.mkdir(parents=True, exist_ok=True)
    with lease(), closing(Simulator(bench, [suite])) as sim:
        net = diagnostic_model(meta, path)
        if mode != "response":
            from .intervene import examine

            report = examine(net, meta, sim, c, mode, prefix, dest, seed)
            atomic(dest / "probe.json", report)
            return {"path": str(dest), **report}
        if net.kind == "none":
            raise ValueError("This checkpoint has no action-conditioned bridge")
        net.set_stage(2)
        obs = sim.request("reset", c)
        scene_id = initial(obs)
        c.update(fixed_prompt=obs["instruction"], scene_seed=obs["scene_seed"])
        torch.manual_seed(seed)
        targets, estimates = [], []
        commands = list(interventions(bench, obs["state"]))
        for i, actions in enumerate(commands):
            if i:
                obs = sim.request("reset", c)
            if initial(obs) != scene_id or obs["instruction"] != c["fixed_prompt"]:
                raise ValueError("Non-reproducible scene. Do not interpret this probe.")
            frames = [compose(obs["images"], bench)]
            for k, a in enumerate(actions.copy(), 1):
                if bench == "libero":
                    a[-1] = -1.0
                obs = sim.request("step", a)
                if k % 4 == 0:
                    frames.append(compose(obs["images"], bench))
                if obs["done"] and k < 32:
                    raise ValueError("Episode ended before the full intervention window")
            real = np.stack(frames)
            x = torch.from_numpy(real).float().permute(3, 0, 1, 2)[None] / 127.5 - 1
            actual = net.latent({"video": x})
            first = net.latent({"video": x[:, :, :1]})
            if i == 0:
                noise = torch.randn_like(actual[:, :, 1:])
            a = net.move(torch.from_numpy(normalize(actions, meta["stats"]["action"], bench))[None])
            imagined = net.imagine(first, a, noise=noise.clone())
            targets.append(actual[:, :, 1:].float())
            estimates.append(imagined.float())
            vae = net.core.vae
            pred = vae.model.decode(torch.cat([first, imagined], dim=2), vae.scale)
            pred = ((pred[0].float().permute(1, 2, 3, 0) + 1) * 127.5).clamp(0, 255).byte().cpu().numpy()
            write_video(dest / (("minus", "hold", "plus")[i] + ".mp4"), real, pred)
        observed = targets[2] - targets[0]
        predicted = estimates[2] - estimates[0]
        matrix = [[float((p - y).square().mean()) for y in targets] for p in estimates]
        report = {
            "mode": "response",
            "checkpoint": checkpoint,
            "seed": seed,
            "clips": [
                {"file": name + ".mp4", "label": name, "actions": a.tolist(), "paired": True}
                for name, a in zip(("minus", "hold", "plus"), commands)
            ],
            "scene": c,
            "initial_hash": scene_id,
            "order": ["minus", "hold", "plus"],
            "mse_pred_by_observed": matrix,
            "observed_norm": float(observed.norm()),
            "predicted_norm": float(predicted.norm()),
            "response_cosine": float(
                F.cosine_similarity(observed.flatten(), predicted.flatten(), dim=0)
            ),
        }
        atomic(dest / "probe.json", report)
        return {"path": str(dest), **report}
