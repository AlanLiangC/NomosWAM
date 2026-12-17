"""Compare predicted joint targets at the same physical ticks for both action encodings."""

import numpy as np
import torch

from nomoswam.config import RUNS, atomic, read
from nomoswam.data.manifest import load_manifest

from .effect import EffectModel
from .rt_data import GRIPS, JointCodec, RoboTwinData
from .rt_frames import STRIDE, split_screen
from .rt_text import table


@torch.inference_mode()
def validate(net, data, texts, codec, *, controls=None):
    device = texts.device
    # Restrict every arm to the same set of non-overlapping starts within each episode.
    pick = data.start[::4]
    task = data.task[::4]
    if controls is None:
        controls = data
    if controls.codec.spacing != codec.spacing or controls.codec.mode != "absolute":
        raise ValueError("Use unmodified demonstration targets at the policy cadence")
    positions = torch.arange(0, len(pick), device=device)
    generator = torch.Generator(device=device).manual_seed(1216)
    diffs = []
    hold = []
    scores = []
    for step in positions.split(64):
        ix = pick[step]
        rgb = data.rgb[ix]
        q = data.q[ix]
        text = texts[task[step]]
        noise = torch.randn((len(step), 10, 14), device=device, generator=generator)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z = net.policy.encode(rgb, q)
            policy_z = net.policy.with_history(z, data.deltas(ix))
            actions = net.policy.sample(torch.cat([policy_z, net.policy.language(text)], 1), noise)
        raw = q.cpu().numpy() * codec.scale + codec.center
        # All arms evaluate tick 10, including policies forecasting 20 ticks.
        future = data.q[ix + 10 // STRIDE].cpu().numpy() * codec.scale + codec.center
        pred = codec.decode(raw, actions.cpu().numpy())[:, 10 // codec.spacing - 1]
        diffs.append(np.abs(pred - future))
        hold.append(np.abs(raw - future))
        dense = controls.codec.decode(raw, controls.a[ix].cpu().numpy())
        target = codec.encode(raw, dense)
        ref = torch.as_tensor(target, device=device)
        s = net.score(z, text, torch.stack([ref, actions]))
        scores.extend((s[1] < s[0] - net.cfg["tolerance"]).cpu().tolist())
    idx = [i for i in range(14) if i not in GRIPS]
    err = np.concatenate(diffs)
    if not np.isfinite(err).all():
        raise FloatingPointError("Invalid validation output")
    return {
        "joint_mae": float(err[:, idx].mean()),
        "hold_mae": float(np.concatenate(hold)[:, idx].mean()),
        "grip_mae": float(err[:, GRIPS].mean()),
        "windows": len(err),
        "ticks": 10,
        "below_margin": sum(scores) if scores else None,
    }


def screen():
    device = torch.device("cuda", 0)
    torch.set_num_threads(1)
    doc = load_manifest("robotwin", 100)
    base = RUNS / "reports" / "robotwin-effect-screen"
    jobs = read(base / "plan.json")
    texts, lookup = table(doc, True, device)
    eps = split_screen(doc, jobs[0], "validation")
    controls = {
        spacing: RoboTwinData(doc, eps, device, lookup, {"action_mode": "absolute", "spacing": spacing})
        for spacing in (1, 2)
    }
    data = controls[2]
    for cfg in jobs:
        f = base / cfg["arm"]
        state = torch.load(f / "model.pt", map_location="cpu", weights_only=True)
        if state["manifest"] != doc["hash"] or state["cfg"] != cfg:
            raise ValueError("Split mismatch")
        net = EffectModel(cfg)
        net.load_state_dict(state["model"])
        net.to(device, memory_format=torch.channels_last).eval()
        codec = JointCodec(doc["stats"], cfg["action_mode"], cfg["spacing"])
        result = validate(net, data, texts, codec, controls=controls[codec.spacing])
        atomic(f / "heldout.json", result)
        print(cfg["arm"], result, flush=True)


def full(recovery=False):
    """The single final EMA is fixed in advance. Holdout errors do not select a checkpoint."""
    from .rt_config import recovery_config, selected_config

    doc = load_manifest("robotwin", 100)
    cfg = recovery_config(doc, False) if recovery else selected_config(doc)
    folder = RUNS / "experiments" / cfg["name"]
    progress = read(folder / "progress.json")
    device = torch.device("cuda", 0)
    state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
    if (
        state["manifest"] != doc["hash"]
        or state["config"] != cfg
        or state["step"] != progress["total"]
        or progress["step"] != progress["total"]
    ):
        raise ValueError("Final EMA provenance mismatch")
    net = EffectModel(cfg)
    net.load_state_dict(state["ema"])
    del state
    exported = torch.load(
        folder / "checkpoints" / progress["tag"] / "policy.pt", map_location="cpu", weights_only=True
    )
    if any(not torch.equal(exported[k], v) for k, v in net.policy.state_dict().items()):
        raise ValueError("Deployed policy differs from validated EMA")
    net.to(device, memory_format=torch.channels_last).eval()
    texts, lookup = table(doc, False, device)
    data = RoboTwinData(doc, doc["validation"], device, lookup, dict(cfg, action_mode="absolute"))
    codec = JointCodec(doc["stats"], cfg["action_mode"], cfg["spacing"])
    result = validate(net, data, texts, codec)
    result.update(episodes=len(doc["validation"]), checkpoint=progress["id"], manifest=doc["hash"])
    atomic(folder / "heldout.json", result)
    print("Final validation", result, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--recovery", action="store_true")
    args = parser.parse_args()
    if args.full:
        full(args.recovery)
    else:
        screen()
