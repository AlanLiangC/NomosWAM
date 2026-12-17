"""Measure per-tick tracking, moving-arm error and sampling variability on held-out starts."""

import argparse

import numpy as np
import torch

from nomoswam.config import atomic
from nomoswam.data.manifest import load_manifest
from nomoswam.evaluation.worker import Policy
from nomoswam.orchestration import store
from nomoswam.semantic.rt_data import GRIPS, RoboTwinData
from nomoswam.semantic.rt_frames import frame_count
from nomoswam.semantic.rt_pairs import BASE, ROOT, TASKS
from nomoswam.semantic.rt_text import table


@torch.inference_mode()
def diagnose(checkpoint):
    doc = load_manifest("robotwin", 100)
    device = torch.device("cuda:0")
    entry = store.models()[checkpoint]
    if entry[0]["manifest"] != doc["hash"] or entry[0]["joint_codec"] != {
        "mode": "absolute",
        "spacing": 2,
    }:
        raise ValueError("Expected an absolute 20-tick policy on the current split")
    policy = Policy(entry)
    torch.manual_seed(154)
    texts, lookup = table(doc, False, device)
    data = RoboTwinData(
        doc, doc["validation"], device, lookup, {"action_mode": "absolute", "spacing": 2}
    )
    tasks = np.array([e["task"] for e in doc["validation"] for _ in range(frame_count(e) - data.offset)])
    joints = [i for i in range(14) if i not in GRIPS]
    chunks = []
    for ix in torch.arange(len(data.start), device=device).split(96):
        b = data.batch(ix)
        q = b["q"][:, 0]
        raw = q.cpu().numpy() * policy.codec.scale + policy.codec.center
        target = policy.codec.decode(raw, b["a"].cpu().numpy())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = policy.net.encode(b["rgb"][:, 0], q)
            z = policy.net.with_history(z, data.deltas(data.start[ix]))
            c = torch.cat([z, policy.net.language(texts[b["task"]])], 1)
            noise = torch.randn((8, len(q), 10, 14), device=device)
            a = policy.net.sample(c.repeat(8, 1), noise.flatten(0, 1)).reshape(8, len(q), 10, 14)
        pred = policy.codec.decode(raw, a.cpu().numpy())
        mae = np.abs(pred[0] - target)[:, :, joints]
        gap = np.abs(pred.mean(0) - target)[:, :, joints]
        movement = np.abs(target - raw[:, None]).reshape(-1, 10, 2, 7)[:, :, :, :6].max((1, 3))
        active = movement > 0.02
        arm_error = mae.reshape(-1, 10, 2, 6)[:, -1].mean(-1)
        chunks.append(
            {
                "tick2": mae[:, 0].mean(1),
                "tick10": mae[:, 4].mean(1),
                "tick20": mae[:, -1].mean(1),
                "ens20": gap[:, -1].mean(1),
                "inactive": (~active).mean(1),
                "active_sum": (arm_error * active).sum(1),
                "active_count": active.sum(1),
                "grip20": np.abs(pred[0] - target)[:, -1, GRIPS].max(1),
            }
        )
    values = {k: np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Non-finite diagnostics")
    result = {}
    groups = {task: tasks == task for task in sorted(set(tasks))}
    groups.update(overall=np.ones(len(tasks), bool), ranking=np.isin(tasks, TASKS[:2]))
    for task, idx in groups.items():
        row = {k: float(v[idx].mean()) for k, v in values.items() if not k.startswith("active_")}
        count = int(values["active_count"][idx].sum())
        row["active_mae"] = float(values["active_sum"][idx].sum() / count) if count else None
        row["n"] = int(idx.sum())
        result[task] = row
    atomic(ROOT / f"tracking-{checkpoint}.json", result)
    print(checkpoint, result["overall"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="*", default=[BASE])
    for name in parser.parse_args().checkpoints:
        diagnose(name)
