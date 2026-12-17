"""Use the same expert-verified start, language and noise across all screen policies."""

import time
from contextlib import closing

import numpy as np
import torch

from nomoswam.config import BENCH, atomic, read
from nomoswam.data.manifest import load_manifest
from nomoswam.evaluation.client import Simulator, scene
from nomoswam.evaluation.worker import Text, checked_reset

from .effect import EffectModel
from .model import sentence
from .rt_data import JointCodec
from .rt_policy import predict


@torch.inference_mode()
def evaluate(base, jobs, rank):
    device = torch.device("cuda", 0)
    torch.set_num_threads(1)
    doc = load_manifest("robotwin", 100)
    task = jobs[0]["tasks"][rank]
    text = Text("cuda")
    print("Ready", task, flush=True)
    with closing(Simulator("robotwin")) as sim:
        for suite in BENCH["robotwin"]["suites"]:
            cfg = scene(
                {"benchmark": "robotwin", "seed": 828, "preset": "dev", "instruction": "unseen"},
                suite,
                task,
                0,
            )
            start = time.monotonic()
            ref = None

            def path(job, suite=suite):
                return base / job["arm"] / "rollouts" / f"{suite}-{task}.json"

            if all(path(j).exists() for j in jobs):
                continue
            for job in jobs:
                if path(job).exists():
                    prior = read(path(job))
                    ref = prior["identity"]
                    continue
                if ref:
                    cfg.update(fixed_prompt=ref["instruction"], scene_seed=ref["scene_seed"])
                obs, ident, _ = checked_reset(sim, cfg, ref)
                if not ref:
                    ref = ident
                    print("scene", suite, task, round(time.monotonic() - start, 1), ref, flush=True)
                ctx = sentence(text("robotwin", ref["instruction"])).to(device)
                checkpoint = torch.load(
                    base / job["arm"] / "model.pt", map_location="cpu", weights_only=True
                )
                if checkpoint["cfg"] != job or checkpoint["manifest"] != doc["hash"]:
                    raise ValueError("Bad model provenance")
                net = EffectModel(job)
                net.load_state_dict(checkpoint["model"])
                policy = net.policy.eval().to(device, memory_format=torch.channels_last)
                codec = JointCodec(doc["stats"], job["action_mode"], job["spacing"])
                limit = int(obs["limit"])
                t = 0
                begin = time.monotonic()
                while t < limit:
                    commands = predict(
                        policy, codec, obs["images"], obs["state"], ctx, ref["scene_seed"] + t, device
                    )[: limit - t]
                    obs = sim.request("advance", {"actions": commands, "stride": len(commands)})
                    t += obs["executed"]
                    if not np.isfinite(obs["states"]).all():
                        raise ValueError("Nonfinite rollout")
                    if obs["done"]:
                        break
                if not obs["done"] or (not obs["success"] and t != limit):
                    raise ValueError("Incomplete trajectory")
                row = {
                    "task": task,
                    "suite": suite,
                    "identity": ident,
                    "arm": job["arm"],
                    "seed": job["seed"],
                    "success": bool(obs["success"]),
                    "steps": t,
                    "limit": limit,
                    "elapsed": time.monotonic() - begin,
                }
                atomic(path(job), row)
                print(row, flush=True)
                del net, policy, checkpoint


def aggregate(base, jobs):
    """Rank by true success. Resolve ties with held-out joint error at identical time offsets."""
    expected = {(s, t) for s in BENCH["robotwin"]["suites"] for t in jobs[0]["tasks"]}
    groups = {}
    refs = {}
    for job in jobs:
        arm = job["arm"]
        rows = [read(f) for f in sorted((base / arm / "rollouts").glob("*.json"))]
        if len(rows) != len(expected) or {(r["suite"], r["task"]) for r in rows} != expected:
            raise ValueError(f"Missing or duplicate trials for {arm}")
        name = arm.rsplit("-", 1)[0]
        results = groups.setdefault(
            name,
            {
                "success": 0,
                "total": 0,
                "seeds": {},
                "suites": dict.fromkeys(BENCH["robotwin"]["suites"], 0),
                "joint_mae": [],
            },
        )
        results["seeds"][str(job["seed"])] = sum(r["success"] for r in rows)
        results["joint_mae"].append(read(base / arm / "heldout.json")["joint_mae"])
        for row in rows:
            key = (row["suite"], row["task"])
            if row["arm"] != arm or row["identity"] != refs.setdefault(key, row["identity"]):
                raise ValueError(f"Unmatched scene {key} {arm}")
            results["success"] += int(row["success"])
            results["total"] += 1
            results["suites"][row["suite"]] += int(row["success"])
    for row in groups.values():
        row["joint_mae"] = float(np.mean(row["joint_mae"]))
    best = min(groups, key=lambda k: (-groups[k]["success"], groups[k]["joint_mae"]))
    cfg = next(j for j in jobs if j["arm"].rsplit("-", 1)[0] == best)
    selection = {
        "groups": groups,
        "selected": best,
        "action_mode": cfg["action_mode"],
        "spacing": cfg["spacing"],
    }
    print(selection, flush=True)
    atomic(base / "selection.json", selection)
    return selection
