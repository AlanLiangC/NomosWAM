"""Use cached held-out transitions to audit the RoboTwin visual effect model on CPU."""

import json
from collections import Counter

import torch
from torch.nn import functional as F

from nomoswam.config import RUNS, atomic, read
from nomoswam.data.manifest import load_manifest
from nomoswam.semantic.model import sentence
from nomoswam.semantic.rt_wam import REPLAN, Codec, file_sha256
from nomoswam.semantic.rt_wam_data import Data, cache_dir, cache_path
from nomoswam.semantic.rt_wam_effect import VisualEffect, unit, visual
from nomoswam.semantic.rt_wam_train import location, settings

OUT = RUNS / "reports/robotwin-v3"


def load_ema(doc, pilot):
    cfg = settings(pilot)
    folder = location(cfg)
    meta = read(folder / "progress.json")
    state = torch.load(folder / "resume.pt", mmap=True, map_location="cpu", weights_only=True)
    export = folder / "checkpoints" / meta["tag"] / "policy.pt"
    policy = torch.load(export, map_location="cpu", weights_only=True)
    tensors = {k[7:]: v for k, v in state["ema"].items() if k.startswith("policy.")}
    if (
        state["config"] != cfg
        or state["manifest"] != doc["hash"]
        or state["step"] != meta["total"]
        or state["step"] != meta["step"]
        or meta["id"] != read(folder / "selection.json")["id"]
        or meta["id"] != read(folder / "heldout.json")["checkpoint"]
        or policy.keys() != tensors.keys()
        or not all(torch.equal(t, tensors[k]) for k, t in policy.items())
    ):
        raise ValueError("The scorer must correspond to the selected EMA")
    proxy = VisualEffect().eval()
    proxy.load_state_dict({k[6:]: v for k, v in state["ema"].items() if k.startswith("proxy.")})
    return proxy, {
        "checkpoint": meta["id"],
        "sha256": file_sha256(export),
        "tolerance": cfg["tolerance"],
    }


def gripper_variants(data):
    """Keep all other commands unchanged. The timing control also preserves the endpoint."""
    codec = Codec()
    q = (data.q - torch.tensor(codec.state[1])) / torch.tensor(codec.state[0])
    a = data.a[:, :REPLAN]
    raw = (a - torch.tensor(codec.action[1])) / torch.tensor(codec.action[0])
    initial = q[:, [6, 13]]
    grip = raw[:, :, [6, 13]]
    hold = q * torch.tensor(codec.action[0]) + torch.tensor(codec.action[1])
    variants = {}
    for kind, changed in (
        ("close", (initial > 0.8) & (grip.amin(1) < 0.2)),
        ("open", (initial < 0.2) & (grip.amax(1) > 0.8)),
    ):
        idx = changed.any(1).nonzero().flatten()
        ref = a[idx]
        omit, advance = ref.clone(), ref.clone()
        for hand, k in enumerate((6, 13)):
            use = changed[idx, hand]
            omit[use, :, k] = hold[idx[use], k, None]
            advance[use, :, k] = ref[use, :, k][:, (torch.arange(REPLAN) + 2).clamp_max(REPLAN - 1)]
        assert torch.equal(advance[:, -1], ref[:, -1])
        variants[kind] = idx, omit, advance
    return variants


@torch.inference_mode()
def diagnose(doc, data, pilot):
    model, info = load_ema(doc, pilot)
    margin = info["tolerance"]
    tasks = sorted({e["task"] for e in doc["validation"]})
    groups = torch.tensor([tasks.index(e["task"]) for e in doc["validation"]])
    index = torch.bucketize(torch.arange(len(data.start)), torch.tensor(data.first[1:]), right=True)
    task = groups[index]
    assert len(index) == len(data.start) and len(tasks) == 50
    language = model.language(sentence(data.text))
    examples = data.task[torch.tensor(data.first)]
    other = language[examples[torch.tensor([groups.tolist().index(k) for k in range(len(tasks))])]]
    x = visual(data.z)
    now, future = x[data.start], x[data.start + data.offset]
    direction = F.normalize(model.direction(torch.cat([now, data.q, language[data.task]], 1)), dim=1)
    target = unit(future - now)
    ref = model.world(model.inputs(now, data.q, data.a))
    hold = data.q * model.scale + model.offset
    base = model.world(model.inputs(now, data.q, hold[:, None, :].expand(-1, REPLAN, -1)))
    effect = unit(ref - base)
    score = (direction * effect).sum(1)
    observed = (direction * target).sum(1)
    # Rank the observed transition under the actual instruction and one literal
    # prompt per other task. Different instructions may share a local subgoal.
    changed = torch.zeros_like(observed)
    wins = torch.zeros_like(observed)
    gap = {}
    variants = gripper_variants(data)

    def change(idx, action):
        return effect[idx] - unit(model.world(model.inputs(now[idx], data.q[idx], action)) - base[idx])

    for key, (idx, omit, advance) in variants.items():
        missing = change(idx, omit)
        early = change(idx, advance)
        gap[key] = (idx, missing, (direction[idx] * missing).sum(1), (direction[idx] * early).sum(1), [])
    for k, c in enumerate(other):
        axis = F.normalize(model.direction(torch.cat([now, data.q, c.expand(len(now), -1)], 1)), dim=1)
        value = (axis * target).sum(1)
        use = task != k
        changed[use] += value[use]
        wins[use] += (observed[use] > value[use]).float()
        for idx, missing, _, _, scores in gap.values():
            valid = task[idx] != k
            scores.append((axis[idx] * missing).sum(1)[valid])
    matched = observed - changed / 49

    def avg(v):
        return v.float().mean().item()

    task_deltas = {name: avg(matched[task == i]) for i, name in enumerate(tasks)}
    info.update(
        windows=len(now),
        episodes=len(doc["validation"]),
        visual_prediction=avg((target * effect).sum(1)),
        predicted_expert_score=avg(score),
        observed_direction=avg(observed),
        swapped_direction=avg(changed / 49),
        observed_higher=avg(wins / 49),
        task_mean_advantage=sum(task_deltas.values()) / 50,
        tasks_higher=sum(d > 0 for d in task_deltas.values()),
        by_task=task_deltas,
    )
    for key, (idx, _, missing, early, scores) in gap.items():
        negatives = torch.cat(scores)
        assert len(negatives) == 49 * len(idx)
        info[key] = {
            "windows": len(idx),
            "episodes": int(index[idx].unique().numel()),
            "tasks": int(task[idx].unique().numel()),
            "omitted_rejected": int((missing > margin).sum()),
            "advanced_accepted": int((early <= margin).sum()),
            "both": int(((missing > margin) & (early <= margin)).sum()),
            "mean_gap": avg(missing),
            "early_gap": avg(early),
            "swapped_rejections": int((negatives > margin).sum()),
            "swapped_total": len(negatives),
            "swapped_mean_gap": avg(negatives),
            "rejected_by_task": dict(Counter(tasks[i] for i in task[idx][missing > margin].tolist())),
        }
    return info


def main():
    torch.set_num_threads(5)
    doc = load_manifest("robotwin", 100)
    cfg = settings(False)
    cache = cache_dir(doc, cfg["stride"])
    if not all(cache_path(cache, ep).exists() for ep in doc["validation"]):
        raise FileNotFoundError("Missing validation VAE cache")
    data = Data(doc, doc["validation"], cfg, None, torch.device("cpu"))
    report = {"manifest": doc["hash"]}
    for pilot in (True, False):
        key = "pilot" if pilot else "full"
        row = diagnose(doc, data, pilot)
        report[key] = row
        print(key, json.dumps({k: v for k, v in row.items() if k not in ("by_task", "close", "open")}))
        for name in ("close", "open"):
            print(name, {k: v for k, v in row[name].items() if k != "rejected_by_task"})
    atomic(OUT / "effect-audit.json", report)


if __name__ == "__main__":
    main()
