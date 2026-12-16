"""Rank real task outcomes. A rejected alternative is measured relative to the anchor."""

import argparse
import os

import numpy as np
import torch

from nomoswam.config import RUNS, atomic, config, read
from nomoswam.semantic.branches import FROZEN, MODES, directory, inventory
from nomoswam.semantic.data import TASKS, text_table
from nomoswam.semantic.effect import EffectModel

DEVICE = os.getenv("PROBE_DEVICE", "cpu")


def panel(tasks, name=FROZEN):
    records, source = inventory(directory(name), TASKS)
    if not tasks or not set(tasks).issubset(TASKS):
        raise ValueError("Unknown tasks")
    data = []
    for file, meta in records.values():
        if meta["task"] not in tasks:
            continue
        if min(meta["lengths"]) < meta["prefix"] + 10:
            raise ValueError("Incomplete intervention")
        with np.load(file) as arrays:
            row = dict(arrays)
        if (
            not np.array_equal(row["success"], meta["outcomes"])
            or TASKS[row["task"]] != meta["task"]
            or row["mode"].item() != meta["mode"]
        ):
            raise ValueError("Branch metadata mismatch")
        row["mode_id"] = MODES.index(meta["mode"])
        data.append(row)
    return {
        k: torch.as_tensor(np.stack([r[k] for r in data]), device=DEVICE)
        for k in ("task", "a", "rgb", "q", "success", "mode_id")
    }, source


def summary(success, scores, rejected):
    a, b = success.T
    d = scores[0] - scores[1]
    mixed = a != b
    both = a & b
    right = ((d > 0) == a) & (d != 0)
    return {
        "n": len(d),
        "single": int(mixed.sum()),
        "correct": int((right & mixed).sum()),
        "ties": int(((d == 0) & mixed).sum()),
        "both": int(both.sum()),
        "neither": int((~a & ~b).sum()),
        "only_b": int((~a & b).sum()),
        "accepts_good": int((~rejected & both).sum()),
        "rejects_good": int((rejected & both).sum()),
        "only_a": int((a & ~b).sum()),
        "rank_a": int((a & ~b & right).sum()),
        "rank_b": int((b & ~a & right).sum()),
        "rejects_bad": int((a & ~b & rejected).sum()),
        "score_gap": float(d.abs().mean()),
    }


@torch.inference_mode()
def evaluate(file, data, table):
    ckpt = torch.load(file, map_location="cpu", weights_only=True)
    cfg = ckpt.get("cfg", ckpt.get("config"))
    model = EffectModel(cfg)
    model.load_state_dict(ckpt.get("ema", ckpt["model"]))
    model.to(DEVICE, memory_format=torch.channels_last).eval()
    z = torch.cat(
        [model.policy.encode(x, q) for x, q in zip(data["rgb"].split(32), data["q"].split(32))]
    )
    actions = data["a"].transpose(0, 1)
    text = table[data["task"]]
    score = model.score(z, text, actions)
    if not torch.isfinite(score).all():
        raise ValueError(f"Non-finite scores for {file}")
    rejected = score[1] < score[0] - cfg["tolerance"]
    report = summary(data["success"], score, rejected)
    report["tolerance"] = cfg["tolerance"]
    report["by_mode"] = {}
    for i, mode in enumerate(MODES):
        mask = data["mode_id"] == i
        report["by_mode"][mode] = summary(data["success"][mask], score[:, mask], rejected[mask])
    changed = (actions[0] != actions[1]).flatten(1).any(1)
    if changed.any():
        report["different_actions"] = summary(
            data["success"][changed], score[:, changed], rejected[changed]
        )
    if "step" in ckpt:
        report["step"] = ckpt["step"]
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=FROZEN)
    parser.add_argument(
        "target",
        nargs="?",
        default=config("experiment/effect")["name"],
        help="screen directory or experiment name",
    )
    args = parser.parse_args()
    if not args.target or "/" in args.target or args.target in {".", ".."}:
        parser.error("Expected a single run name")
    base = RUNS / "reports" / args.target
    if (base / "plan.json").exists():
        tasks = read(base / "plan.json")[0]["tasks"]
        files = {p.parent.name: p for p in sorted(base.glob("*/model.pt"))}
    else:
        tasks = TASKS
        files = {args.target: RUNS / "experiments" / args.target / "resume.pt"}
    if not files:
        raise ValueError("Missing checkpoints")
    (data, source), table = panel(tasks, args.panel), text_table(DEVICE)
    output = "branch-scores" if args.panel == FROZEN else f"branch-scores-{args.panel}"
    results = {}
    for name, file in files.items():
        results[name] = dict(evaluate(file, data, table), proposer=source, panel=args.panel)
        print(name, results[name], flush=True)
    if args.target in results and "step" in results[args.target]:
        step = results[args.target]["step"]
        atomic(base / f"{output}-{step}.json", results)
    atomic(base / f"{output}.json", results)


if __name__ == "__main__":
    main()
