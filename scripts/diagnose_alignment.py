"""Frozen LIBERO branches: can each score rank a failed substitute above a successful one?"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from nomoswam.config import ROOT, RUNS, config, read
from nomoswam.semantic.ablation import recipe
from nomoswam.semantic.branches import FROZEN, MODES, directory, inventory
from nomoswam.semantic.data import TASKS, text_table
from nomoswam.semantic.effect import EffectModel, unit
from nomoswam.semantic.rt_wam import file_sha256

if __package__:
    from .score_branches import DEVICE, panel
else:
    from score_branches import DEVICE, panel

CHECKSUM = "955aee47c44372fdef1b6667bc538886d948034294420ba6fcf6fe86b572992a"


def risk_auc(risk, failure, groups, draws):
    """Mann-Whitney statistic, half credit for ties. Resample whole tasks."""
    pos = risk[failure]
    neg = risk[~failure]
    if not len(pos) or not len(neg):
        return None, None
    order = (pos[:, None] > neg).astype(float) + 0.5 * (pos[:, None] == neg)
    # Each draw is a row of task multiplicities. Duplicate the complete block.
    a = draws[:, groups[failure]]
    b = draws[:, groups[~failure]]
    den = a.sum(1) * b.sum(1)
    valid = den > 0
    boot = np.full(len(draws), np.nan)
    boot[valid] = ((a @ order) * b).sum(1)[valid] / den[valid]
    return float(order.mean()), boot


def summarize(risks, success, tasks, draws):
    # Only define the risk of losing a previously successful outcome when A succeeded.
    valid, alt = success.T
    failure = ~alt[valid]
    report = {"anchor_success": int(valid.sum()), "failures": int(failure.sum()), "risks": {}}
    runs = {}
    for key, risk in risks.items():
        auc, boot = risk_auc(risk[valid], failure, tasks[valid], draws)
        if auc is None:
            report["risks"][key] = None
            continue
        report["risks"][key] = {
            "auc": auc,
            "ci": np.nanquantile(boot, [0.025, 0.975]).tolist(),
            "valid_draws": int(np.isfinite(boot).sum()),
        }
        runs[key] = boot
    if runs:
        for key, boot in runs.items():
            if key != "semantic_gap":
                report["risks"][key]["semantic_minus_this_ci"] = np.nanquantile(
                    runs["semantic_gap"] - boot, [0.025, 0.975]
                ).tolist()
    return report


def threshold_table(gap, success, margin):
    """Only change the test-time decision boundary on fixed scores, never the outcomes."""
    valid, alt = success.T
    out = {}
    for key, group in (("successful_B", valid & alt), ("failed_B", valid & ~alt)):
        scores = gap[group]
        out[key] = {
            "n": len(scores),
            "accepted_at_zero": int((scores <= 0).sum()),
            "accepted_at_margin": int((scores <= margin).sum()),
            "newly_accepted": int(((scores > 0) & (scores <= margin)).sum()),
        }
    return out


def threshold_study(by_seed, success, tasks, draws, margin):
    valid, alt = success.T
    result = {"margin": margin, "seeds": {}}
    deltas, paired = [], []
    for seed, (tag, risks) in by_seed.items():
        auc, boot = risk_auc(risks["semantic_gap"][valid], ~alt[valid], tasks[valid], draws)
        baseline, control = risk_auc(risks["action_rmse"][valid], ~alt[valid], tasks[valid], draws)
        result["seeds"][seed] = {
            "checkpoint": tag,
            "semantic_auc": auc,
            "action_auc": baseline,
            **threshold_table(risks["semantic_gap"], success, margin),
        }
        deltas.append(auc - baseline)
        paired.append(boot - control)
    result["mean_auc_delta"] = float(np.mean(deltas))
    result["task_ci"] = np.nanquantile(np.mean(paired, axis=0), [0.025, 0.975]).tolist()
    return result


@torch.inference_mode()
def score_panel(data, cfg):
    folder = RUNS / "experiments" / cfg["name"]
    ckpt = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True, mmap=True)
    meta = read(folder / "progress.json")
    if ckpt["config"] != cfg or ckpt["step"] != meta["total"] or ckpt["manifest"] != meta["manifest"]:
        raise ValueError("Expected final full model")
    net = EffectModel(cfg)
    net.load_state_dict(ckpt["ema"])
    net.to(DEVICE, memory_format=torch.channels_last).eval()
    z = torch.cat(
        [
            net.policy.encode(x, q)
            for x, q in zip(data["rgb"].split(32), data["q"].split(32), strict=True)
        ]
    )
    a = data["a"].transpose(0, 1)
    states = z.repeat(2, 1)
    change = unit(net.world(states, a.flatten(0, 1)) - states, net.balanced).reshape(2, len(z), -1)
    table = text_table(DEVICE)
    prompt = table[data["task"]]
    scores = net.score(z, prompt, a)
    # Average over the other 9 task prompts in the same suite, without using outcomes.
    labels = np.array([t.split("/")[0] for t in TASKS])
    other = np.stack(
        [np.flatnonzero((labels == s) & (np.arange(len(labels)) != i)) for i, s in enumerate(labels)]
    )
    wrong = table[torch.as_tensor(other, device=DEVICE)[data["task"]]]
    directions = net.direction(z.repeat_interleave(9, 0), wrong.flatten(0, 1)).view(len(z), 9, -1)
    risks = {
        "action_rmse": (a[0] - a[1]).square().mean((1, 2)).sqrt(),
        "effect_distance": (change[0] - change[1]).norm(dim=1),
        "other_instructions": ((change[0] - change[1]) * directions.mean(1)).sum(-1),
        "semantic_gap": scores[0] - scores[1],
    }
    risks = {k: v.cpu().numpy() for k, v in risks.items()}
    if not all(np.isfinite(v).all() for v in risks.values()):
        raise ValueError("Nonfinite score")
    return meta["id"], risks


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true", help="Print reference scores only")
    args = parser.parse_args()
    base = directory(FROZEN)
    manifest = base / "SHA256SUMS"
    if file_sha256(manifest) != CHECKSUM:
        raise ValueError("Unrecognized branch panel")
    for line in manifest.read_text().splitlines():
        sha, name = line.split()
        if Path(name).name != name or file_sha256(base / name) != sha:
            raise ValueError(f"Changed intervention {name}")
    records, source = inventory(base, TASKS)
    data, _ = panel(TASKS)
    cfg = config("experiment/effect")
    seeds = [cfg["seed"]] if args.reference_only else config("experiment/libero_ablation")["seeds"]
    by_seed = {seed: score_panel(data, recipe("full", seed)) for seed in seeds}
    tag, risks = by_seed[cfg["seed"]]
    success = data["success"].cpu().numpy()
    tasks = data["task"].cpu().numpy()
    modes = data["mode_id"].cpu().numpy()
    rng = np.random.default_rng(2026)
    draws = rng.multinomial(len(TASKS), np.ones(len(TASKS)) / len(TASKS), size=10000)
    result = {
        "checkpoint": tag,
        "source": source,
        "panel_sha256": CHECKSUM,
        "all": summarize(risks, success, tasks, draws),
        "modes": {},
    }
    for i, mode in enumerate(MODES):
        m = modes == i
        result["modes"][mode] = summarize(
            {k: v[m] for k, v in risks.items()}, success[m], tasks[m], draws
        )
    if args.reference_only:
        print(result["all"])
        return
    result["threshold_study"] = threshold_study(by_seed, success, tasks, draws, cfg["tolerance"])
    print(result["threshold_study"])
    for seed in seeds:
        if seed != cfg["seed"]:
            risks[f"semantic_gap_{seed}"] = by_seed[seed][1]["semantic_gap"]
    out = ROOT / "docs/data"
    out.mkdir(parents=True, exist_ok=True)
    (out / "libero_branches.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (out / "libero_branches.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("task", "trial", "mode", "anchor_success", "alternative_success", *risks))
        for i, (task, trial) in enumerate(records):
            if TASKS[tasks[i]] != task or modes[i] != trial % len(MODES):
                raise ValueError("Panel order mismatch")
            w.writerow(
                (
                    task,
                    trial,
                    MODES[modes[i]],
                    *success[i].astype(int),
                    *(float(r[i]) for r in risks.values()),
                )
            )
    print(result["all"])


if __name__ == "__main__":
    main()
