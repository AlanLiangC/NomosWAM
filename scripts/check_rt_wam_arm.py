"""Swap just 'left arm' and 'right arm', scoring the same observed visual changes."""

import argparse
import re
from collections import defaultdict

import torch
from torch.nn import functional as F

from nomoswam.config import PROMPT, atomic, fastwam_env
from nomoswam.data.manifest import load_manifest
from nomoswam.evaluation.worker import pretrained_init
from nomoswam.models.prepare import encoder
from nomoswam.orchestration import store
from nomoswam.semantic.model import sentence
from nomoswam.semantic.rt_wam import DTYPE, LENGTH, REPLAN, Codec, adapt, backbone, prefill, velocity
from nomoswam.semantic.rt_wam_data import Data
from nomoswam.semantic.rt_wam_effect import unit, visual
from nomoswam.semantic.rt_wam_train import settings

if __package__:
    from .analyze_rt_wam import OUT, load_ema
else:
    from analyze_rt_wam import OUT, load_ema


def selected(doc):
    for ep in doc["validation"]:
        instruction = ep["instruction"]
        found = re.findall(r"\b(left|right)\b", instruction)
        if len(found) == 1 and re.search(r"\b(left|right) arm\b", instruction):
            hand = found[0]
            flipped = re.sub(
                r"\b(left|right) arm\b", ("right" if hand == "left" else "left") + " arm", instruction
            )
            yield ep, hand, flipped


def arm_margin(commands, initial, left):
    # Peak displacement of each six-joint arm from its own initial configuration.
    motion = (commands[:, :REPLAN] - initial[:, None]).reshape(len(initial), REPLAN, 2, 7)
    peaks = motion[:, :, :, :6].norm(dim=3).amax(dim=1)
    delta = peaks[:, 0] - peaks[:, 1]
    return torch.where(left, delta, -delta)


@torch.no_grad()
def policy_audit(data, samples, contexts, audit):
    first = torch.tensor(data.first)
    left = torch.tensor([hand == "left" for _, hand, _ in samples])
    codec = Codec()
    q = data.q[first]
    physical = (q - torch.tensor(codec.state[1])) / torch.tensor(codec.state[0])
    scale, offset = (torch.tensor(v) for v in codec.action)
    ref = arm_margin((data.a[first] - offset) / scale, physical, left)
    seeds = [42, 43, 44, 45]
    out = {
        "seeds": seeds,
        "episodes": len(first),
        "manifest": audit["manifest"],
        "expert_original": int((ref > 0.03).sum()),
        "threshold_rad": 0.03,
    }
    device = torch.device("cuda:0")
    net = backbone(device)
    times, dt = net.infer_action_scheduler.build_inference_schedule(10, device, DTYPE)
    obs = data.z[data.start[first]]
    cfg = settings(False)
    registry = store.models()
    for key in ("release", "pilot", "full"):
        if key != "release":
            meta, folder = registry[audit[key]["checkpoint"]]
            if key == "pilot":
                adapter = adapt(net, cfg)
                net.requires_grad_(False).eval()
            adapter.load_state_dict(
                torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
            )
            if meta["manifest"] != audit["manifest"]:
                raise ValueError("Incompatible model")
        responses = []
        for seed in seeds:
            noise = torch.randn(len(first), LENGTH, 14, generator=torch.Generator().manual_seed(seed))
            commands = []
            for idx in torch.arange(len(first)).split(8):

                def duplicate(t, ix=idx):
                    return t[ix].repeat_interleave(2, dim=0).to(device, DTYPE)

                ctx = contexts[idx].flatten(0, 1).to(device, DTYPE)
                cache = prefill(net, duplicate(obs), duplicate(q), ctx)
                x = duplicate(noise)
                for t, d in zip(times, dt, strict=True):
                    x = x + velocity(net, cache, x, t.expand(len(x))) * d
                commands.append((x.cpu().float() - offset) / scale)
            pred = torch.cat(commands).view(len(first), 2, LENGTH, 14)
            responses.append(torch.stack([arm_margin(a, physical, left) for a in pred.unbind(1)], 1))
        margins = torch.stack(responses)
        if not margins.isfinite().all():
            raise ValueError("Nonfinite arm margin")
        a, b = margins.unbind(2)
        switched = (a > 0.03) & (b < -0.03)
        stats = {
            "pairs": a.numel(),
            "original": int((a > 0.03).sum()),
            "flipped": int((b < -0.03).sum()),
            "both": int(switched.sum()),
            "same_original": int(((a > 0.03) & (b > 0.03)).sum()),
            "episodes_majority": int((switched.sum(0) > len(seeds) / 2).sum()),
            "mean_shift": (a - b).mean().item(),
        }
        print(key, stats, flush=True)
        out[key] = dict(stats, margins=margins.tolist())
    out["ids"] = [ep["id"] for ep, _, _ in samples]
    atomic(OUT / "arm-policy.json", out)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        action="store_true",
        help="Also measure the deployed policy on paired initial observations",
    )
    args = parser.parse_args()
    torch.set_num_threads(10)
    fastwam_env()
    doc = load_manifest("robotwin", 100)
    samples = list(selected(doc))
    eps = [e for e, _, _ in samples]
    data = Data(doc, eps, settings(False), None, torch.device("cpu"))
    inputs = [PROMPT.format(task=t) for e, _, other in samples for t in [e["instruction"], other]]
    with pretrained_init():
        net, tokenizer = encoder("cpu")
    # Re-encode both members of each pair together to avoid device/cache confounds.
    contexts = []
    for i in range(0, len(inputs), 8):
        ids, mask = tokenizer(inputs[i : i + 8], return_mask=True, add_special_tokens=True)
        mask = mask.bool()
        x = net(ids, mask)
        contexts.append(x.masked_fill(~mask[:, :, None], 0))
        print("encoded", i + len(ids), "of", len(inputs), flush=True)
    del net
    tokens = torch.cat(contexts)
    emb = sentence(tokens).view(len(eps), 2, -1)
    obs = visual(data.z)
    now = obs[data.start]
    target = unit(obs[data.start + data.offset] - now)
    episode = torch.bucketize(torch.arange(len(now)), torch.tensor(data.first[1:]), right=True)
    result = {"manifest": doc["hash"], "windows": len(now), "episodes": len(eps)}
    for key in ["pilot", "full"]:
        model, meta = load_ema(doc, key == "pilot")
        lang = model.language(emb)[episode]
        axes = torch.stack(
            [
                F.normalize(model.direction(torch.cat([now, data.q, c], 1)), dim=1)
                for c in lang.unbind(1)
            ],
            1,
        )
        scores = (axes * target[:, None, :]).sum(-1)
        delta = scores[:, 0] - scores[:, 1]
        # The control probe starts at t=0. Compare both the recorded effect and
        # the proxy's prediction on these exact same 62 starts.
        first = torch.tensor(data.first)
        q = data.q[first]
        x0 = now[first]
        hold = (q * model.scale + model.offset)[:, None].expand(-1, REPLAN, -1)
        effect = unit(
            model.world(model.inputs(x0, q, data.a[first])) - model.world(model.inputs(x0, q, hold))
        )
        predicted = (effect * (axes[first, 0] - axes[first, 1])).sum(1)
        if not scores.isfinite().all():
            raise ValueError("Nonfinite alignment")
        rows = []
        grouped = defaultdict(lambda: defaultdict(list))
        for i, (ep, hand, flip) in enumerate(samples):
            values = delta[episode == i]
            adv = values.mean().item()
            rows.append(
                {
                    "id": ep["id"],
                    "task": ep["task"],
                    "arm": hand,
                    "original": ep["instruction"],
                    "flipped": flip,
                    "n": len(values),
                    "mean_delta": adv,
                    "first_observed": delta[first[i]].item(),
                    "first_predicted": predicted[i].item(),
                }
            )
            grouped[ep["task"]][hand].append(adv)
        balanced = {
            t: sum(sum(ds) / len(ds) for ds in g.values()) / 2 for t, g in grouped.items() if len(g) == 2
        }
        meta.update(
            mean_true=scores[:, 0].mean().item(),
            mean_flipped=scores[:, 1].mean().item(),
            mean_delta=delta.mean().item(),
            above_zero=int((delta > 0).sum()),
            above_margin=int((delta > meta["tolerance"]).sum()),
            episodes_above_zero=sum(r["mean_delta"] > 0 for r in rows),
            first_observed_positive=int((delta[first] > 0).sum()),
            first_predicted_positive=int((predicted > 0).sum()),
            first_observed_gap=delta[first].mean().item(),
            first_predicted_gap=predicted.mean().item(),
            tasks=len(grouped),
            balanced_tasks=len(balanced),
            balanced_positive=sum(d > 0 for d in balanced.values()),
            balanced_delta=sum(balanced.values()) / len(balanced),
        )
        print(key, meta, flush=True)
        result[key] = dict(meta, episodes=rows, balanced=balanced)
    atomic(OUT / "arm-audit.json", result)
    if args.policy:
        with store.lease():
            policy_audit(data, samples, tokens.reshape(len(eps), 2, 128, -1), result)


if __name__ == "__main__":
    main()
