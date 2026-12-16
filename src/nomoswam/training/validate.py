"""Fixed windows and common random numbers for paired counterfactual tests."""

import torch
import torch.distributed as dist
from torch.utils.data import default_collate

from nomoswam.config import EVAL, PROMPT
from nomoswam.data.goals import spatial
from nomoswam.data.samples import context, normalize, sample, video
from nomoswam.evaluation.metrics import gate
from nomoswam.objectives.flow import corrupt


def hold(action, row, doc):
    b = doc["benchmark"]
    stats = doc["stats"]
    if b == "libero":
        out = torch.zeros_like(action)
        raw = normalize(out.float().cpu().numpy(), stats["action"], b, True)
        raw[:, :, :6] = 0
        fixed = torch.as_tensor(
            normalize(raw, stats["action"], b), device=action.device, dtype=action.dtype
        )
        fixed[:, :, 6] = action[:, :1, 6]
        return fixed
    q = normalize(row["proprio"].float().cpu().numpy(), stats["state"], b, True)
    return torch.tensor(normalize(q, stats["action"], b), device=action.device, dtype=action.dtype)[
        :, None, :
    ].expand_as(action)


def forward_diagnostics(model, row, ep, start, z, a, horizon):
    """Offline held-out checks, not labels of task success or interventional validity."""
    clip = row["video"]
    replanned = video(ep, start + horizon, 1)
    frames = torch.cat([replanned[None], clip[:, :, -1:]], dim=0)
    targets = spatial(model.latent({"video": frames})[:, :, 0])[None]
    now = spatial(z[:, :, 0]).to(z.dtype)
    q = model.move(row["proprio"])
    future = model.move(row["future_proprio"])
    zhat, qhat = model.dynamics(now, q, a)
    shuffled = torch.cat([a[:, :horizon].flip(1), a[:, horizon:].flip(1)], dim=1)
    zctrl, qctrl = model.dynamics(now, q, shuffled)
    out = {}
    for key, pred, ctrl, still, target in (
        ("z", zhat, zctrl, now[:, None], targets),
        ("q", qhat, qctrl, q[:, None], future),
    ):
        for mode, estimate in (("forward", pred), ("hold", still), ("reversed", ctrl)):
            diff = (estimate.float() - target.float()).abs().flatten(2).mean(-1)[0]
            out[f"{mode}_{key}_mae_r"] = diff[0].item()
            out[f"{mode}_{key}_mae_32"] = diff[1].item()
    return out


@torch.no_grad()
def validate(model, doc, rank, world, full=False, intent=False):
    rows = []
    bench = doc["benchmark"]
    episodes = doc["validation"]
    horizon = EVAL[bench]["replan"] if intent and model.intent is not None else None
    which = (
        list(range(len(episodes)))
        if full
        else list(range(0, len(episodes), max(1, len(episodes) // 8)))[:8]
    )
    with torch.random.fork_rng(devices=[model.core.device] if torch.cuda.is_available() else []):
        for i in which[rank::world]:
            torch.random.default_generator.manual_seed(1500 + i)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(1500 + i)
            ep = episodes[i]
            start = (ep["length"] - 33) // 2
            row = default_collate([sample(ep, start, doc["stats"], True, horizon=horizon)])
            z = model.latent(row)
            a = model.move(row["action"])
            fn, ctx = model.field(z, row)
            noisy, t, target = corrupt(a, model.core.train_action_scheduler)
            pred = fn(noisy, t)
            err = pred.float() - target.float()
            v, tv, y = corrupt(z[:, :, 1:], model.core.train_video_scheduler)
            xt = torch.cat([z[:, :, :1], v], dim=2)
            c = model.move(row["context"])

            def mse(p, y=y):
                return float((p.float() - y.float()).square().mean())

            entry = {
                "task": ep["task"],
                "episode": ep["id"],
                "action_fm": err.square().mean().item(),
                "action_mae": (
                    err.abs() * t.float().item() / model.core.train_action_scheduler.num_train_timesteps
                )
                .mean()
                .item(),
            }
            if horizon:
                entry.update(forward_diagnostics(model, row, ep, start, z, a, horizon))
            if intent:
                entry["video_fm"] = mse(model.bridge(xt, tv, model.empty[None], a))
            elif model.kind == "none":
                entry["video_fm"] = mse(model.bridge(xt, tv, ctx, None))
            else:
                # Bridge must respond to actions even without the task prompt.
                null = model.empty[None]

                def score(x, xt=xt, tv=tv, null=null):
                    return mse(model.bridge(xt, tv, null, x))

                other = next(x for x in episodes[i + 1 :] + episodes[:i] if x["task"] != ep["task"])
                wrong = model.move(context(bench, PROMPT.format(task=other["instruction"]))[None])
                true = score(a)
                foreign = sample(other, (other["length"] - 33) // 2, doc["stats"], True)["action"]
                ctrls = [
                    score(model.move(foreign[None])),
                    score(a[:, torch.randperm(32)]),
                    score(a.flip(1)),
                    score(hold(a, row, doc)),
                ]
                actual = mse(model.prior(xt, tv, c))
                mismatch = mse(model.prior(xt, tv, wrong))
                entry.update(
                    video_fm=true,
                    controls=ctrls,
                    action_win=sum(true < x for x in ctrls) / len(ctrls),
                    prior_fm=actual,
                    prior_wrong=mismatch,
                    prior_null=mse(model.prior(xt, tv, null)),
                    prompt_win=int(actual < mismatch),
                )
            rows.append(entry)
    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, rows)
        rows = [r for part in parts for r in part]
    result = {k: sum(r[k] for r in rows) / len(rows) for k in ("action_fm", "action_mae", "video_fm")}
    if horizon:
        for key in rows[0]:
            if key.startswith(("forward_", "hold_", "reversed_")):
                result[key] = sum(r[key] for r in rows) / len(rows)
    result["rows"] = rows
    if model.kind != "none" and not intent:
        result["gate"] = gate(rows)
    return result


def validate_checkpoint(checkpoint):
    from nomoswam.config import atomic
    from nomoswam.data.manifest import load_manifest
    from nomoswam.models.nomos import diagnostic_model
    from nomoswam.orchestration.store import lease, models

    meta, folder = models()[checkpoint]
    doc = load_manifest(meta["benchmark"], meta["percent"])
    if doc["hash"] != meta["manifest"]:
        raise ValueError("Checkpoint and validation manifest differ")
    with lease():
        net = diagnostic_model(meta, folder)
        result = validate(net, doc, 0, 1, full=True, intent=meta.get("schedule") == "intent")
    out = folder / "diagnostic.json"
    atomic(out, result)
    return {"path": str(out), "windows": len(result.pop("rows")), **result}
