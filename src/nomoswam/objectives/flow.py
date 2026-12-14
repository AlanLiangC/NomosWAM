"""Wan uses z_t = (1-t) z + t eps, with timesteps in [0,1000]."""

import torch
from torch.nn import functional as F


def expand(v, x):
    return v.reshape(-1, *([1] * (x.ndim - 1)))


def corrupt(x, schedule):
    t = schedule.sample_training_t(len(x), x.device, x.dtype)
    eps = torch.randn_like(x)
    return schedule.add_noise(x, eps, t), t, eps - x


def flow_loss(pred, target, scheduler, t):
    mse = (pred.float() - target.float()).square().flatten(1).mean(1)
    return (mse * scheduler.training_weight(t)).mean()


def guided(pos, neg, scale):
    return neg.float() + scale * (pos.float() - neg.float())


def sds(noisy, noise, velocity, tau):
    tau = expand(tau.float(), noisy)
    pred = noisy.float() + (1 - tau) * velocity.float()
    return (((1 - tau) / tau) * (pred - noise.float())).detach()


def double_cfg(text, null_text, action, null_action):
    return ((text.float() - null_text.float()) - (action.float() - null_action.float())).detach()


def semantic_score(conditional, empty, target):
    """Per-example improvement over the same noisy future without text."""
    pos, neg = conditional.float(), empty.float()
    # Factored difference avoids subtracting nearly equal large scalar MSEs.
    return ((neg - pos) * (neg + pos - 2 * target.float())).flatten(1).mean(1)


def semantic_loss(score, margin):
    return -score if margin is None else (margin - score).relu()


def match_gradient(x, grad):
    return (x.float() * grad.detach().float()).mean()


def integrate(x, schedule, steps, retain, fn):
    """Truncated ODE gradient. A frozen network can still differentiate its input."""
    ts, ds = schedule.build_inference_schedule(steps, x.device, x.dtype)
    grad = torch.is_grad_enabled()
    for i, (t, d) in enumerate(zip(ts, ds)):
        with torch.set_grad_enabled(grad and i >= steps - retain):
            x = schedule.step(fn(x, t.expand(len(x))), d, x)
    return x


def gradient_stats(g, ref):
    g, ref = g.float().flatten(1), ref.float().flatten(1)
    return g.norm(), ref.norm(), F.cosine_similarity(g, ref, dim=1).mean()
