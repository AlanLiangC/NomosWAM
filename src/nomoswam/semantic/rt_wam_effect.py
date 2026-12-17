"""Single-stage flow matching and instruction-relative visual effect alignment."""

import torch
import torch.nn.functional as F
from torch import nn

from .model import fixed, mlp, sentence
from .rt_wam import DTYPE, REPLAN, Codec, adapt, prefill, velocity

FEATURES = 48 * 6 * 5
METRICS = (
    "action_loss",
    "world_loss",
    "direction_loss",
    "semantic_loss",
    "semantic_active",
    "reference_score",
    "candidate_score",
    "grad_norm",
)


def visual(latent):
    # The top four pooled rows are head camera, the last two are wrists.
    return F.avg_pool2d(latent.squeeze(2).float(), 4).flatten(1)


def unit(x):
    # A motionless candidate cannot get full credit for a tiny predicted change.
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1.0)


class VisualEffect(nn.Module):
    """Arm state conditions the prediction, but never contributes to the score vector."""

    def __init__(self):
        super().__init__()
        codec = Codec()
        ss, so = codec.state
        sa, ao = codec.action
        self.register_buffer("scale", torch.tensor(sa / ss))
        self.register_buffer("offset", torch.tensor(ao - so * sa / ss))
        self.world = mlp(FEATURES + 14 + REPLAN * 14, FEATURES, 768, 3)
        self.language = nn.Sequential(nn.Linear(4096, 256), nn.LayerNorm(256), nn.SiLU())
        self.direction = mlp(FEATURES + 14 + 256, FEATURES, 768, 2)

    def inputs(self, state, q, a):
        # Express target motion relative to holding q, in the released policy's coordinates.
        hold = q * self.scale + self.offset
        delta = a[:, :REPLAN].float() - hold[:, None]
        return torch.cat([state, q, delta.flatten(1)], 1)

    def axis(self, state, q, text):
        return F.normalize(
            self.direction(torch.cat([state, q, self.language(sentence(text))], 1)).float(), dim=1
        )

    def losses(self, now, future, q, text, expert, candidate, tolerance):
        state = visual(now).detach()
        target = (visual(future) - state).detach()
        axis = self.axis(state, q, text)
        # Subtract the model's own no-op prediction on the same scene. This
        # cancels a purely state-dependent prediction of the next observation.
        ref = self.inputs(state, q, expert)
        noop = torch.cat([state, q, ref.new_zeros(len(ref), REPLAN * 14)], 1)
        base, pred = self.world(torch.cat([noop, ref])).float().chunk(2)
        effect = pred - base
        world = F.mse_loss(effect, target) + 1 - (unit(effect) * unit(target)).sum(1).mean()
        direction = 1 - (axis * unit(target)).sum(1).mean()
        reference = (unit(effect.detach()) * axis.detach()).sum(1)
        # Only the candidate receives gradients from semantic alignment.
        proposal = self.inputs(state, q, candidate)
        y = fixed(self.world, proposal).float() - base.detach()
        score = (unit(y) * axis.detach()).sum(1)
        gap = F.relu(reference - tolerance - score)
        return world, direction, gap.mean(), (gap > 0).float().mean(), reference.mean(), score.mean()


class Alignment(nn.Module):
    """Trainable parameters only. Frozen FastWAM owns the very same adapter modules."""

    def __init__(self, net, cfg):
        super().__init__()
        self.policy = adapt(net, cfg)
        self.proxy = VisualEffect().to(net.device)
        self.cfg = cfg

    def losses(self, net, batch):
        z, future, q, ctx, expert, valid = batch
        cache = prefill(net, z, q, ctx)
        # Flow matching uses the release's sign, continuous time law and time weights.
        scheduler = net.train_action_scheduler
        t = scheduler.sample_training_t(len(q), q.device, torch.float32)
        noise = torch.randn_like(expert)
        x = scheduler.add_noise(expert, noise, t)
        v = velocity(net, cache, x.to(DTYPE), t.to(DTYPE)).float()
        err = (v - (noise - expert)).square().mean(2)
        fm = ((err * valid).sum(1) / valid.sum(1) * scheduler.training_weight(t)).mean()

        # Independent pure noise, never a noisy demonstration. Truncate the
        # derivative at the midpoint and backpropagate through the last Euler step.
        with torch.no_grad():
            a = torch.randn_like(expert).to(DTYPE)
            mid = a - 0.5 * velocity(net, cache, a, a.new_full((len(q),), 1000))
        candidate = mid.float() - 0.5 * velocity(net, cache, mid, mid.new_full((len(q),), 500)).float()
        parts = self.proxy.losses(z, future, q, ctx, expert, candidate, self.cfg["tolerance"])
        return (fm, *parts)

    def forward(self, net, batch):
        parts = self.losses(net, batch)
        fm, world, direction, semantic = parts[:4]
        loss = fm + 0.25 * world + 0.1 * direction + self.cfg["semantic"] * semantic
        return loss, torch.stack(parts).detach()
