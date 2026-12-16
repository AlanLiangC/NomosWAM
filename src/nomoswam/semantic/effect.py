"""Relative credit for task-conditioned changes predicted by a shared forward model."""

import torch
import torch.nn.functional as F
from torch import nn

from .frames import HORIZON
from .model import ACTIONS, FLOW_STEPS, STATE, Dynamics, Language, Policy, fixed, mlp, supervision_times


class EffectPolicy(Policy):
    """Same four Euler steps. Optionally parameterize velocity by its predicted action endpoint."""

    def __init__(self, pretrained=False, endpoint=True, proprio=4.0):
        super().__init__(pretrained, centered=True)
        self.endpoint = endpoint
        self.register_buffer("proprio_gain", torch.tensor(float(proprio)))

    def encode(self, rgb, q):
        return super().encode(rgb, q * self.proprio_gain)

    def imitation(self, cond, action, valid=None):
        if not self.endpoint:
            return super().imitation(cond, action, valid)
        end = action.flatten(1)
        noise = torch.randn_like(end)
        t = supervision_times(len(end), end.device)
        if valid is None:
            return F.mse_loss(self.velocity(cond, torch.lerp(noise, end, t), t), end)
        mask = valid[..., None].expand_as(action).flatten(1)
        target = torch.where(mask, end, noise)
        pred = self.velocity(cond, torch.lerp(noise, target, t), t)
        return ((pred - target).square() * mask).sum() / mask.sum().clamp_min(1)

    def sample(self, cond, noise):
        if not self.endpoint:
            return super().sample(cond, noise)
        x = noise.flatten(1)
        for i in range(FLOW_STEPS):
            t = x.new_full((len(x), 1), i / FLOW_STEPS)
            end = self.velocity(cond, x, t)
            x = torch.lerp(x, end, 1.0 / (FLOW_STEPS - i))
        x = x.reshape(-1, HORIZON, 7).clamp(-1, 1)
        g = x[..., 6:]
        return torch.cat([x[..., :6], g + (torch.where(g > 0, 1.0, -1.0) - g).detach()], -1)


class Direction(nn.Module):
    def __init__(self):
        super().__init__()
        self.language = Language(True)
        self.head = mlp(STATE + 256, STATE, 1024, 2)

    def forward(self, z, text):
        vector = self.head(torch.cat([z, self.language(text)], dim=-1)).float()
        return F.normalize(vector, dim=-1)


def unit(change, balanced=False):
    if balanced:
        # Equal maximum contributions from visual change and physical motion,
        # even when the control objective changes the scale of the visual features.
        return torch.cat([unit(change[..., :512]), unit(change[..., 512:])], -1) * (0.5**0.5)
    # Don't give full credit to an infinitesimal change.
    return change / change.norm(dim=-1, keepdim=True).clamp_min(1.0)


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


class EffectModel(nn.Module):
    def __init__(self, cfg, pretrained=False):
        super().__init__()
        self.cfg = cfg
        self.balanced = cfg.get("balanced", False)
        self.policy = EffectPolicy(pretrained, cfg["endpoint"], cfg["proprio"])
        self.world = Dynamics()
        self.direction = Direction()

    @torch.no_grad()
    def center(self, texts):
        for module in (self.policy, self.direction):
            module.language.center.copy_(texts.mean(0))

    def score(self, now, text, actions):
        """K x B candidates. Neither the expert action nor the future image is a score input."""
        k, n = actions.shape[:2]
        states = now.detach().repeat(k, 1)
        axis = self.direction(now.detach(), text).detach()
        future = fixed(self.world, states, actions.flatten(0, 1))
        return (unit(future - states, self.balanced).reshape(k, n, -1) * axis[None]).sum(-1)

    def align(self, cond, now, text, expert, noise):
        k, n = noise.shape[:2]
        predicted = self.policy.sample(cond.repeat(k, 1), noise.flatten(0, 1))
        actions = torch.cat([expert.detach()[None], predicted.reshape(k, n, HORIZON, 7)])
        scores = self.score(now, text, actions)
        ref, proposed = scores[0].detach(), scores[1:]
        gap = F.relu(ref - self.cfg["tolerance"] - proposed)
        return gap.mean(), (gap > 0).float().mean(), ref.mean(), proposed.mean()

    def components(self, batch, table):
        n = len(batch["task"])
        text = table[batch["task"]]
        z = self.policy.encode(batch["rgb"].flatten(0, 1), batch["q"].flatten(0, 1))
        now, future = z[::2], z[1::2]
        lang = self.policy.language(text)
        cond = torch.cat([now, lang], -1)
        imitation = 0.5 * (
            self.policy.imitation(cond, batch["a"])
            + self.policy.imitation(torch.cat([future, lang], -1), batch["next_a"], batch["next_mask"])
        )
        start, stop = now.detach(), future.detach()
        forecast = self.world(start, batch["a"])
        error = (forecast - stop).square()
        world = error[:, :512].mean() + error[:, 512:].mean() / self.cfg["proprio"] ** 2
        direction = 1 - (self.direction(start, text) * unit(stop - start, self.balanced)).sum(-1).mean()
        noise = z.new_empty((self.cfg["candidates"], n, ACTIONS)).normal_()
        sem, active, ref, proposed = self.align(cond, start, text, batch["a"], noise)
        return imitation, world, direction, sem, active, ref, proposed

    def forward(self, batch, table):
        parts = self.components(batch, table)
        action, world, direction, sem = parts[:4]
        loss = action + 0.25 * world + 0.1 * direction + self.cfg["semantic"] * sem
        return loss, torch.stack(parts).detach()
