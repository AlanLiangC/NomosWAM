"""Relative credit for task-conditioned changes predicted by a shared forward model."""

import torch
import torch.nn.functional as F
from torch import nn

from nomoswam.config import BENCH

from .frames import HORIZON
from .model import FLOW_STEPS, STATE, Dynamics, Language, Policy, fixed, mlp, supervision_times


class EffectPolicy(Policy):
    """Same four Euler steps. Optionally parameterize velocity by its predicted action endpoint."""

    def __init__(self, pretrained=False, endpoint=True, proprio=4.0, benchmark="libero", motion=False):
        spec = BENCH[benchmark]
        super().__init__(
            pretrained, centered=True, state_size=512 + spec["state_dim"], action_dim=spec["action_dim"]
        )
        self.benchmark = benchmark
        if benchmark == "robotwin" and not endpoint:
            raise ValueError("RoboTwin uses clean action prediction")
        self.endpoint = endpoint
        if motion and benchmark != "robotwin":
            raise ValueError("The history adapter expects two 7-DOF arms")
        self.motion = None
        if motion:
            self.motion = nn.Sequential(nn.Linear(28, 256), nn.SiLU(), nn.Linear(256, 526, bias=False))
            nn.init.zeros_(self.motion[-1].weight)
        self.register_buffer("proprio_gain", torch.tensor(float(proprio)))

    def encode(self, rgb, q):
        return super().encode(rgb, q * self.proprio_gain)

    def with_history(self, z, deltas):
        if self.motion is None:
            return z
        if deltas is None or deltas.shape != (len(z), 2, 14):
            raise ValueError("Expected measured changes over 5 and 10 control ticks")
        # The adapter is zero at initialization. Keep a fraction of motion-free
        # inputs during training so an interrupted movement can be restarted.
        h = deltas.flatten(1) * 8.0
        if self.training:
            h = h * (torch.rand_like(h[:, :1]) >= 0.2)
        return z + self.motion(h).float()

    def forward(self, rgb, q, text, noise, deltas=None):
        z = self.with_history(self.encode(rgb, q), deltas)
        return self.sample(torch.cat([z, self.language(text)], dim=-1), noise)

    def imitation(self, cond, action, valid=None, *, precision=0.0, epsilon=0.01):
        if not self.endpoint:
            return super().imitation(cond, action, valid)
        end = action.flatten(1)
        noise = torch.randn_like(end)
        t = supervision_times(len(end), end.device)
        mask = None if valid is None else valid[..., None].expand_as(action).flatten(1)
        target = end if mask is None else torch.where(mask, end, noise)
        pred = self.velocity(cond, torch.lerp(noise, target, t), t)
        error = (pred - target).square()
        if precision:
            # Extra slope on small tracking errors without dropping the quadratic tail.
            error = error + precision * (torch.sqrt(error + epsilon**2) - epsilon)
        if mask is None:
            return error.mean()
        return (error * mask).sum() / mask.sum().clamp_min(1)

    def sample(self, cond, noise):
        if not self.endpoint:
            return super().sample(cond, noise)
        x = noise.flatten(1)
        for i in range(FLOW_STEPS):
            t = x.new_full((len(x), 1), i / FLOW_STEPS)
            end = self.velocity(cond, x, t)
            x = torch.lerp(x, end, 1.0 / (FLOW_STEPS - i))
        x = x.reshape(-1, HORIZON, self.action_dim)
        if self.benchmark == "robotwin":
            # Both grippers are continuous, including intermediate closing commands.
            arms = x.view(-1, HORIZON, 2, 7)
            return torch.cat([arms[..., :6].clamp(-5, 5), arms[..., 6:].clamp(-1, 1)], -1).flatten(2)
        x = x.clamp(-1, 1)
        g = x[..., 6:]
        return torch.cat([x[..., :6], g + (torch.where(g > 0, 1.0, -1.0) - g).detach()], -1)


class Direction(nn.Module):
    def __init__(self, state_size=STATE):
        super().__init__()
        self.language = Language(True)
        self.head = mlp(state_size + 256, state_size, 1024, 2)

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
        bench = cfg.get("benchmark", "libero")
        state_size = 512 + BENCH[bench]["state_dim"]
        self.policy = EffectPolicy(
            pretrained, cfg["endpoint"], cfg["proprio"], bench, motion=cfg.get("motion", False)
        )
        self.world = Dynamics(state_size, self.policy.action_dim)
        self.direction = Direction(state_size)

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
        actions = torch.cat(
            [expert.detach()[None], predicted.reshape(k, n, HORIZON, self.policy.action_dim)]
        )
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
        # Only the policy sees synthetic tracking errors. The observed transition,
        # direction target and common start used to score actions remain clean.
        policy_z = z
        sigma = self.cfg.get("proprio_noise", 0)
        if sigma and self.training:
            joints = z[:, 512:].reshape(-1, 2, 7)
            jitter = torch.randn_like(joints[..., :6]) * (sigma * self.cfg["proprio"])
            noisy = torch.cat([joints[..., :6] + jitter, joints[..., 6:]], -1)
            policy_z = torch.cat([z[:, :512], noisy.flatten(1)], -1)
        if self.policy.motion is not None:
            policy_z = self.policy.with_history(policy_z, batch["deltas"].flatten(0, 1))
        cond = torch.cat([policy_z[::2], lang], -1)
        after = torch.cat([policy_z[1::2], lang], -1)
        precision = {
            "precision": self.cfg.get("precision_weight", 0.0),
            "epsilon": self.cfg.get("precision_epsilon", 0.01),
        }
        imitation = 0.5 * (
            self.policy.imitation(cond, batch["a"], **precision)
            + self.policy.imitation(after, batch["next_a"], batch["next_mask"], **precision)
        )
        start, stop = now.detach(), future.detach()
        forecast = self.world(start, batch["a"])
        error = (forecast - stop).square()
        world = error[:, :512].mean() + error[:, 512:].mean() / self.cfg["proprio"] ** 2
        direction = 1 - (self.direction(start, text) * unit(stop - start, self.balanced)).sum(-1).mean()
        noise = z.new_empty((self.cfg["candidates"], n, self.policy.actions)).normal_()
        sem, active, ref, proposed = self.align(cond, start, text, batch["a"], noise)
        return imitation, world, direction, sem, active, ref, proposed

    def forward(self, batch, table):
        parts = self.components(batch, table)
        action, world, direction, sem = parts[:4]
        loss = action + 0.25 * world + 0.1 * direction + self.cfg["semantic"] * sem
        return loss, torch.stack(parts).detach()
