"""A single joint update. Only the observed transitions can train the world and value heads."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .frames import HORIZON

STATE = 512 + 8
ACTIONS = HORIZON * 7
FLOW_STEPS = 4


def supervision_times(count, device):
    # Randomly shuffled demonstrations. Give the exact deployment nodes half the mass.
    # Otherwise only the semantic term regularly sees these four Fourier embeddings.
    n = count // 2
    grid = torch.arange(n, device=device).remainder(FLOW_STEPS).float() / FLOW_STEPS
    return torch.cat([grid, torch.rand(count - n, device=device)])[:, None]


def sentence(tokens):
    """Mean of unpadded frozen T5 token embeddings, never a learned task index."""
    keep = tokens.ne(0).any(-1).float()
    return F.layer_norm(tokens.float().sum(-2) / keep.sum(-1, keepdim=True).clamp_min(1), (4096,))


class Language(nn.Sequential):
    def __init__(self, centered):
        super().__init__(nn.Linear(4096, 256), nn.LayerNorm(256), nn.SiLU())
        # A fixed training-prompt mean travels with each exported v2 policy.
        self.register_buffer("center", torch.zeros(4096) if centered else None)

    def forward(self, text):
        if self.center is not None:
            text = F.layer_norm(text - self.center, (4096,))
        return super().forward(text)


def mlp(inputs, outputs, width, layers):
    body = []
    for _ in range(layers):
        body.extend([nn.Linear(inputs, width), nn.LayerNorm(width), nn.SiLU()])
        inputs = width
    return nn.Sequential(*body, nn.Linear(width, outputs))


class Policy(nn.Module):
    def __init__(self, pretrained=False, centered=False, *, state_size=STATE, action_dim=7):
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.Sequential(*list(base.children())[:-2])
        self.spatial = nn.Sequential(
            nn.Conv2d(512, 64, 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(1024, 256),
            nn.LayerNorm(256),
        )
        self.language = Language(centered)
        self.action_dim = action_dim
        self.actions = HORIZON * action_dim
        self.flow = mlp(state_size + 256 + self.actions + 64, self.actions, 1024, 4)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]) * 255)
        self.register_buffer("freq", torch.logspace(0, 2, 32) * math.pi)

    def encode(self, rgb, q):
        # B,V,H,W,C -> 2B,C,H,W, channels-last on CUDA.
        x = ((rgb.flatten(0, 1).float() - self.mean) / self.std).permute(0, 3, 1, 2)
        z = self.spatial(self.backbone(x)).reshape(len(q), 512)
        return torch.cat([z.float(), q], -1)

    def velocity(self, cond, x, t):
        phase = t * self.freq
        return self.flow(torch.cat((cond, x, phase.cos(), phase.sin()), -1)).float()

    def imitation(self, cond, action, valid=None):
        end = action.flatten(1)
        noise = torch.randn_like(end)
        t = supervision_times(len(end), end.device)
        if valid is None:
            return F.mse_loss(self.velocity(cond, torch.lerp(noise, end, t), t), end - noise)
        # Unexecuted controls cannot affect the input or the target.
        mask = valid[..., None].expand_as(action).flatten(1)
        end = torch.where(mask, end, noise)
        error = self.velocity(cond, torch.lerp(noise, end, t), t) - (end - noise)
        return (error.square() * mask).sum() / mask.sum().clamp_min(1)

    def sample(self, cond, noise):
        x = noise.flatten(1)
        for i in range(FLOW_STEPS):
            t = x.new_full((len(x), 1), i / FLOW_STEPS)
            x = x + self.velocity(cond, x, t) / FLOW_STEPS
        x = x.reshape(-1, HORIZON, 7).clamp(-1, 1)
        # Exact binary forward command, straight-through surrogate for the gripper derivative.
        g = x[..., 6:]
        binary = torch.where(g > 0, 1.0, -1.0)
        return torch.cat([x[..., :6], g + (binary - g).detach()], -1)

    def forward(self, rgb, q, text, noise):
        cond = torch.cat((self.encode(rgb, q), self.language(text)), -1)
        return self.sample(cond, noise)


class Dynamics(nn.Module):
    """One language-blind transition, shared across the five consecutive action pairs."""

    def __init__(self, state_size=STATE, action_dim=7):
        super().__init__()
        self.pair_size = 2 * action_dim
        self.controls = nn.Linear(self.pair_size, 128)
        self.transition = mlp(state_size + 128, state_size, 1024, 3)

    def forward(self, state, action, executed=None):
        # A missing second control is distinct from a real command (gripper is +/-1).
        # Skip the complete residual, including its bias, for unexecuted pairs.
        if executed is not None:
            valid = torch.arange(HORIZON, device=action.device) < executed[:, None]
            action = torch.where(valid[..., None], action, 0.0)
            lengths = valid.view(-1, HORIZON // 2, 2).sum(2).float()
        for i, controls in enumerate(action.reshape(len(state), HORIZON // 2, self.pair_size).unbind(1)):
            change = self.transition(torch.cat((state, self.controls(controls)), -1))
            stride = 2 if executed is None else lengths[:, i : i + 1]
            state = state + change.float() * (stride / HORIZON)
        return state


class Value(nn.Module):
    def __init__(self, centered=False):
        super().__init__()
        self.language = Language(centered)
        self.score = mlp(STATE + 256 + 1, 1, 512, 2)

    def forward(self, z, text, remaining):
        x = torch.cat([z, self.language(text), remaining[:, None] / 700.0], -1)
        return self.score(x).flatten().float()

    def endpoint(self, state, table):
        """Query all commands at zero remaining time, with the same state for every command."""
        b, t = len(state), len(table)
        x = torch.cat(
            [
                state[:, None].expand(-1, t, -1),
                self.language(table)[None].expand(b, -1, -1),
                state.new_zeros(b, t, 1),
            ],
            -1,
        )
        return self.score(x).squeeze(-1).float()


def outcome_loss(logits, targets):
    # Give equal weight to positive and negative groups when both are observed.
    hit, miss = targets == 1, targets == 0
    positive = (F.softplus(-logits) * hit).sum(1) / hit.sum(1).clamp_min(1)
    negative = (F.softplus(logits) * miss).sum(1) / miss.sum(1).clamp_min(1)
    groups = hit.any(1).float() + miss.any(1).float()
    return ((positive + negative) / groups.clamp_min(1)).mean()


def fixed(module, *args):
    """Detach weights only on this edge. Derivatives w.r.t. actions must survive."""
    params = {k: p.detach() for k, p in module.named_parameters()}
    return torch.func.functional_call(module, params, args)


def shortfall(reference, candidate, mask, tolerance):
    gap = F.relu(reference.detach() - candidate - tolerance)
    return (gap * mask).mean(), ((gap > 0) & mask).float().mean()


def reachability_loss(logits, positive, unlabeled, prior):
    """Non-negative positive/unlabeled risk on the pool without a witnessed continuation.

    Positive examples are witnessed continuations. We never assign a hard negative to
    a failed attempt with time left. A zero budget belongs to the predicate loss.
    """

    def mean(x, valid):
        return (x * valid).sum() / valid.sum().clamp_min(1)

    # Use bounded squared error for the PU correction: a few overconfident
    # positive logits must not erase all evidence from the uncertain group.
    p = logits.float().sigmoid()
    positive_error = mean((1 - p).square(), positive)
    negative = mean(p.square(), unlabeled) - prior * mean(p.square(), positive)
    return prior * positive_error + F.relu(negative)


class SemanticModel(nn.Module):
    def __init__(self, weights, pretrained=False):
        super().__init__()
        self.weights = weights
        self.candidates = weights.get("candidates", 1)
        self.sufficient = weights.get("sufficient_score", 1.0)
        self.prior = weights.get("positive_prior", 0.5)
        if self.candidates < 1 or not 0 < self.prior < 1 or not 0 < self.sufficient <= 1:
            raise ValueError("Invalid reachability settings")
        centered = weights.get("center_text", False)
        self.policy = Policy(pretrained, centered)
        self.world = Dynamics()
        self.value = Value(centered)

    def scores(self, cond, now, expert, text, budget, noise=None):
        """Candidate-major order. Never select a single winning action as a regression target."""
        k = self.candidates
        if noise is None:
            noise = now.new_empty((k * len(now), ACTIONS)).normal_()
        proposed = self.policy.sample(cond.repeat(k, 1), noise)
        actions = torch.cat([expert.detach(), proposed])
        state = fixed(self.world, now.detach().repeat(k + 1, 1), actions)
        scores = fixed(self.value, state, text.repeat(k + 1, 1), budget.repeat(k + 1)).sigmoid()
        return scores.reshape(k + 1, len(now))

    def alignment(self, cond, now, expert, text, budget, *, diagnostics=False):
        scores = self.scores(cond, now, expert, text, budget)
        ref, candidates = scores[0], scores[1:]
        tolerance = self.weights["tolerance"]
        # A high-scoring alternative need not beat a nearly perfect reference.
        target = ref.clamp_max(self.sufficient + tolerance)
        valid = budget >= 0
        loss, active = shortfall(target, candidates, valid, tolerance)
        if diagnostics:
            return (
                loss,
                active,
                ref.mean(),
                candidates.mean(),
                (candidates >= self.sufficient).float().mean(),
                torch.stack(
                    [
                        torch.ones_like(ref) * self.candidates,
                        ((target - candidates) > tolerance).float().sum(0),
                        ref * self.candidates,
                        candidates.sum(0),
                    ],
                    dim=1,
                ).detach(),
            )
        return loss, active

    def forward(self, batch, replay, text_table, tally=None):
        n = len(batch["task"])
        keys = ("rgb", "q", "a", "task", "h")
        rows = batch if replay is None else {k: torch.cat([batch[k], replay[k]]) for k in keys}
        text = text_table[rows["task"]]
        z = self.policy.encode(rows["rgb"].flatten(0, 1), rows["q"].flatten(0, 1))
        now, future = z[::2], z[1::2]
        language = self.policy.language(text[:n])
        cond = torch.cat((now[:n], language), -1)
        fm = 0.5 * (
            self.policy.imitation(cond, batch["a"])
            + self.policy.imitation(
                torch.cat((future[:n], language), -1), batch["next_a"], batch["next_mask"]
            )
        )
        lengths = torch.full_like(batch["task"], HORIZON)
        if replay is not None:
            lengths = torch.cat((lengths, replay["executed"]))
        prediction = self.world(now.detach(), rows["a"], lengths)
        error = (prediction - future.detach()).square()
        world = (error[:, :512].mean(1) + error[:, 512:].mean(1)).mean()

        # The remaining demonstrated controls witness reachability. Show the critic
        # both the tight witnessed horizon and the normal simulator time budget.
        h = rows["h"].clone()
        h[:n:2] = batch["suffix"][::2]
        after_h = h - lengths
        online = torch.arange(len(now), device=now.device) >= n
        success = ~online
        if replay is not None:
            success[n:] = replay["y"].bool()
        budgets = torch.cat([h, after_h, after_h])
        logits = self.value(torch.cat([now, future, prediction]).detach(), text.repeat(3, 1), budgets)
        value = reachability_loss(
            logits, success.repeat(3) & (budgets > 0), (~success).repeat(3) & (budgets > 0), self.prior
        )

        zero = fm.new_zeros(())
        endpoint = achieved_fm = reached = reassigned = partial = zero
        if replay is not None:
            # Actual predicates also teach V to read the forecast of the executed
            # prefix. Detaching both states prevents the classifier from changing F.
            ends = torch.cat([future[n:], prediction[n:]]).detach()
            endpoint = outcome_loss(
                self.value.endpoint(ends, text_table), replay["outcomes"].repeat(2, 1)
            )
            achieved = replay["achieved"]
            hit = achieved >= 0
            target = self.policy.language(text_table[achieved.clamp_min(0)])
            executed = torch.arange(HORIZON, device=now.device) < replay["executed"][:, None]
            achieved_fm = self.policy.imitation(
                torch.cat((now[n:], target), -1), replay["a"], hit[:, None] & executed
            )
            reached = hit.float().mean()
            reassigned = (hit & (achieved != replay["task"])).float().mean()
            partial = (replay["executed"] < HORIZON).float().mean()

        sem, active, reference, candidate, sufficient, counts = self.alignment(
            cond, now[:n], batch["a"], text[:n], after_h[:n], diagnostics=True
        )
        if tally is not None:
            tally.index_add_(0, batch["task"], counts)
        total = (
            fm
            + self.weights["world"] * world
            + self.weights["value"] * value
            + self.weights["endpoint"] * endpoint
            + self.weights["achieved_fm"] * achieved_fm
            + self.weights["semantic"] * sem
        )
        metrics = [
            fm,
            world,
            value,
            sem,
            active,
            endpoint,
            achieved_fm,
            reached,
            reassigned,
            partial,
            reference,
            candidate,
            sufficient,
        ]
        return total, torch.stack(metrics).detach()
