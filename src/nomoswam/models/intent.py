"""Training-only visual context. The deployed E1 path is the original language policy."""

import torch
from torch import nn
from torch.nn import functional as F


class IntentProjection(nn.Module):
    def __init__(self, channels, text_dim, length):
        super().__init__()
        self.position = nn.Parameter(torch.randn(1, length, 256) * 0.02)
        self.input = nn.Linear(3 * channels, 256)
        self.output = nn.Sequential(nn.SiLU(), nn.Linear(256, text_dim))

    def forward(self, now, goal, text, route):
        delta = goal - now
        x = self.input(torch.cat((now, delta, now * delta), -1))
        if x.shape[1] > text.shape[1]:
            raise ValueError("Choose a spatial grid that fits the context")
        visual = self.output(x + self.position[:, : x.shape[1]])
        visual = F.pad(visual, (0, 0, 0, text.shape[1] - x.shape[1]))
        return torch.where(route[:, None, None] == 0, text, visual)


@torch.no_grad()
def head_metrics(inputs, pred, target, weights, routes):
    """Exact local contributions to the linear action readout's FM weight gradient."""
    error = pred.float() - target.float()
    per = error.square().mean((1, 2)) * weights
    grad = (2 / error.numel()) * error * weights.reshape(-1, 1, 1)
    by_route = F.one_hot(routes.long(), 3).float()
    # Do not invoke autograd again on a ZeRO-sharded head.
    contrib = torch.bmm(grad.transpose(1, 2), inputs.float())
    norms = (by_route.T @ contrib.flatten(1)).norm(dim=1)
    out = {}
    for j, name in enumerate(("language", "near", "far")):
        out[name + "_count"] = by_route[:, j].sum()
        out[name + "_fm_sum"] = (by_route[:, j] * per).sum()
        out[name + "_head_grad"] = norms[j]
    return out
