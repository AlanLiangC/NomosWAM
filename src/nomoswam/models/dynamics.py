"""Predict two horizons from ordered, strictly prefix-masked controls."""

import torch
from torch import nn
from torch.nn import functional as F


class ForwardModel(nn.Module):
    def __init__(self, channels, proprio_dim, action_dim, replan):
        super().__init__()
        mask = torch.arange(32)[None, :] < torch.tensor([replan, 32])[:, None]
        self.register_buffer("prefix", mask[None, :, :, None], persistent=False)
        self.action = nn.Linear(action_dim, 32)
        self.motion = nn.Sequential(
            nn.Linear(32 * 32 + proprio_dim + channels, 256), nn.SiLU(), nn.Linear(256, 128), nn.SiLU()
        )
        self.state = nn.Linear(128, proprio_dim)
        self.patch = nn.Linear(channels, 128)
        self.change = nn.Sequential(nn.SiLU(), nn.Linear(128, channels))

    def forward(self, now, q, action):
        tokens = self.action(action)
        ordered = (tokens[:, None] * self.prefix).flatten(2)
        scene = torch.cat((q, now.mean(1)), -1)[:, None].expand(-1, 2, -1)
        h = self.motion(torch.cat((scene, ordered), -1))
        dz = self.change(h[:, :, None] + self.patch(now)[:, None])
        return now[:, None] + dz, q[:, None] + self.state(h)

    def loss(self, now, q, action, target, future_q, beta):
        z_hat, q_hat = self(now.detach(), q, action)
        z = F.smooth_l1_loss(z_hat.float(), target.float(), reduction="none").mean((0, 2, 3))
        state = F.smooth_l1_loss(q_hat.float(), future_q.float(), reduction="none").mean((0, 2))
        return (z + beta * state).mean(), {
            "forward_z_r": z[0].detach(),
            "forward_z_32": z[1].detach(),
            "forward_q_r": state[0].detach(),
            "forward_q_32": state[1].detach(),
        }
