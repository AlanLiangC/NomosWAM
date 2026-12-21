"""Double-Deconfounded Dual-Arm NomosWAM modules for 6B 3-camera FastWAM on RoboTwin 2.0.

Directly mirrors src/nomoswam/semantic/c2.py at bimanual 14-DOF scale:
1. DualArmControlAffineVisualWorld:
   - Exact hold invariance: E(v, q, A_hold) == 0 identically for both arms
   - Exact pose antisymmetry: E(v, q, (-du_L, -du_R, g_hold)) == -E(v, q, (+du_L, +du_R, g_hold))
   - Pure visual latent prediction Delta_v in R^{1440} (zero proprioception shortcut!)
2. DualArmContrastiveDirection:
   - Trained with multi-task InfoNCE across all 50 RoboTwin tasks (kills the +0.005 shared-motion
     instruction confounding measured in runs/reports/robotwin-v3/effect-audit.json)
3. verify_dual_arm:
   - Stop-gradient causal verification producing unnormalized weights w in [0, 1] with ZERO rewards.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import mlp, sentence
from .rt_wam import REPLAN, Codec
from .rt_wam_effect import FEATURES, unit, visual


class DualArmControlAffineVisualWorld(nn.Module):
    """State-conditioned low-rank Jacobian predicting 3-camera visual latent delta Delta_v in R^1440."""

    def __init__(self, vis_dim=FEATURES, hidden=768, rank=64, bins=6):
        super().__init__()
        if REPLAN % bins != 0:
            raise ValueError(f"REPLAN={REPLAN} must be divisible by bins={bins}")
        codec = Codec()
        ss, so = codec.state
        sa, ao = codec.action
        self.register_buffer("scale", torch.tensor(sa / ss, dtype=torch.float32))
        self.register_buffer("offset", torch.tensor(ao - so * sa / ss, dtype=torch.float32))
        # Physical gripper scale/offset to map normalized gripper q[6], q[13] into [0, 1] openness
        self.register_buffer("q_scale", torch.tensor(ss, dtype=torch.float32))
        self.register_buffer("q_offset", torch.tensor(so, dtype=torch.float32))

        self.vis_dim = vis_dim
        self.rank = rank
        self.bins = bins
        # Per bin: left (6 open-gated + 6 close-gated + 1 dg) + right (6 open-gated + 6 close-gated + 1 dg) = 26
        self.in_dim = bins * 26
        self.enc = mlp(vis_dim + 14, hidden, 768, 2)
        self.to_V = nn.Linear(hidden, self.in_dim * rank)
        self.to_U = nn.Linear(hidden, rank * vis_dim)

    def hold_action(self, q):
        """Exact stationary 24-step normalized action chunk holding current dual-arm q."""
        hold = q.float() * self.scale + self.offset  # (B, 14)
        return hold[:, None, :].expand(-1, REPLAN, -1).clone()

    def action_features(self, q, a):
        """Construct strictly zero-at-hold, pose-antisymmetric dual-arm control features."""
        qf = q.float()
        hold = qf * self.scale + self.offset  # (B, 14)
        delta = a[:, :REPLAN].float() - hold[:, None, :]  # (B, 24, 14)
        bsz = len(qf)
        binned = delta.view(bsz, self.bins, REPLAN // self.bins, 14).mean(2)  # (B, bins, 14)

        # Infer physical gripper openness in [0, 1] strictly from current q (independent of a_pose!)
        # so negating pose deltas (-du_L, -du_R) at g_hold preserves EXACT antisymmetry!
        q_phys = (qf - self.q_offset) / self.q_scale
        g_l = torch.clamp(q_phys[:, 6:7], 0.0, 1.0)[:, :, None]  # (B, 1, 1)
        g_r = torch.clamp(q_phys[:, 13:14], 0.0, 1.0)[:, :, None]

        du_l = binned[:, :, 0:6]
        dg_l = binned[:, :, 6:7]
        du_r = binned[:, :, 7:13]
        dg_r = binned[:, :, 13:14]

        feats = torch.cat(
            [
                (g_l * du_l).flatten(1),
                ((1.0 - g_l) * du_l).flatten(1),
                dg_l.flatten(1),
                (g_r * du_r).flatten(1),
                ((1.0 - g_r) * du_r).flatten(1),
                dg_r.flatten(1),
            ],
            dim=-1,
        )
        return feats

    def forward(self, v, q, a):
        h = self.enc(torch.cat([v.float(), q.float()], dim=-1))
        V = self.to_V(h).view(-1, self.in_dim, self.rank)
        U = self.to_U(h).view(-1, self.rank, self.vis_dim) / (self.rank ** 0.5)
        f = self.action_features(q, a)
        return torch.bmm(torch.bmm(f[:, None, :], V), U).squeeze(1).float()


class DualArmContrastiveDirection(nn.Module):
    """Action-free task-conditioned visual progress direction d(v, q, c) in S^{1439}."""

    def __init__(self, vis_dim=FEATURES, hidden=768):
        super().__init__()
        self.language = nn.Sequential(nn.Linear(4096, 256), nn.LayerNorm(256), nn.SiLU())
        self.register_buffer("lang_center", torch.zeros(4096))
        self.head = mlp(vis_dim + 14 + 256, vis_dim, hidden, 2)

    @torch.no_grad()
    def set_center(self, sent_vecs):
        self.lang_center.copy_(sent_vecs.float().mean(0))

    def encode_sent(self, sent_vec):
        return self.language((sent_vec.float() - self.lang_center))

    def forward_sent(self, v, q, sent_vec):
        h = torch.cat([v.float(), q.float(), self.encode_sent(sent_vec)], dim=-1)
        return F.normalize(self.head(h).float(), dim=-1)

    def forward(self, v, q, text_ctx):
        return self.forward_sent(v, q, sentence(text_ctx))

    def all_task_directions(self, v, q, task_sent_table):
        """Evaluate directions for all K tasks in task_sent_table: (B, K, vis_dim)."""
        bsz = len(v)
        num_k = len(task_sent_table)
        v_rep = v.float()[:, None, :].expand(-1, num_k, -1).reshape(bsz * num_k, -1)
        q_rep = q.float()[:, None, :].expand(-1, num_k, -1).reshape(bsz * num_k, -1)
        t_rep = task_sent_table[None, :, :].expand(bsz, -1, -1).reshape(bsz * num_k, -1)
        return self.forward_sent(v_rep, q_rep, t_rep).reshape(bsz, num_k, -1)


@torch.no_grad()
def verify_dual_arm(
    v_now,
    dv_obs,
    q_now,
    task_ids,
    action_chunk,
    world,
    direction,
    task_sent_table,
    *,
    tau=0.10,
    cos_thresh=0.25,
    cyc_thresh=0.30,
    use_world=True,
):
    """Compute stop-gradient causal verification weights w in [0, 1] for dual-arm transitions."""
    bsz = len(v_now)
    ar = torch.arange(bsz, device=v_now.device)
    u_obs = unit(dv_obs.float())

    d_all = direction.all_task_directions(v_now, q_now, task_sent_table)  # (B, K, 1440)
    sc_obs = (d_all * u_obs[:, None, :]).sum(-1)  # (B, K)
    p_obs = F.softmax(sc_obs / tau, dim=-1)[ar, task_ids]
    cos_obs = sc_obs[ar, task_ids]
    w_obs = p_obs * torch.sigmoid((cos_obs - cos_thresh) / 0.08)

    if not use_world:
        return w_obs, {"w_obs": w_obs.mean().item(), "cos_obs": cos_obs.mean().item()}

    pred_dv = world(v_now, q_now, action_chunk)
    u_pred = unit(pred_dv)
    cyc = (u_obs * u_pred).sum(-1)
    sc_act = (d_all * u_pred[:, None, :]).sum(-1)
    p_act = F.softmax(sc_act / tau, dim=-1)[ar, task_ids]
    cos_act = sc_act[ar, task_ids]

    w_act = (
        p_act
        * torch.sigmoid((cos_act - cos_thresh) / 0.08)
        * torch.sigmoid((cyc - cyc_thresh) / 0.10)
    )
    weights = torch.sqrt((w_obs * w_act).clamp_min(1e-8))
    return weights, {
        "w_obs": w_obs.mean().item(),
        "w_act": w_act.mean().item(),
        "cyc": cyc.mean().item(),
        "cos_obs": cos_obs.mean().item(),
        "cos_act": cos_act.mean().item(),
    }
