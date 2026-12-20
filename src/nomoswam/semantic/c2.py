"""NomosWAM-C2: Double-Deconfounded Semantic Alignment for Action-Free Video Learning.

Three core components addressing the three pathologies of World-Action Models:
1. ControlAffineVisualWorld (kills Action Confounding / "Wishful-Thinking World Model"):
   - Exact hold-invariance: E(z, A_hold) == 0 identically
   - Exact pose antisymmetry: E(z, (-u, g_hold)) == -E(z, (+u, g_hold))
2. ContrastiveDirection (kills Shared-Motion Instruction Confounding):
   - Trained with within-suite instruction InfoNCE + positive progress alignment
   - Yields calibrated posterior p(c | z, Delta_v) ~ exp(PMI) separating clean, wrong-task, and failed clips
3. GenerativeIDM + verify_proposals ("Propose Inversely, Verify Causally", kills Action Hacking):
   - 4-step endpoint flow-matching IDM proposes M sharp on-manifold action chunks
   - Control-Affine WAM + Contrastive Direction select the causally verified proposal and assign
     unnormalized confidence weights w in [0, 1] without differentiating through E_phi into OOD actions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .effect import Direction, EffectPolicy, unit
from .frames import HORIZON
from .model import FLOW_STEPS, mlp, supervision_times


class ControlAffineVisualWorld(nn.Module):
    """Deconfounded Control-Affine Jacobian World Model predicting visual change Delta_v in R^512.

    Delta_v(z, A) = B_open(z)(w_open * u) + B_close(z)(w_close * u) + C(z)(g - g_hold(q))
    Factorized via low-rank state-conditioned Jacobian J(z) = U(z) V(z)^T.
    """

    def __init__(self, state_size=520, vis_dim=512, hidden=512, rank=48, proprio_gain=4.0):
        super().__init__()
        self.vis_dim = vis_dim
        self.rank = rank
        self.proprio_gain = float(proprio_gain)
        self.in_dim = 5 * 6 * 2 + 5  # 5 action pairs * (open-gated 6 + close-gated 6) + 5 delta_g
        self.enc = mlp(state_size, hidden, 512, 2)
        self.to_V = nn.Linear(hidden, self.in_dim * rank)
        self.to_U = nn.Linear(hidden, rank * vis_dim)

    def hold_gripper(self, z):
        """Physical hold-gripper command inferred strictly from current proprioception q[6:8]."""
        q6 = z[:, 518] / self.proprio_gain
        q7 = z[:, 519] / self.proprio_gain
        return torch.tanh(3.0 * ((q6 - q7) - 0.7))

    def hold_action(self, z):
        """Exact stationary action chunk (zero pose velocity, hold current gripper state)."""
        a = z.new_zeros((len(z), HORIZON, 7))
        a[..., 6] = self.hold_gripper(z)[:, None]
        return a

    def action_features(self, z, a):
        ap = a.view(len(a), 5, 2, 7).mean(2)  # (B, 5, 7)
        u = ap[:, :, :6]
        g = ap[:, :, 6:7]
        w_open = 0.5 * (1.0 + g)   # normalized +1 = open in LIBERO
        w_close = 0.5 * (1.0 - g)  # normalized -1 = close in LIBERO
        dg = g - self.hold_gripper(z)[:, None, None]
        return torch.cat([(w_open * u).flatten(1), (w_close * u).flatten(1), dg.flatten(1)], dim=-1)

    def forward(self, z, a):
        h = self.enc(z)
        V = self.to_V(h).view(-1, self.in_dim, self.rank)
        U = self.to_U(h).view(-1, self.rank, self.vis_dim) / (self.rank ** 0.5)
        f = self.action_features(z, a)
        return torch.bmm(torch.bmm(f[:, None, :], V), U).squeeze(1).float()


class ContrastiveDirection(nn.Module):
    """Action-free instruction-conditioned visual progress direction d(z, c) in S^{511}."""

    def __init__(self, state_size=520, vis_dim=512):
        super().__init__()
        self.language = Direction(state_size).language
        self.head = mlp(state_size + 256, vis_dim, 1024, 2)

    def forward(self, z, text):
        return F.normalize(self.head(torch.cat([z, self.language(text)], dim=-1)).float(), dim=-1)

    def suite_directions(self, z, task_ids, table, suite_idx):
        """Evaluate unit directions for all 10 instructions in each sample's suite: (B, 10, 512)."""
        bsz = len(z)
        st = suite_idx[task_ids]
        z_rep = z[:, None].expand(-1, 10, -1).reshape(bsz * 10, -1)
        t_rep = table[st.reshape(-1)]
        return self.forward(z_rep, t_rep).reshape(bsz, 10, -1)


class GenerativeIDM(nn.Module):
    """4-step Endpoint Flow-Matching Inverse Dynamics Proposer: (rgb_t, q_t, rgb_{t+H}) -> M sharp chunks.

    Strictly never receives future proprioception q_{t+H}.
    """

    def __init__(self, pretrained=False, proprio=4.0):
        super().__init__()
        self.encoder = EffectPolicy(pretrained=pretrained, endpoint=True, proprio=proprio)
        self.actions = HORIZON * 7
        self.flow = mlp(520 + 512 + self.actions + 64, self.actions, 1024, 4)
        self.register_buffer("freq", self.encoder.freq.clone())

    def encode_pair(self, rgb_t, q_t, rgb_fut):
        z_t = self.encoder.encode(rgb_t, q_t)
        v_f = self.encoder.encode(rgb_fut, torch.zeros_like(q_t))[:, :512]
        return torch.cat([z_t, v_f], dim=-1)

    def endpoint(self, cond, x, t):
        phase = t * self.freq
        return self.flow(torch.cat((cond, x, phase.cos(), phase.sin()), dim=-1)).float()

    def loss(self, rgb_t, q_t, rgb_fut, action):
        cond = self.encode_pair(rgb_t, q_t, rgb_fut)
        end = action.flatten(1)
        nz = torch.randn_like(end)
        t = supervision_times(len(end), end.device)
        pred = self.endpoint(cond, torch.lerp(nz, end, t), t)
        return (pred - end).square().mean()

    @torch.no_grad()
    def sample_multi(self, rgb_t, q_t, rgb_fut, num_proposals):
        cond = self.encode_pair(rgb_t, q_t, rgb_fut)
        bsz = len(cond)
        c_rep = cond.repeat(num_proposals, 1)
        x = torch.randn(num_proposals * bsz, self.actions, device=cond.device)
        for i in range(FLOW_STEPS):
            t = x.new_full((num_proposals * bsz, 1), i / FLOW_STEPS)
            end = self.endpoint(c_rep, x, t)
            x = torch.lerp(x, end, 1.0 / (FLOW_STEPS - i))
        x = x.reshape(num_proposals, bsz, HORIZON, 7).clamp(-1, 1)
        g = torch.where(x[..., 6:] > 0, 1.0, -1.0)
        return torch.cat([x[..., :6], g], dim=-1)


@torch.no_grad()
def verify_proposals(
    z_now,
    dv_obs,
    task_ids,
    candidates,
    world,
    direction,
    table,
    suite_idx,
    *,
    tau=0.10,
    cos_thresh=0.30,
    cyc_thresh=0.35,
    use_world=True,
):
    """Select the causally verified proposal among M inverse candidates and compute confidence weights w in [0, 1]."""
    num_m, bsz = candidates.shape[:2]
    device = z_now.device
    ar = torch.arange(bsz, device=device)
    tgt = task_ids % 10
    u_obs = unit(dv_obs)

    d_all = direction.suite_directions(z_now, task_ids, table, suite_idx)  # (B, 10, 512)
    sc_obs = (d_all * u_obs[:, None]).sum(-1)  # (B, 10)
    p_obs = F.softmax(sc_obs / tau, dim=-1)[ar, tgt]
    cos_obs = sc_obs[ar, tgt]
    w_obs = p_obs * torch.sigmoid((cos_obs - cos_thresh) / 0.08)

    if not use_world:
        return candidates[0], w_obs, {"w_obs": w_obs.mean().item()}

    pred_dv = world(z_now.repeat(num_m, 1), candidates.flatten(0, 1)).reshape(num_m, bsz, 512)
    u_pred = unit(pred_dv)
    cyc_m = (u_obs[None] * u_pred).sum(-1)  # (M, B)
    sc_act = torch.einsum("mbd,bkd->mbk", u_pred, d_all)  # (M, B, 10)
    p_act_m = F.softmax(sc_act / tau, dim=-1)[:, ar, tgt]
    cos_act_m = sc_act[:, ar, tgt]

    joint = 0.55 * cyc_m + 0.45 * cos_act_m
    best_ix = joint.argmax(dim=0)
    chosen = candidates[best_ix, ar]
    w_act = (
        p_act_m[best_ix, ar]
        * torch.sigmoid((cos_act_m[best_ix, ar] - cos_thresh) / 0.08)
        * torch.sigmoid((cyc_m[best_ix, ar] - cyc_thresh) / 0.10)
    )
    weights = torch.sqrt((w_obs * w_act).clamp_min(1e-8))
    return chosen, weights, {
        "w_obs": w_obs.mean().item(),
        "w_act": w_act.mean().item(),
        "cyc_best": cyc_m[best_ix, ar].mean().item(),
    }
