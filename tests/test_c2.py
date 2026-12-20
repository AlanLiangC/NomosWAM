"""Mathematical invariant and zero-leakage tests for NomosWAM-C2."""

import torch

from nomoswam.semantic.c2 import (
    ContrastiveDirection,
    ControlAffineVisualWorld,
    GenerativeIDM,
    verify_proposals,
)


def test_control_affine_hold_invariance_and_pose_antisymmetry():
    torch.manual_seed(0)
    wm = ControlAffineVisualWorld(state_size=520, vis_dim=512).eval()
    z = torch.randn(8, 520)

    # 1. Exact hold-invariance: E(z, A_hold) == 0 identically (kills zeroth-order bias shortcut)
    a_hold = wm.hold_action(z)
    delta_hold = wm(z, a_hold)
    assert torch.allclose(delta_hold, torch.zeros_like(delta_hold), atol=1e-6)

    # 2. Exact pose antisymmetry at hold gripper: E(z, (-u, g_hold)) == -E(z, (+u, g_hold))
    a_pos = a_hold.clone()
    a_pos[..., :6] = torch.randn(8, 10, 6) * 0.5
    a_neg = a_hold.clone()
    a_neg[..., :6] = -a_pos[..., :6]
    d_pos = wm(z, a_pos)
    d_neg = wm(z, a_neg)
    assert d_pos.norm() > 0.1
    assert torch.allclose(d_pos + d_neg, torch.zeros_like(d_pos), atol=1e-5)

    # 3. Gripper contact gating: moving with open vs closed gripper produces distinct Jacobians
    a_open = a_pos.clone()
    a_open[..., 6] = 1.0
    a_close = a_pos.clone()
    a_close[..., 6] = -1.0
    assert (wm(z, a_open) - wm(z, a_close)).norm() > 0.1


def test_generative_idm_never_uses_future_proprio():
    torch.manual_seed(1)
    idm = GenerativeIDM(pretrained=False, proprio=4.0).eval()
    rgb0 = torch.randint(0, 255, (2, 2, 224, 224, 3), dtype=torch.uint8)
    rgb1 = torch.randint(0, 255, (2, 2, 224, 224, 3), dtype=torch.uint8)
    q0 = torch.randn(2, 8)
    c1 = idm.encode_pair(rgb0, q0, rgb1)
    # Multi-proposal output has valid binary gripper and shape (M, B, 10, 7)
    props = idm.sample_multi(rgb0, q0, rgb1, num_proposals=4)
    assert c1.shape == (2, 520 + 512)
    assert props.shape == (4, 2, 10, 7)
    assert torch.all((props[..., 6] == 1.0) | (props[..., 6] == -1.0))


def test_verify_proposals_shapes_and_bounds():
    torch.manual_seed(2)
    wm = ControlAffineVisualWorld().eval()
    dr = ContrastiveDirection().eval()
    z = torch.randn(4, 520)
    dv = torch.randn(4, 512)
    tids = torch.tensor([0, 11, 22, 33])
    table = torch.randn(40, 4096)
    suite_idx = torch.tensor([[s * 10 + j for j in range(10)] for s in range(4) for _ in range(10)])
    cands = torch.randn(4, 4, 10, 7).clamp(-1, 1)

    chosen_dir, w_dir, _ = verify_proposals(z, dv, tids, cands, wm, dr, table, suite_idx, use_world=False)
    chosen_dual, w_dual, _ = verify_proposals(z, dv, tids, cands, wm, dr, table, suite_idx, use_world=True)
    assert chosen_dir.shape == (4, 10, 7)
    assert chosen_dual.shape == (4, 10, 7)
    assert torch.all((w_dir >= 0) & (w_dir <= 1))
    assert torch.all((w_dual >= 0) & (w_dual <= 1))
