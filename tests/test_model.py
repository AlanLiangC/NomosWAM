"""CPU tests use the vendor's actual DiT blocks, masks, MoT cache and schedulers."""

import pytest
import torch
from fastwam.models.wan22.fastwam import ActionDiT, FastWAM, MoT
from fastwam.models.wan22.wan_video_dit import WanVideoDiT
from torch import nn

from nomoswam.config import TRAIN
from nomoswam.models.bridge import conditioned_context, merge, positions
from nomoswam.models.nomos import Nomos
from nomoswam.models.prepare import model_args
from nomoswam.objectives import flow

torch.set_num_threads(2)


def tiny(variant="M1"):
    torch.manual_seed(4)
    cfg = model_args("libero")
    for k in ("video_dit_config", "action_dit_config"):
        cfg[k].update(
            hidden_dim=64,
            num_heads=2,
            num_layers=2,
            attn_head_dim=32,
            ffn_dim=96,
            text_dim=32,
            freq_dim=32,
        )
    cfg["video_dit_config"].update(in_dim=8, out_dim=8)
    v = WanVideoDiT(**cfg["video_dit_config"])
    a = ActionDiT(**cfg["action_dit_config"])
    core = FastWAM(
        v,
        a,
        MoT({"video": v, "action": a}),
        nn.Identity(),
        text_dim=32,
        proprio_dim=8,
        action_train_shift=1,
        action_infer_shift=1,
    )
    net = Nomos(core, variant, torch.zeros(6, 32))
    x = torch.randn(2, 8, 3, 4, 8)
    row = {"context": torch.randn(2, 6, 32), "proprio": torch.randn(2, 8)}
    batch = {
        "label": dict(**row, latent=x, action=torch.randn(2, 32, 7)),
        "unlabel": dict(**row, latent=x[:, :, :1], margin=torch.ones(2)),
        "wrong": row["context"].flip(0),
    }
    return net, batch


@pytest.mark.parametrize("variant", TRAIN["variants"])
def test_two_stages(variant):
    net, batch = tiny(variant)
    loss, stats = net(batch)
    assert {"action_fm", "video_fm"} <= stats.keys()
    loss.backward()
    assert net.core.action_expert.head.weight.grad.norm() > 0
    if net.project is not None:
        assert net.project.weight.grad.norm() > 0
    net.zero_grad(set_to_none=True)
    net.set_stage(2)
    loss, stats = net(batch)
    loss.backward()
    assert net.core.action_expert.head.weight.grad.norm() > 0
    assert all(p.grad is None for p in net.core.video_expert.parameters())
    if variant.startswith("M"):
        assert stats["bridge_grad"] > 0
        assert -1 <= stats["head_cosine"] <= 1
    else:
        assert "bridge_grad" not in stats


@pytest.mark.parametrize("variant", ["M1", "M3"])
def test_policy_cannot_read_future_or_clean_action(variant):
    net, batch = tiny(variant)
    row = batch["label"]
    x = torch.randn_like(row["action"])
    t = torch.tensor([10.0, 80.0])
    before = net.field(row["latent"], row)[0](x, t)
    row["latent"][:, :, 1:] = torch.randn_like(row["latent"][:, :, 1:]) * 100
    row["action"].zero_()
    after = net.field(row["latent"], row)[0](x, t)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    with pytest.raises(ValueError):
        net.rollout(row)


def test_masks():
    mask = torch.ones((2, 12, 3), dtype=torch.bool)
    _, m = conditioned_context(
        torch.randn(2, 3, 8),
        mask,
        torch.randn(2, 32, 7),
        nn.Linear(7, 8),
        3,
        4,
        torch.tensor([True, False]),
    )
    assert not m[:, :4, 3:].any()
    assert not m[1, :, 3:].any()
    assert m[0, 4:8, 3:19].all() and not m[0, 4:8, 19:].any()
    assert m[0, 8:, 19:].all() and not m[0, 8:, 3:19].any()
    assert len(positions(32, 64, "cpu", torch.float32).unique(dim=0)) == 32


def test_deploy():
    net, batch = tiny()
    row = batch["label"]
    with torch.no_grad():
        for a in net.adapters:
            a.delta[1].weight.normal_(std=0.01)
        x = torch.randn_like(row["action"])
        t = torch.tensor([1.0, 2.0])
        before = net.field(row["latent"], row)[0](x, t)
        new, _ = tiny()
        new.restore(net.export())
        merge(new.core.video_expert)
        after = new.field(row["latent"], row)[0](x, t)
        torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-5)


def test_sds_sign_and_detachment():
    z = torch.tensor([[2.0]], requires_grad=True)
    eps = torch.tensor([[0.7]])
    t = torch.tensor([0.25])
    noisy = 0.75 * z + 0.25 * eps
    target = torch.tensor([[1.0]])
    v = (noisy - target) / 0.25
    g = flow.sds(noisy, eps, v, t)
    assert not g.requires_grad
    flow.match_gradient(z, g).backward()
    torch.testing.assert_close(z.grad, torch.tensor([[9.0]]))
    assert flow.sds(noisy, eps, eps - z, t).abs().max() < 1e-6


def test_semantic_hinge_zero_and_sparse_feedback():
    net, batch = tiny("M6")
    net.set_stage(2)
    batch["unlabel"]["margin"].fill_(-1e3)
    loss, info = net(batch)
    assert info["semantic_active"] == info["bridge_grad"] == info["sds_scale"] == 0
    assert loss.detach() == info["action_fm"]
    loss.backward()
    assert net.core.action_expert.head.weight.grad.norm() > 0
    assert set(net({"label": batch["label"]}, feedback=False)[1]) == {"action_fm"}
    batch["unlabel"]["margin"].fill_(1e3)
    _, info = net(batch)
    assert info["bridge_grad"] > 0 and info["sds_scale"] > 0


def test_semantic_direction_and_mode_restore():
    net, batch = tiny("M6")
    net.set_stage(2)
    for a in net.adapters:
        a.delta[1].weight.fill_(0.02)
    z = batch["label"]["latent"]
    first, x = z[:, :, :1], z[:, :, 1:]
    eps = torch.randn_like(x)
    t = torch.full((len(x),), 0.45)
    c = batch["label"]["context"]
    g, s, _ = net.semantic_gradient(first, x, c, noise=(t, eps))
    assert g.norm() > 0 and all(a.scale == 1.0 for a in net.adapters)
    with torch.no_grad():
        step = g / g.norm() * 0.01
        improved = net.semantic_score(first, x - step, c, t, eps)
        reversed_ = net.semantic_score(first, x + step, c, t, eps)
        torch.testing.assert_close((improved - reversed_).mean() / 0.02, g.norm(), rtol=0.02, atol=1e-5)
        assert improved.mean() > s.mean() > reversed_.mean()
    assert all(p.grad is None for p in net.parameters())
