import pytest
import torch

from nomoswam.config import config, read
from nomoswam.evaluation.worker import Policy
from nomoswam.semantic.effect import EffectModel, EffectPolicy, unit
from nomoswam.semantic.effect_train import smooth
from nomoswam.semantic.train import checkpoint


def effect_cfg(**kw):
    return {**config("experiment/quick_effect"), "endpoint": True, "semantic": 0.05, **kw}


@pytest.mark.parametrize("balanced", [False, True])
def test_directional_objective_controls_only_policy(balanced):
    torch.manual_seed(118)
    model = EffectModel(effect_cfg(tolerance=0, balanced=balanced))
    start = torch.randn(24, 520, requires_grad=True)
    text = torch.randn(24, 4096)
    expert = torch.randn(24, 10, 7, requires_grad=True)
    noise = torch.randn(2, 24, 70)
    cond = torch.cat([start.detach(), model.policy.language(text)], -1)
    loss, active, *_ = model.align(cond, start, text, expert, noise)
    assert 0 < active < 1
    loss.backward()
    assert start.grad is None and expert.grad is None
    assert all(p.grad is None for net in (model.world, model.direction) for p in net.parameters())
    assert model.policy.flow[-1].weight.grad.norm() > 0
    assert model.policy.language[0].weight.grad.norm() > 0


def test_same_effect_scores_and_score_depends_on_instruction():
    torch.manual_seed(7)
    model = EffectModel(effect_cfg())
    state = torch.randn(8, 520)
    text = torch.randn(8, 4096)
    a = torch.randn(8, 10, 7)
    score = model.score(state, text, a.repeat(2, 1, 1, 1))
    torch.testing.assert_close(score[0], score[1])
    assert not torch.allclose(score, model.score(state, text.roll(1, 0), a.repeat(2, 1, 1, 1)))
    x = torch.randn(4, 520)
    torch.testing.assert_close(unit(x), unit(x * 2))
    torch.testing.assert_close(unit(x, True), unit(x * 2, True))
    assert torch.count_nonzero(unit(torch.zeros_like(x), True)) == 0


def test_endpoint_uses_deployment_schedule_and_masks_tail(monkeypatch):
    policy = EffectPolicy()
    cond = torch.zeros(4, 776)
    action = torch.randn(4, 10, 7)
    mask = torch.arange(10)[None, :].expand(4, -1) < 3
    torch.manual_seed(64)
    before = policy.imitation(cond, action, mask)
    action[~mask] = -200
    torch.manual_seed(64)
    torch.testing.assert_close(policy.imitation(cond, action, mask), before)
    times = []

    def prediction(c, x, t):
        times.append(float(t[0]))
        return torch.full_like(x, 0.3)

    monkeypatch.setattr(policy, "velocity", prediction)
    a = policy.sample(cond, torch.randn(4, 70))
    assert times == [0.0, 0.25, 0.5, 0.75]
    torch.testing.assert_close(a[..., :6], torch.full((4, 10, 6), 0.3))
    assert (a[..., 6] == 1).all()


def test_ema_export_roundtrip_and_backward_compatibility(tmp_path):
    cfg = effect_cfg(seed=42)
    model, ema = EffectModel(cfg), EffectModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters())
    smooth(ema, model, 1, 0.99)
    with torch.no_grad():
        model.policy.flow[-1].bias.fill_(1.0)
    checkpoint(tmp_path, cfg, {"hash": "test", "stats": {}}, 10, 10, model, optimizer, True, ema=ema)
    out = tmp_path / "checkpoints" / "s1-0000010"
    meta = read(out / "meta.json")
    reloaded = Policy((meta, out), device="cpu")
    assert reloaded.net.endpoint and reloaded.net.proprio_gain.item() == 4
    for k, v in reloaded.net.state_dict().items():
        torch.testing.assert_close(v, ema.policy.state_dict()[k])
    with torch.no_grad():
        net = ema.policy
        batch = (
            torch.randint(256, (1, 2, 64, 64, 3), dtype=torch.uint8),
            torch.randn(1, 8),
            torch.randn(1, 4096),
            torch.randn(1, 10, 7),
        )
        torch.testing.assert_close(reloaded.net(*batch), net.eval()(*batch), atol=2e-5, rtol=1e-5)
    legacy = {k: v for k, v in ema.policy.state_dict().items() if k != "proprio_gain"}
    torch.save(legacy, out / "policy.pt")
    del meta["effect_policy"]
    assert not isinstance(Policy((meta, out), device="cpu").net, EffectPolicy)


def test_alignment_allows_different_actions_at_or_above_threshold(monkeypatch):
    # Give three distinct actions controlled scores. Only the last falls short.
    model = EffectModel(effect_cfg(tolerance=0.025))
    demo = torch.zeros(1, 10, 7)
    demo[0, 0, 0] = 0.8
    noise = torch.zeros(3, 1, 70)
    # Use the exact float32 boundary. The literal 0.775 rounds one ULP lower.
    noise[0, 0, 0] = demo[0, 0, 0] - model.cfg["tolerance"]
    noise[1:, 0, 0] = torch.tensor([0.91, 0.70])
    noise[:, 0, 1] = torch.tensor([-0.9, 0.1, 0.6])
    noise.requires_grad_()
    monkeypatch.setattr(model.policy, "sample", lambda cond, x: x.reshape(-1, 10, 7))
    monkeypatch.setattr(model, "score", lambda z, c, a: a[:, :, 0, 0])
    loss, active, *_ = model.align(
        torch.zeros(1, 776), torch.zeros(1, 520), torch.zeros(1, 4096), demo, noise
    )
    assert active.item() == pytest.approx(1 / 3)
    assert loss.item() == pytest.approx(0.075 / 3, abs=1e-7)
    loss.backward()
    assert torch.count_nonzero(noise.grad[:2]) == 0
    assert noise.grad[2, 0, 0].item() == pytest.approx(-1 / 3)
    assert torch.count_nonzero(noise.grad) == 1
