from collections import Counter

import pytest
import torch
from test_model import tiny

from nomoswam.data.goals import goal_choice, spatial
from nomoswam.data.samples import Windows, sample
from nomoswam.models.dynamics import ForwardModel
from nomoswam.models.intent import head_metrics


def test_all_intent_routes_resume_and_stay_in_episode():
    rows = [goal_choice("42/1/0", i, 12, 100) for i in range(512)]
    assert rows == [goal_choice("42/1/0", i, 12, 100) for i in range(512)]
    assert rows != [goal_choice("42/1/1", i, 12, 100) for i in range(512)]
    assert set(Counter(r[0] for r in rows)) == {0, 1, 2}
    for route, t, fallback in rows:
        assert not fallback
        assert (44 < t < 100) if route == 2 else t == 44
    end = [goal_choice("42/1/0", i, 0, 33) for i in range(64)]
    assert all(r != 2 and t == 32 for r, t, _ in end) and any(f for _, _, f in end)
    with pytest.raises(IndexError):
        goal_choice("0", 1, 0, 32)
    with pytest.raises(ValueError):
        Windows({"percent": 10}, 0, False, True, intent="E1")
    with pytest.raises(ValueError):
        sample({"bench": "libero", "length": 40}, 0, {}, False, True, archive="invalid")


@pytest.mark.parametrize("replan,dims", [(10, 7), (24, 14)])
def test_dynamics_prefix_and_gradients(replan, dims):
    model = ForwardModel(8, 8, dims, replan)
    q = torch.randn(2, 8)
    initial = torch.randn(2, 6, 8)
    a = torch.randn(2, 32, dims, requires_grad=True)
    z1, q1 = model(initial, q, a)
    b = a.detach().clone()
    b[:, replan:] += 3
    z2, q2 = model(initial, q, b)
    assert torch.equal(z1[:, 0], z2[:, 0]) and torch.equal(q1[:, 0], q2[:, 0])
    assert not torch.equal(z1[:, 1], z2[:, 1])
    (z1[:, 0].square().mean() + q1[:, 0].square().mean()).backward()
    assert a.grad[:, :replan].norm() > 0 and a.grad[:, replan:].norm() == 0


def intent_batch(route):
    net, b = tiny("E1")
    row = b["label"]
    row["latent"] = row["latent"][..., :4].contiguous()  # four spatial tokens fit the tiny context
    z = spatial(row["latent"][:, :, 0])
    row.update(
        route=torch.full((2,), route),
        goal_features=torch.randn(2, 3, *z.shape[1:]),
        future_proprio=torch.randn(2, 2, 8),
        fallback=torch.zeros(2),
        goal_offset=torch.full((2,), 32),
    )
    return net, b


@pytest.mark.parametrize("route,name", list(enumerate(("language", "near", "far"))))
def test_intent_shared_readout_and_condition_isolation(route, name):
    net, b = intent_batch(route)
    row = b["label"]
    loss, metrics = net(b)
    assert metrics[name + "_count"] == 2 and metrics[name + "_head_grad"] > 0
    loss.backward()
    grad = net.core.action_expert.head.weight.grad
    assert grad.norm() > 0
    torch.testing.assert_close(grad.norm(), metrics[name + "_head_grad"])
    assert (net.intent.input.weight.grad.norm() > 0).item() == (route != 0)
    assert net.dynamics.action.weight.grad.norm() > 0
    z = row["latent"]
    now = spatial(z[:, :, 0])
    text = row["context"]
    goal = row["goal_features"][:, 2]
    cond = net.intent(now, goal, text, row["route"])
    if route:
        assert torch.equal(cond, net.intent(now, goal, text * 5, row["route"]))
        assert not torch.equal(cond, net.intent(now, goal.flip(0), text, row["route"]))
    else:
        assert torch.equal(cond, text)
        assert torch.equal(cond, net.intent(now, goal.flip(0), text, row["route"]))
    x = torch.randn_like(row["action"])
    t = torch.ones(2)
    expected = net.field(z, row)[0](x, t)
    restored, _ = tiny("E1")
    restored.restore(net.export())
    restored.set_stage(2)
    minimal = {k: row[k] for k in ("context", "proprio")}
    actual = restored.field(z[:, :, :1], minimal)[0](x, t)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    stage2, stats = restored(b)
    stage2.backward()
    assert "forward_loss" not in stats and "video_fm" not in stats
    assert restored.core.action_expert.head.weight.grad.norm() > 0


def test_mixed_head_gradient():
    m = torch.nn.Linear(8, 3)
    x = torch.randn(6, 32, 8)
    p = m(x)
    y = torch.randn_like(p)
    weights = torch.rand(6)
    routes = torch.tensor([1, 2, 1, 0, 2, 0])
    metrics = head_metrics(x, p, y, weights, routes)
    for i, name in enumerate(("language", "near", "far")):
        per = (p - y).square().mean((1, 2)) * weights
        grad = torch.autograd.grad((per * (routes == i)).mean(), m.weight, retain_graph=True)[0]
        torch.testing.assert_close(grad.norm(), metrics[name + "_head_grad"])


def test_activation_retention_preserves_gradients():
    net, b = intent_batch(2)

    def grads(keep):
        net.cfg["keep_video_blocks"] = keep
        net.zero_grad(set_to_none=True)
        torch.manual_seed(13)
        loss, _ = net(b)
        loss.backward()
        return {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}

    orig = grads(0)
    keep = grads(1)
    assert orig.keys() == keep.keys()
    for k in orig:
        torch.testing.assert_close(orig[k], keep[k], rtol=0, atol=0)


def test_v1_digest_unchanged():
    from nomoswam.config import BENCH, MODEL, TRAIN, digest

    assert (
        digest([BENCH, MODEL, TRAIN, "early"])
        == "5b081eb2f3cdf6343af3a06cad550b723102b9e297bc0e21b9653fd520fce199"
    )


@pytest.mark.parametrize("variant", ["B2", "E1"])
def test_compact_resume_preserves_trainable_parameters_and_all_buffers(variant):
    from nomoswam.training.intent_state import frozen_keys, omit_base, restore_with_base

    src, _ = tiny(variant)
    dst, _ = tiny(variant)
    with torch.no_grad():
        for p in src.parameters():
            if p.requires_grad:
                p.add_(0.5)
        src.calibration.fill_(0.2)
    full = src.state_dict()
    with omit_base(src):
        delta = src.state_dict()
    assert set(delta) == set(full) - frozen_keys(src)
    assert set(src.state_dict()) == set(full)
    restore_with_base(delta, dst)
    for k, v in dst.state_dict().items():
        torch.testing.assert_close(v, full[k], rtol=0, atol=0)
    delta.pop("core.action_expert.head.weight")
    with pytest.raises(ValueError):
        restore_with_base(delta, dst)
    src.set_stage(2)
    with pytest.raises(ValueError), omit_base(src):
        pass


def test_duplicate_model_read_is_scoped(tmp_path):
    from nomoswam.training.intent_state import one_model_read

    class Engine:
        def load(self, path, map_location):
            return object()

    engine = Engine()
    file = tmp_path / "weights"

    def cpu(storage, loc):
        return storage

    with one_model_read(engine, file):
        obj = engine.load(str(file), map_location=cpu)
        assert engine.load(tmp_path / "optimizer", map_location=cpu) is not obj
        assert engine.load(file, map_location="cpu") is not obj
        assert engine.load(str(file), map_location=cpu) is obj
    assert "load" not in vars(engine)
    assert engine.load(str(file), map_location=cpu) is not obj
