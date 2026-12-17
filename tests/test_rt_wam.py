"""FastWAM adapter identity, causal supervision, and native RoboTwin timing."""

from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from torch import nn

from nomoswam.config import atomic
from nomoswam.evaluation.fast_libero import execute
from nomoswam.semantic import rt_wam as wam
from nomoswam.semantic import rt_wam_data as data
from nomoswam.semantic import rt_wam_effect as effect
from nomoswam.semantic import rt_wam_gate as gate


@pytest.fixture
def codec(monkeypatch):
    fields = {}
    for key, mean, std in [("action", 0.2, 0.3), ("state", 0.4, 0.5)]:
        fields[key] = {"default": {"global_mean": [mean] * 14, "global_std": [std] * 14}}
    monkeypatch.setattr(wam, "read", lambda path: fields)
    return wam.Codec()


def test_zero_init_and_adapter_restore():
    def network():
        blocks = nn.ModuleList()
        for _ in range(3):
            block = nn.Module()
            for name in ("self_attn", "cross_attn"):
                head = nn.Module()
                head.q = nn.Linear(4, 6)
                head.v = nn.Linear(4, 6)
                setattr(block, name, head)
            blocks.append(block)
        blocks.requires_grad_(False)
        return SimpleNamespace(action_expert=SimpleNamespace(blocks=blocks))

    cfg = {"rank": 2, "layers": 1}
    torch.manual_seed(42)
    model = network()
    x = torch.randn(2, 4)
    blocks = model.action_expert.blocks
    ref = blocks[2].self_attn.q(x)
    adapter = wam.adapt(model, cfg)
    assert len(adapter) == 4
    assert isinstance(blocks[1].self_attn.q, nn.Linear)
    assert torch.equal(ref, blocks[2].self_attn.q(x))
    blocks[2].self_attn.q(x).sum().backward()
    assert adapter["layer2_self_attn_q"][1].weight.grad.norm() > 0
    assert blocks[2].self_attn.q.base.weight.grad is None
    nn.init.normal_(adapter["layer2_self_attn_q"][1].weight)
    torch.manual_seed(42)
    clone = network()
    wam.adapt(clone, cfg).load_state_dict(adapter.state_dict())
    assert torch.equal(blocks[2].self_attn.q(x), clone.action_expert.blocks[2].self_attn.q(x))


def test_semantic_gradient_only_uses_executed_prefix_and_no_future_leak(codec):
    torch.manual_seed(14)
    proxy = effect.VisualEffect()
    now = torch.randn(6, *data.LATENT)
    future = torch.randn_like(now)
    q = torch.randn(6, 14)
    text = torch.randn(6, 4, 4096)
    a = torch.randn(6, 32, 14)
    b = torch.randn_like(a, requires_grad=True)
    hold = (q * proxy.scale + proxy.offset)[:, None].expand_as(b)
    assert proxy.inputs(effect.visual(now), q, hold)[:, -24 * 14 :].abs().max() == 0
    equal = proxy.losses(now, future, q, text, a, a, 0.01)
    assert equal[2] == 0
    loss = proxy.losses(now, future, q, text, a, b, 0)
    if loss[2] == 0:
        a, b = b.detach(), a.requires_grad_()
        loss = proxy.losses(now, future, q, text, a, b, 0)
    assert loss[2] > 0
    swapped = proxy.losses(now, now, q, text, a, b, 0)
    assert torch.equal(swapped[2], loss[2])
    loss[2].backward()
    assert b.grad[:, :24].norm() > 0 and b.grad[:, 24:].abs().max() == 0
    assert all(p.grad is None for p in proxy.parameters())


def test_stream_never_crosses_episode_or_reads_unloaded_windows(codec, monkeypatch, tmp_path):
    eps = [{"length": n, "instruction": str(i), "id": i} for i, n in enumerate((33, 42, 77))]
    monkeypatch.setattr(data, "cache_dir", lambda *_: tmp_path)
    monkeypatch.setattr(data, "context", lambda *_: torch.zeros(128, 4096))

    def load(ep, stride, *_):
        n = data.frames(ep, stride)
        z = torch.arange(n).reshape(n, 1, 1, 1, 1).to(torch.bfloat16) + ep["id"] * 100
        m = data.windows(ep, stride)
        return (
            ep,
            z.expand(-1, *data.LATENT),
            (np.zeros((m, 14)), np.zeros((m, 32, 14)), np.ones((m, 32), bool)),
        )

    monkeypatch.setattr(data, "read_episode", load)
    ds = data.Data({}, eps, {"stride": 8}, None, "cpu", stream=True)
    assert ds.filled == 0
    order = ds.order(16, 71, block=4)
    assert len(set(order.tolist())) == len(ds.start)
    for i in range(0, len(ds.start), 4):
        ds.ensure(i + 4)
        idx = order[i : i + 4]
        assert idx.max() < ds.filled
        z, f, *_ = ds.batch(idx)
        assert (f - z == 3).all()
    assert ds.filled == len(ds.start)
    with pytest.raises(ValueError):
        data.windows(eps[0], 5)


def test_stream_plan_coverage_and_disjoint_validation():
    groups = [{"id": i, "task": i % 50, "length": 40 + i} for i in range(200)]
    doc = {"train": groups, "validation": [{"id": 300}]}
    cfg = {"batch": 128, "gpus": 8, "stride": 8}
    for c, n in ((cfg, 200), (dict(cfg, episodes_per_task=1), 50)):
        eps = data.split(doc, c)
        assert len(eps) == n
        shards, steps = data.partition(eps, c)
        assert sorted(e["id"] for sh in shards for e in sh) == list(range(n))
        assert all(sum(data.windows(e, 8) for e in sh) <= steps * 16 for sh in shards)
    with pytest.raises(ValueError):
        data.split(dict(doc, validation=[groups[0]]), cfg)


def test_release_comparison_requires_same_scene_and_all_control_calls(tmp_path, monkeypatch):
    cases = [("grasp", "demo_clean", 0), ("stack", "demo_randomized", 1)]
    monkeypatch.setattr(gate, "panel", lambda _: cases)
    base = gate.arm_id(wam.REFERENCE, wam.REPLAN)
    for i, case in enumerate(cases):
        for arm in (base, "candidate"):
            row = {
                "identity": {"scene_seed": 621 + i, "instruction": case[0]},
                "limit": 25,
                "steps": 25,
                "latency_ms": [2.6, 3.1],
                "success": (arm == "candidate") != bool(i),
            }
            atomic(gate.path(tmp_path / arm, case), row)
    result = gate.compare_release(tmp_path, "candidate")
    assert result["wins"] == result["losses"] == 1 and result["net"] == 0
    assert result["suites"] == {"demo_clean": 1, "demo_randomized": -1}
    last = gate.path(tmp_path / "candidate", cases[-1])
    atomic(last, dict(row, latency_ms=[1.2]))
    with pytest.raises(ValueError, match="control trace"):
        gate.compare_release(tmp_path, "candidate")
    atomic(last, dict(row, identity={"scene_seed": 999}))
    with pytest.raises(ValueError, match="Mismatched"):
        gate.compare_release(tmp_path, "candidate")


def test_forecast_32_control_24_video_10(tmp_path):
    images = [np.zeros((16, 16, 3), np.uint8)] * 3

    class Model:
        bench = "robotwin"
        forecast = 32
        replan = 24
        codec = SimpleNamespace(spacing=1, mode="absolute")

        def __call__(self, images, q, ctx, seed):
            return np.repeat((np.arange(32) + seed - 100)[:, None], 14, axis=1)

    step = 0

    def request(op, msg):
        nonlocal step
        assert op == "advance" and msg.get("offset", 0) == step % 10
        n = len(msg["actions"])
        assert n == min(24, 65 - step)
        assert msg["actions"][:, 0].tolist() == list(range(step, step + n))
        ticks = [t for t in range(step + 1, step + n + 1) if t % 10 == 0 or t == step + n]
        step += n
        return {
            "images": images,
            "state": np.ones(14),
            "states": np.ones((n, 14)),
            "frames": [images] * len(ticks),
            "done": step == 65,
            "success": False,
            "executed": n,
        }

    ep = {"scene_seed": 100, "fps": 50, "limit": 65}
    obs = {"state": np.zeros(14), "images": images}
    _, states, actions, latency, ticks = execute(
        SimpleNamespace(request=request), Model(), None, obs, ep, tmp_path, 10, None
    )
    assert len(states) == 66 and len(actions) == 65 and len(latency) == 3
    assert ticks == [0, 10, 20, 30, 40, 50, 60, 65]
    assert ep["replan"] == 24 and ep["video_stride"] == 10
    with av.open(str(tmp_path / "video.mp4")) as v:
        assert [round(frame.time * 50) for frame in v.decode(video=0)] == ticks


def test_side_swap_changes_one_arm_word_and_excludes_ambiguous_prompts():
    from scripts.check_rt_wam_arm import arm_margin, selected

    eps = [
        {"instruction": text}
        for text in [
            "Grab the cup with the left arm.",
            "Use the right arm to reach the left side.",
            "Place the cup to the right of the can.",
            "Raise the right arm.",
        ]
    ]
    assert list(selected({"validation": eps})) == [
        (eps[0], "left", "Grab the cup with the right arm."),
        (eps[3], "right", "Raise the left arm."),
    ]
    q = torch.full((2, 14), 0.5)
    actions = q[:, None].repeat(1, 32, 1)
    actions[:, 23, 0] += 0.25
    actions[:, 24:, 7] += 2
    actions[:, :, 13] += 3
    assert torch.equal(arm_margin(actions, q, torch.tensor([True, False])), torch.tensor([0.25, -0.25]))


def test_visual_audit_only_changes_the_moving_gripper(codec):
    from scripts.analyze_rt_wam import gripper_variants

    q = np.zeros((2, 14), np.float32)
    q[0, 6] = 1
    a = np.repeat(q[:, None], 32, axis=1)
    a[0, 9:, 6] = 0
    a[1, 11:, 13] = 1
    data = SimpleNamespace(
        q=torch.tensor(codec.normalize(q)), a=torch.tensor(codec.normalize(a, "action"))
    )
    variants = gripper_variants(data)
    for i, (kind, k, t) in enumerate([("close", 6, 9), ("open", 13, 11)]):
        idx, omit, early = variants[kind]
        assert idx.tolist() == [i]
        assert torch.allclose(omit[0], data.a[i, :1].expand(24, -1), atol=1e-6)
        assert torch.equal(early[0, : t - 2], data.a[i, : t - 2])
        assert torch.equal(early[0, t - 2 :], data.a[i, t : t + 1].expand(26 - t, -1))
        assert torch.equal(early[0, -1], data.a[i, 23])
        assert early[0, t - 2, k] != data.a[i, t - 2, k]


def test_confirmation_pairs_do_not_mix_seeds_or_drop_failures(tmp_path):
    from scripts.confirm_rt_wam import BASE, arm_id, path, summarize

    cases = [("press", "demo_clean", 0), ("press", "demo_randomized", 0)]
    for task, suite, trial in cases:
        case = task, suite, trial
        for name in [BASE, arm_id("raw", 24), arm_id("final", 24)]:
            record = {
                "identity": {"instruction": "press", "initial_hash": "hash", "scene_seed": 4300001},
                "seed": 42,
                "task": task,
                "suite": suite,
                "trial": trial,
                "checkpoint": name,
                "success": name.startswith("final") and suite == "demo_clean",
                "limit": 25,
                "steps": 25,
                "latency_ms": [2, 3],
            }
            atomic(path(tmp_path / name, case), record)
    summary = summarize(tmp_path, 42, cases, "raw", "final")
    assert summary["overall"]["gained"] == ["press/demo_clean"]
    assert summary["overall"]["both_failed"] == ["press/demo_randomized"]
    atomic(path(tmp_path / name, case), dict(record, seed=1850))
    with pytest.raises(ValueError, match="mismatched"):
        summarize(tmp_path, 42, cases, "raw", "final")
