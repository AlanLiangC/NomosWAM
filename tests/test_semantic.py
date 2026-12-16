import threading
from contextlib import nullcontext

import numpy as np
import pytest
import torch

from nomoswam.config import config
from nomoswam.semantic.data import TASKS, Demonstrations, partition
from nomoswam.semantic.feedback import Feedback, commands, episode, reset_config
from nomoswam.semantic.frames import HORIZON
from nomoswam.semantic.model import (
    FLOW_STEPS,
    SemanticModel,
    outcome_loss,
    sentence,
    shortfall,
    supervision_times,
)
from nomoswam.semantic.paired import BOWLS, summary

torch.set_num_threads(2)


def test_imitation_supervises_all_euler_nodes_and_intermediate_times():
    torch.manual_seed(42)
    times = supervision_times(32, "cpu").flatten()
    expected = torch.arange(FLOW_STEPS).float() / FLOW_STEPS
    assert ((times >= 0) & (times < 1)).all()
    hits = times[:, None] == expected
    assert hits.sum(0).tolist() == [4] * FLOW_STEPS
    assert int((~hits.any(1)).sum()) == 16


def test_margin_accepts_alternatives_and_masks_missing_feedback():
    a = torch.tensor([0.95, 0.95, 0.95, 0.95], requires_grad=True)
    b = torch.tensor([0.93, 0.98, 0.2, 0.01], requires_grad=True)
    loss, active = shortfall(a, b, torch.tensor([True, True, True, False]), 0.05)
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(0.7 / 4))
    torch.testing.assert_close(active, torch.tensor(0.25))
    assert a.grad is None
    torch.testing.assert_close(b.grad, torch.tensor([0.0, 0.0, -0.25, 0.0]))


def test_alignment_gradient_only_through_input_and_actor():
    torch.manual_seed(53)
    net = SemanticModel(dict(config("experiment/semantic")["loss"], tolerance=0.0))
    now = torch.randn(32, 520)
    actual = torch.randn(32, HORIZON, 7, requires_grad=True)
    text = torch.randn(32, 4096)
    cond = torch.cat((now, net.policy.language(text)), -1)
    loss, active = net.alignment(cond, now, actual, text, torch.full((32,), 390))
    assert 0 < active < 1
    loss.backward()
    assert net.policy.flow[-1].weight.grad.abs().max() > 0
    assert net.policy.language[0].weight.grad.abs().max() > 0
    assert all(p.grad is None for module in (net.world, net.value) for p in module.parameters())
    assert actual.grad is None
    assert 20_000_000 < sum(p.numel() for p in net.parameters()) < 30_000_000


def test_same_control_cannot_be_penalized(monkeypatch):
    model = SemanticModel(dict(config("experiment/semantic")["loss"], tolerance=0.0))
    now, text = torch.randn(8, 520), torch.randn(8, 4096)
    cond = torch.cat([now, model.policy.language(text)], -1)
    action = torch.randn(8, HORIZON, 7)
    monkeypatch.setattr(
        model.policy, "sample", lambda *_: action.repeat(model.candidates, 1, 1).requires_grad_()
    )
    loss, active = model.alignment(cond, now, action, text, torch.ones(8))
    assert loss == active == 0


def test_unknown_outcomes_do_not_contribute_and_multiple_goals_can_be_true():
    scores = torch.zeros(1, 4, requires_grad=True)
    outcome_loss(scores, torch.tensor([[1, -1, 0, 1]])).backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[-0.125, 0.0, 0.25, -0.125]]))


def test_last_controls_never_leak_from_next_episode():
    d = Demonstrations.__new__(Demonstrations)
    d.start, d.stop = torch.tensor([0, 3]), torch.tensor([14, 14])
    d.offsets, d.ends = torch.arange(HORIZON), torch.tensor([0, HORIZON])
    d.task = d.remaining = torch.ones(2)
    d.rgb = d.q = d.actions = torch.arange(24)
    batch = d.batch(torch.arange(2))
    assert batch["next_mask"].sum(1).tolist() == [4, 1]
    assert int(batch["next_a"].max()) == 13
    policy = SemanticModel(config("experiment/semantic")["loss"]).policy
    a = torch.randn(2, 10, 7)
    valid = batch["next_mask"]
    cond = torch.randn(2, 520 + 256)
    torch.manual_seed(121)
    loss = policy.imitation(cond, a, valid)
    a[~valid] = 100
    torch.manual_seed(121)
    torch.testing.assert_close(policy.imitation(cond, a, valid), loss)


def test_real_and_demonstration_updates_are_joint():
    torch.manual_seed(10)
    model = SemanticModel(config("experiment/semantic")["loss"])

    def sample():
        return {
            "rgb": torch.randint(256, (2, 2, 2, 64, 64, 3), dtype=torch.uint8),
            "q": torch.randn(2, 2, 8),
            "a": torch.rand(2, 10, 7) * 2 - 1,
            "next_a": torch.rand(2, 10, 7) * 2 - 1,
            "next_mask": torch.ones(2, 10, dtype=torch.bool),
            "task": torch.arange(2),
            "h": torch.tensor([100.0, 250.0]),
            "suffix": torch.tensor([33.0, 70.0]),
            "full": torch.tensor([True, False]),
        }

    table = sentence(torch.randn(2, 8, 4096))
    aux = sample()
    aux["y"] = torch.tensor([0.0, 1.0])
    aux["outcomes"] = torch.tensor([[0, 1], [-1, 1]])
    aux["executed"] = torch.tensor([10, 3])
    aux["achieved"] = torch.tensor([1, 1])
    loss, metrics = model(sample(), aux, table)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(
        sum(p.grad.abs().sum() for p in module.parameters()) > 0
        for module in (model.policy, model.value, model.world)
    )
    assert metrics[2] > 0
    assert metrics[5] > 0 and metrics[6] > 0
    assert metrics[7] == 1 and metrics[8] == 0.5
    assert metrics[9] == 0.5


def test_contiguous_frames_and_window_balance():
    episodes = [{"length": 100 + i, "id": i} for i in range(40)]
    ranks, steps = partition(episodes, 8, 32)
    assert sorted(ep["id"] for rank in ranks for ep in rank) == list(range(40))
    sizes = [sum(ep["length"] - HORIZON for ep in rank) for rank in ranks]
    assert max(sizes) <= steps * 32 < max(sizes) + 32


def test_returns_require_completed_rollout_and_restore(tmp_path, monkeypatch):
    # exercise the actual train sampler with a short deterministic environment
    import nomoswam.semantic.feedback as fb

    monkeypatch.setattr(fb, "task_labels", lambda _: {})
    monkeypatch.setattr(fb, "render", lambda frames: np.stack(frames))
    monkeypatch.setattr(fb.torch, "autocast", lambda *a, **kw: nullcontext())

    class Sim:
        n = 0

        def request(self, op, args):
            self.n += int(op == "chunk")
            return {
                "instruction": "bowl",
                "images": np.zeros((2, 4, 4, 3), np.uint8),
                "state": np.zeros(8, np.float32),
                "executed": 10 if self.n < 2 else 3,
                "done": self.n == 2,
                "success": self.n == 2,
            }

    cfg = reset_config("libero_goal/3", "bowl", 2542000000)
    assert cfg["dev"] and cfg["limit"] == 400
    stats = {k: {"min": [-1] * n, "max": [1] * n} for k, n in [("state", 8), ("action", 7)]}
    text = torch.ones(40, 4096)
    stop = threading.Event()
    row = episode(Sim(), cfg, stats, lambda *x: torch.ones(1, 10, 7), text[0], torch.device("cpu"), stop)
    assert row["y"] and row["steps"] == 13 and row["full"].tolist() == [True, False]
    assert row["h"].tolist() == [400, 390]
    valid = np.arange(HORIZON) < row["executed"][:, None]
    assert (commands(row["a"], stats)[..., 6][valid] == -1).all()
    assert not row["a"][~valid].any()
    task = TASKS.index("libero_goal/3")
    assert row["hits"].sum() == 1 and row["hits"][1, task]
    assert (row["outcomes"] == -1).sum() == 2 * (len(TASKS) - 1)
    row.update(task=task, policy_step=200)
    options = config("experiment/semantic")
    buffer = Feedback(options, 0, stats, text, tmp_path, 200)
    buffer.commit(row, 1, 42, 2.0)
    restored = Feedback(options, 0, stats, text, tmp_path, 200)
    assert restored.state()[1, task, 1] == 1
    assert restored.sample()["y"].eq(1).all()
    assert Feedback(options, 0, stats, text, tmp_path, 100).sample() is None
    stop.set()
    assert episode(Sim(), cfg, stats, None, text[0], torch.device("cpu"), stop) is None


def test_extra_checks_keep_only_matched_scenes():
    group = [
        {"task": task, "noise": k, "hash": "x", "success": True, "xyz": [[0, 0, 0], [0.1, 0.2 * k, 0]]}
        for k in range(2)
        for task in BOWLS
    ]
    r = summary([group, [*group[:-1], dict(group[-1], hash="y")]])
    assert r["triples"] == r["all_destinations"] == 2
    assert r["pairs"] == r["distinct_successful_paths"] == 3
    assert r["excluded_scenes"] == 1


def test_first_alternate_goal_does_not_turn_timeout_into_original_success(tmp_path, monkeypatch):
    import nomoswam.semantic.feedback as fb

    labels = dict(zip(BOWLS, ["plate", "stove", "cabinet"]))
    monkeypatch.setattr(fb, "task_labels", lambda _: labels)
    monkeypatch.setattr(fb, "render", lambda frames: np.stack(frames))
    monkeypatch.setattr(fb.torch, "autocast", lambda *a, **kw: nullcontext())

    class Sim:
        def request(self, op, args):
            if op == "reset":
                assert args["outcome_checks"]
            return {
                "instruction": "stove",
                "images": np.zeros((2, 4, 4, 3), np.uint8),
                "state": np.zeros(8, np.float32),
                "executed": 10,
                "success": False,
                "outcomes": {"plate": op == "chunk", "stove": False, "cabinet": True},
            }

    cfg = dict(reset_config(BOWLS[1], "stove", 2542000000), limit=20)
    stats = {k: {"min": [-1] * n, "max": [1] * n} for k, n in [("state", 8), ("action", 7)]}
    text = torch.ones(40, 4096)
    plate, stove, cabinet = map(TASKS.index, BOWLS)
    buffer = Feedback(config("experiment/semantic"), 0, stats, text, tmp_path, 0)
    row = episode(
        Sim(),
        cfg,
        stats,
        lambda *x: torch.ones(1, 10, 7),
        text[stove],
        text.device,
        threading.Event(),
        buffer.goal_indices,
    )
    assert not row["y"]
    assert row["hits"].sum() == 1 and row["hits"][0, plate]
    assert row["outcomes"][:, [plate, stove, cabinet]].tolist() == [[1, 0, 1], [1, 0, 1]]
    row.update(task=stove, policy_step=0)
    buffer.commit(row, 0, 42, 1.0)
    batch = buffer.sample()
    assert batch["y"].eq(0).all() and batch["task"].eq(stove).all()
    assert plate in batch["achieved"].tolist()
    assert set(batch["achieved"].tolist()) <= {-1, plate}


@pytest.mark.parametrize("centered", [False, True])
def test_export_loader_and_paired_summary(tmp_path, monkeypatch, centered):
    from nomoswam.config import read
    from nomoswam.evaluation.worker import Policy
    from nomoswam.semantic import paired
    from nomoswam.semantic.model import Policy as JointPolicy

    torch.manual_seed(71)
    stats = {k: {"min": [-1] * n, "max": [1] * n} for k, n in [("state", 8), ("action", 7)]}
    meta = {"stats": stats, "benchmark": "libero", "variant": "Semantic"}
    weights = JointPolicy(centered=centered).state_dict()
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: weights)
    policy = Policy((meta, tmp_path), device="cpu")
    ctx = torch.randn(16, 4096)
    args = (np.zeros((224, 448, 3), np.uint8), np.zeros(8, np.float32), ctx, 1)
    out = policy(*args)
    assert out.shape == (10, 7) and np.isin(out[:, 6], [-1.0, 1.0]).all()
    np.testing.assert_array_equal(policy(*args), out)

    class Sim:
        def request(self, op, value):
            assert op in ("reset", "chunk")
            return {
                "images": np.zeros((2, 24, 24, 3), np.uint8),
                "layout_hash": "scene",
                "observation_hash": "cameras",
                "state": np.zeros(8, np.float32),
                "done": op == "chunk",
                "success": op == "chunk",
            }

    monkeypatch.setattr(paired, "RUNS", tmp_path)
    monkeypatch.setattr(paired, "SCENES", 2)
    monkeypatch.setattr(paired, "task_labels", lambda _: {k: k for k in BOWLS})
    for rank in (0, 1):
        paired.run_checks(
            {"id": "test", "seed": 42}, rank, 2, Sim(), policy, lambda *args: ctx, lambda _: "same"
        )
    result = read(tmp_path / "evaluations/test/matched/summary.json")
    assert result["matched_scenes"] == 2
    assert result["all_destinations"] == 4
    assert result["two_successes"] == 6 and result["distinct_successful_paths"] == 0


def test_world_masks_each_unexecuted_half_pair_and_preserves_full_prediction():
    from nomoswam.semantic.model import Dynamics

    torch.manual_seed(44)
    f = Dynamics()
    lengths = torch.arange(1, 11)
    state = torch.randn(10, 520)
    action = torch.randn(10, 10, 7, requires_grad=True)
    mask = torch.arange(10) < lengths[:, None]
    observed = f(state, action, lengths)
    scrambled = action.detach().clone()
    scrambled[~mask] = float("nan")
    torch.testing.assert_close(f(state, scrambled, lengths), observed)
    torch.testing.assert_close(f(state, action)[-1], observed[-1])
    observed.square().mean().backward()
    assert action.grad[~mask].count_nonzero() == 0
    assert (action.grad.abs().sum(-1)[mask] > 0).all()
    assert f.transition[-1].weight.grad.abs().sum() > 0


def test_positive_witness_without_rollout_success_and_unlabeled_risk():
    from nomoswam.semantic.model import reachability_loss

    x = torch.tensor([0.0, -4.0, 100.0], requires_grad=True)
    positive = torch.tensor([True, False, False])
    unknown = torch.tensor([False, True, False])
    loss = reachability_loss(x, positive, unknown, 0.5)
    loss.backward()
    assert x.grad[0] < 0
    assert x.grad[1] == x.grad[2] == 0
    # The group risk increases when unverified examples all score highly.
    assert reachability_loss(torch.tensor([0.0, 4.0, 100.0]), positive, unknown, 0.5) > loss


def test_candidates_above_threshold_are_not_pulled_towards_expert(monkeypatch):
    m = SemanticModel(config("experiment/semantic")["loss"])
    s = torch.tensor([[0.99], [0.98], [0.89], [0.4], [0.95]], requires_grad=True)
    monkeypatch.setattr(m, "scores", lambda *_: s)
    loss, active = m.alignment(None, None, None, None, torch.tensor([20]))
    loss.backward()
    assert active == 0.25 and loss > 0
    torch.testing.assert_close(s.grad[:, 0], torch.tensor([0.0, 0.0, 0.0, -0.25, 0.0]))


def test_demonstration_only_reaches_critic_without_success_gate():
    from nomoswam.semantic.train import METRICS

    torch.manual_seed(11)
    m = SemanticModel(config("experiment/semantic")["loss"])
    n = 4
    batch = {
        "rgb": torch.randint(256, (n, 2, 2, 64, 64, 3), dtype=torch.uint8),
        "q": torch.randn(n, 2, 8),
        "a": torch.randn(n, 10, 7),
        "next_a": torch.randn(n, 10, 7),
        "task": torch.arange(n),
        "h": torch.full((n,), 400.0),
        "suffix": torch.tensor([11.0, 15.0, 19.0, 35.0]),
        "next_mask": torch.ones(n, 10, dtype=torch.bool),
    }
    tally = torch.zeros(n, 4)
    loss, metrics = m(batch, None, torch.randn(n, 4096), tally)
    assert not tally.requires_grad and (tally[:, 0] == 4).all()
    assert tally[:, 1].sum() == metrics[4] * 4 * n
    assert len(metrics) == len(METRICS) - 1 and metrics[2] > 0
    loss.backward()
    assert m.value.score[-1].weight.grad.abs().sum() > 0
    assert m.world.controls.weight.grad.abs().sum() > 0
