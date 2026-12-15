from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nomoswam.config import BENCH
from nomoswam.data import samples
from nomoswam.data.manifest import split, tasks
from nomoswam.evaluation.client import scene
from nomoswam.evaluation.metrics import compare, gate
from nomoswam.evaluation.simulator import RoboTwin
from nomoswam.training.validate import hold


def test_robotwin_missing_grasp_only_rejects_expert_seed():
    sim = RoboTwin.__new__(RoboTwin)
    sim.unstable = ArithmeticError
    attempts, closed = [], []

    def play():
        if len(attempts) == 1:
            raise AssertionError("target_pose cannot be None for move action.")
        return {"info": "ok"}

    env = SimpleNamespace(
        setup_demo=lambda **kwargs: attempts.append(kwargs["seed"]),
        play_once=play,
        plan_success=True,
        check_success=lambda: True,
        close_env=lambda: closed.append(attempts[-1]),
    )
    assert sim.feasible_scene(env, 0, 77, {}) == (78, {"info": "ok"})
    assert attempts == closed == [77, 78]
    env.plan_success = False
    with pytest.raises(RuntimeError, match="No expert-feasible"):
        sim.feasible_scene(env, 0, 100, {})
    assert attempts == closed == [77, 78, *range(100, 200)]

    def other_error():
        raise AssertionError("unexpected planner error")

    env.play_once = other_error
    with pytest.raises(AssertionError, match="unexpected planner error"):
        sim.feasible_scene(env, 0, 200, {})
    assert closed[-1] == 200


def test_budgets():
    eps = [{"task": t, "id": f"{t}/{i}"} for t, n in enumerate((32, 45, 47, 50)) for i in range(n)]
    p, q = [split(eps, x, 1, 42) for x in (10, 20)]

    def ids(group):
        return {e["id"] for e in group}

    assert p == split(eps, 10, 1, 42)
    assert p["validation"] == q["validation"]
    assert ids(p["train"]) < ids(q["train"])
    assert ids(p["unlabelled"]) > ids(q["unlabelled"])
    for d, k in zip([p, q], [17, 35]):
        assert len(d["train"]) + len(d["validation"]) == k
        assert Counter(e["id"] for group in d.values() for e in group) == Counter(ids(eps))
        assert len({x["task"] for x in d["validation"]}) == 4


@pytest.mark.parametrize("b,dim", [("libero", 8), ("robotwin", 14)])
def test_unlabelled(monkeypatch, b, dim):
    ep = {"bench": b, "suite": "mock", "id": 3, "length": 64, "instruction": "test"}
    stat = {"state": {"min": [-1] * dim, "max": [1] * dim, "mean": [0] * dim, "std": [1] * dim}}

    def current(e, start):
        assert e == ep and start == 10
        return np.zeros(dim, np.float32)

    calls = []

    def video(e, start, count):
        calls.append((start, count))
        return torch.zeros(3, count, 16, 16)

    monkeypatch.setattr(samples, "current_state", current)
    monkeypatch.setattr(samples, "video", video)
    monkeypatch.setattr(samples, "context", lambda *a: torch.zeros(1))
    monkeypatch.setattr(
        samples.pq, "read_table", lambda *a, **kw: pytest.fail("Read future or action column")
    )
    out = samples.sample(ep, 10, stat, False)
    assert set(out) == {"context", "proprio", "video"} and calls == [(10, 1)]
    assert out["proprio"].shape == (dim,)


def test_bfloat_hold():
    a = torch.randn(1, 32, 7, dtype=torch.bfloat16)
    y = hold(a, {}, {"benchmark": "libero", "stats": {"action": {"min": [-1] * 7, "max": [1] * 7}}})
    assert not y[:, :, :6].any() and torch.equal(y[:, :, 6], a[:, :1, 6].expand(1, 32))


def test_gates_and_pairing():
    assert gate([{"task": i, "action_win": 1, "prompt_win": 1} for i in range(40)])["passed"]
    assert not gate([{"task": i, "action_win": 1, "prompt_win": 0} for i in range(40)])["passed"]
    rows = [
        {
            "arm": arm,
            "task": t,
            "trial": 0,
            "suite": "s",
            "success": arm == "B",
            "latency": [11.0],
            "scene_seed": 22,
            "instruction": "task",
            "initial_hash": str(t),
        }
        for t in range(5)
        for arm in "AB"
    ]
    res = compare(rows[:-1])
    assert res["paired"]["count"] == 4
    assert res["paired"]["meets_targets"]
    assert res["paired"]["ci"] == [1.0, 1.0]
    rows[-1]["initial_hash"] = "different"
    with pytest.raises(ValueError):
        compare(rows)


def test_scenes():
    for b in BENCH:
        suite = BENCH[b]["suites"][0]
        c = {"benchmark": b, "seed": 42, "instruction": "unseen"}
        dev = scene(dict(**c, preset="dev"), suite, tasks(b)[0], 0)
        full = scene(dict(**c, preset="full"), suite, tasks(b)[0], 0)
        assert dev["dev"] and not full["dev"]
        assert dev["scene_seed"] != full["scene_seed"]


def test_distribution_shift_is_clustered_by_task():
    rows = [
        {
            "arm": side,
            "suite": suite,
            "task": "adjust_bottle",
            "trial": 0,
            "scene_seed": 42,
            "instruction": "pick up the bottle",
            "initial_hash": "x",
            "success": side == "A",
        }
        for side in "AB"
        for suite in ("demo_clean", "demo_randomized")
    ]
    result = compare(rows)
    assert result["paired"]["count"] == 2
    assert result["paired"]["gain"] == -1
    assert result["paired"]["ci"] == [None, None]
    assert result["models"]["B"]["ci"] == [None, None]
