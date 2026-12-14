from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nomoswam.config import atomic, read
from nomoswam.data import samples
from nomoswam.data.manifest import check_partitions, split
from nomoswam.evaluation import intervene, worker
from nomoswam.evaluation.intervene import contrasting_prompt, gradient_win, task_result
from nomoswam.evaluation.metrics import semantic_gate
from nomoswam.orchestration import dispatch, reports, store
from nomoswam.training import schedule, semantic, supervisor


def test_full_is_nested_and_has_no_unlabelled_actions(monkeypatch):
    eps = [{"task": t, "suite": t, "id": i, "length": 64} for t in ["a", "b"] for i in range(50)]
    docs = [dict(benchmark="libero", percent=p, stats={}, **split(eps, p, 1, 42)) for p in (10, 20, 100)]
    check_partitions(docs)
    seen = []

    def fake(ep, start, stats, label, cache):
        seen.append(ep)
        return {"state": start, **({"action": True} if label else {})}

    monkeypatch.setattr(samples, "sample", fake)
    for d in docs:
        ds = samples.Windows(d, 42, True, margins={"a": 1, "b": 2})
        assert "action" not in ds[0]["unlabel"]
        assert seen[-1] in (d["unlabelled"] or d["train"])
        assert seen[-1] not in d["validation"]
        assert set(ds[0, False]) == {"label"}
        assert ds[1, True] == ds[1]
    docs[-1]["train"][0] = docs[-1]["validation"][0]
    with pytest.raises(ValueError):
        check_partitions(docs)


def test_calibration_training_only(tmp_path, monkeypatch):
    doc = {
        "hash": "abc",
        "stats": {},
        "train": [{"id": i, "task": "only", "length": 64} for i in range(16)],
        "validation": [{"id": 99, "task": "only", "length": 64}],
    }
    monkeypatch.setattr(semantic, "sample", lambda ep, *_: {"context": torch.tensor(ep["id"])})
    net = SimpleNamespace(
        cfg={"tau": [0.2, 0.8]},
        latent=lambda row: torch.zeros(1, 2, 3),
        move=lambda t: t,
        semantic_score=lambda a, b, c, *_: c,
    )
    m = semantic.calibrate(net, doc, tmp_path, 0, 1, "p")
    assert m == {"only": 3.75}
    assert semantic.calibrate(None, doc, tmp_path, 0, 1, "p") == m
    with pytest.raises(ValueError):
        semantic.calibrate(None, doc, tmp_path, 0, 1, "changed")
    metadata = read(tmp_path / "margins.json")
    metadata["margins"]["only"] += 0.1
    atomic(tmp_path / "margins.json", metadata)
    with pytest.raises(ValueError):
        semantic.calibrate(None, doc, tmp_path, 0, 1, "p")


def test_budget_and_censoring():
    def points(costs, scores):
        return [{"gpu_hours": x, "success": y} for x, y in zip(costs, scores)]

    a = points([2, 4, 6, 8], [0.5, 0.2, 0.6, 0.7])
    b = points([1, 2, 3, 4], [0.4, 0.5, 0.6, 0.4])
    r = reports.budget_compare(a, b)
    assert r["common_interval"] == [2, 4] and r["baseline"]["mean_auc"] == 0.5
    assert r["candidate"]["mean_auc"] == pytest.approx(0.55)
    assert r["targets"]["50"]["speedup"] == 8 / 3
    assert r["targets"]["70"]["speedup"] is None
    assert reports.budget_compare(a[:1], b[-1:])["common_interval"] is None
    with pytest.raises(ValueError):
        reports.budget_compare(a, a[::-1])


def test_development_cost_includes_previous_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(dispatch, "time", SimpleNamespace(time=lambda: 123, monotonic=lambda: 3600))
    assert dispatch.record_cost(tmp_path, 2, 1800) == 1
    assert dispatch.record_cost(tmp_path, 8, 2700) == 3


def test_early_quarters_and_accounting():
    ends = []
    i = 0
    for _ in range(5):
        i = schedule.interval_end(i, 3401, True)
        ends.append(i)
    assert ends == [851, 1701, 2551, 3401, 4252]
    cfg = {"variant": "M6", "batch": 64, "feedback_every": 8}
    count = schedule.counts(cfg, 18, 9, 640)
    assert count["teacher_calls"] == 640 * 2 + 2 * 64 * 2 and count["windows"] == 18 * 64
    assert count["feedback_windows"] == 2 * 64
    assert schedule.suffix("libero_100pct", "M6", "early", 8) == ""
    assert schedule.suffix("libero_20pct", "M6", "early", 4) == "-early-every4"


def test_semantic_metrics():
    assert not semantic_gate([])["passed"]
    assert semantic_gate([{"task": str(i), "semantic_win": 1} for i in range(12)])["passed"]
    clips = [{"success": i < 2, "score": 4 - i, "path": [[i]]} for i in range(8)]
    res = task_result(clips, 3.5)
    assert res["pairs"] == 12 and res["ranking"] == 1 and res["acceptance"] == 0.5
    assert res["diversity"] == 1 and res["coverage"] == 0.25
    assert task_result(clips[2:], 0)["ranking"] is None
    assert (
        gradient_win({"success": False, "progress": 0.001}, {"success": False, "progress": 0.00101})
        is None
    )
    assert (
        gradient_win({"success": False, "progress": 0.002}, {"success": False, "progress": 0.001}) == 1
    )
    assert (
        contrasting_prompt("robotwin", "place_a2b_left", "With left hand place X left of Y")
        == "With left hand place X right of Y"
    )


@pytest.mark.parametrize("positive", [True, False])
def test_early_semantic_decision(tmp_path, monkeypatch, positive):
    for mod in [store, supervisor, dispatch, reports]:
        monkeypatch.setattr(mod, "RUNS", tmp_path)
    args = SimpleNamespace(experiment="libero_100pct", variant="M6", seed=42, smoke=False)
    cfg = {
        "stage": 1,
        "variant": "M6",
        "benchmark": "libero",
        "schedule": "early",
        "batch": 64,
        "gpus": 8,
        "feedback_every": 8,
        "semantic_gate": True,
        "smoke": False,
        "totals": [3, 1],
    }
    monkeypatch.setattr(supervisor, "configuration", lambda _: cfg.copy())

    def segment(root, c):
        step = 1
        if (root / "progress.json").exists():
            step += read(root / "progress.json")["global_step"]
        st = c["stage"]
        tag = f"s{st}-{step:07d}"
        folder = root / "checkpoints" / tag
        meta = {
            "id": root.name + "-" + tag,
            "stage": st,
            "step": step if st == 1 else step - 1,
            "benchmark": "libero",
        }
        atomic(folder / "meta.json", meta)
        (folder / "policy.pt").touch()
        atomic(
            root / "progress.json",
            dict(
                **meta,
                global_step=step,
                epoch_end=False,
                dev_due=True,
                validation={"gate": {"passed": True}},
            ),
        )
        with (root / "compute.tsv").open("a") as f:
            f.write("1\t1\t2\n")

    def run(jid, stop=None):
        store.claim(jid)
        for i in range(3):
            store.record(jid, i, {"id": jid + str(i), "task": str(i), "semantic_win": int(positive)})
        atomic(
            tmp_path / "evaluations" / jid / "summary.json",
            {"models": {"A": {"success": 0.6}}, "gpu_hours": 0.5},
        )
        store.finish(jid, "completed")

    monkeypatch.setattr(supervisor, "segment", segment)
    monkeypatch.setattr(dispatch, "run", run)
    supervisor.train(args)
    root = tmp_path / "experiments/libero_100pct-M6-seed42"
    state = read(root / "status.json")
    assert state["state"] == ("completed" if positive else "gate_failed")
    points = reports.curve(root.name)
    assert [p["stage"] for p in points] == ([1, 2, 2, 2] if positive else [1, 1, 1])
    assert points[-1]["total_gpu_hours"] == len(points) * 2.5
    assert (root / "switch.json").exists() == positive
    if positive:
        assert read(root / "switch.json")["step"] == 1
        supervisor.train(args)
        assert reports.curve(root.name) == points


def test_verified_efficiency(tmp_path, monkeypatch):
    monkeypatch.setattr(reports, "RUNS", tmp_path)
    jobs, records = {}, {}
    monkeypatch.setattr(store, "job", jobs.__getitem__)
    monkeypatch.setattr(store, "episodes", records.__getitem__)
    for name, cost in [("B2", 2), ("M6", 1)]:
        root = tmp_path / "experiments" / f"libero_100pct-{name}-seed42"
        cfg = {
            "variant": name,
            "seed": 42,
            "stage": 2,
            "smoke": False,
            "manifest": "m",
            "protocol": "p",
            "batch": 8,
            "totals": [2, 2],
            "gpus": 8,
            "micro": 1,
            "zero": True,
            "cache": False,
            "workers": 0,
            "schedule": "early",
            "steps_per_epoch": 2,
        }
        atomic(root / "config.json", cfg)
        atomic(root / "switch.json", {"step": 1, "semantic": {"passed": True}})
        atomic(root / "status.json", {"state": "completed"})
        data = {}
        for i in range(1, 5):
            key = f"{name}-{i}"
            data[key] = {
                "step": i,
                "job": key,
                "stage": 1 if i == 1 else 2,
                "gpu_hours": cost * i,
                "total_gpu_hours": (cost + 1) * i,
                "feedback_windows": 8 * (i - 1) if name == "M6" else 0,
                "success": int(i > 1),
            }
            jobs[key] = {
                "total": 1,
                "preset": "dev",
                "state": "completed",
                "auto": True,
                "checkpoints": [key],
            }
            records[key] = [
                {
                    "arm": "A",
                    "suite": "s",
                    "task": "t",
                    "trial": 0,
                    "initial_hash": "same",
                    "scene_seed": 1,
                    "instruction": "test",
                    "success": i > 1,
                }
            ]
        atomic(root / "efficiency.json", data)
        atomic(root / "dev.json", {k: k for k in data})

    def report():
        return reports.efficiency("libero_100pct", "B2", "M6", [42])

    pair = report()["per_seed"][42]
    assert pair["train"]["targets"]["50"]["speedup"] == 2
    assert pair["with_dev"]["targets"]["50"]["speedup"] == 1.5
    assert pair["candidate_feedback_windows_at_target"]["50"] == 16
    records["M6-1"][0]["initial_hash"] = "different"
    with pytest.raises(ValueError, match="scenes"):
        report()
    records["M6-1"][0]["initial_hash"] = "same"
    atomic(root / "efficiency.json", dict(list(data.items())[:-1]))
    with pytest.raises(ValueError, match="Incomplete"):
        report()
    atomic(root / "status.json", {"state": "gate_failed"})
    with pytest.raises(ValueError, match="completed"):
        report()


class ToySimulator:
    """The last nonzero command produces a success on step 32."""

    def request(self, op, value):
        if op == "reset":
            self.k = 0
            self.state = np.zeros(8, np.float32)
        else:
            self.k += 1
            self.state = self.state.copy()
            self.state[0] = value[0]
        success = self.k == 32 and bool(self.state[0])
        return {
            "instruction": "test",
            "scene_state": np.zeros(3),
            "scene_seed": 42,
            "images": np.full((16, 16, 3), int(success), np.uint8),
            "limit": 32,
            "state": self.state,
            "success": success,
            "done": self.k == 32,
        }


def test_equivalence_excludes_controlled_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(intervene, "RUNS", tmp_path)
    monkeypatch.setattr(intervene, "BENCH", {"libero": {"size": [16, 16], "action_dim": 7, "fps": 20}})
    monkeypatch.setattr(intervene, "compose", lambda x, _: x)
    monkeypatch.setattr(intervene, "Text", lambda: lambda *_: torch.zeros(1))
    monkeypatch.setattr(intervene, "contrasting_prompt", lambda *_: "other")
    monkeypatch.setattr(intervene, "score_clip", lambda _, frames, c: float(frames[-1].mean()))
    monkeypatch.setattr(intervene.flow, "integrate", lambda x, *_: x)
    net = SimpleNamespace(
        set_stage=lambda s: None,
        latent=lambda _: torch.ones(1),
        field=lambda *_: (None, None),
        core=SimpleNamespace(infer_action_scheduler=None),
        cfg={"action_steps": 10},
    )
    stats = {"min": -1, "max": 1, "std": 1}
    meta = {
        "benchmark": "libero",
        "experiment": "exp",
        "id": "policy",
        "stats": {"state": stats, "action": stats},
    }
    atomic(tmp_path / "experiments/exp/margins.json", {"margins": {"t": 0.5}})
    result = intervene.examine(
        net, meta, ToySimulator(), {"task": "t", "suite": "s"}, "equivalence", 0, tmp_path, 42
    )
    atomic(tmp_path / "probe.json", result)
    clips = result["clips"]
    assert len({x["policy_seed"] for x in clips[:8]}) == 8
    assert len(clips) == 9 and clips[-1]["controlled"] and clips[-1]["reference"] == clips[0]["label"]
    assert clips[-1]["actions"][:-1] == clips[0]["actions"][:-1]
    assert all((tmp_path / x["file"]).stat().st_size > 0 for x in clips)
    assert result["coverage"] == result["acceptance"] == 1 and result["diversity"] > 0
    assert result["near_win"] == 1 and result["pairs"] == 0 and result["ranking"] is None


def test_terminal_pair_requires_a_failed_replay(tmp_path, monkeypatch):
    sim = ToySimulator()
    first = sim.request("reset", {})
    monkeypatch.setattr(worker, "compose", lambda x, _: x)
    monkeypatch.setattr(semantic, "score_clip", lambda _, frames, c: float(frames[-1].mean()))
    ep = {"scene_seed": 42, "instruction": "test", "initial_hash": worker.initial(first)}
    frames = [first["images"]] * 32 + [np.ones_like(first["images"])]
    policy = SimpleNamespace(scorer=None, bench="libero")
    args = (sim, {}, ep, [first["state"]] * 33, [[1] * 7] * 32, frames, None, policy, tmp_path)
    worker.check_terminal_pair(*args)
    assert ep.pop("semantic_win") == 1
    request = sim.request
    monkeypatch.setattr(sim, "request", lambda op, x: request(op, np.ones(7) if op == "step" else x))
    worker.check_terminal_pair(*args)
    assert "semantic_win" not in ep
