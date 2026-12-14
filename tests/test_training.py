"""Coordinator integration tests use an isolated ledger and deterministic stub scores."""

from types import SimpleNamespace

import pytest

from nomoswam.config import atomic, read
from nomoswam.orchestration import dispatch, store
from nomoswam.training import supervisor


@pytest.mark.parametrize("gate_passes", [True, False])
def test_interrupt_during_development(monkeypatch, tmp_path, gate_passes):
    for mod in [store, dispatch, supervisor]:
        monkeypatch.setattr(mod, "RUNS", tmp_path)
    args = SimpleNamespace(experiment="libero_10pct", variant="M1", seed=42, smoke=False)
    cfg = {"stage": 1, "variant": "M1", "totals": [2, 2], "smoke": False, "benchmark": "libero"}
    monkeypatch.setattr(supervisor, "configuration", lambda _: cfg.copy())
    events = []

    def segment(run, c):
        stage = c["stage"]
        step = 1 + sum(e == f"train-{stage}" for e in events)
        events.append(f"train-{stage}")
        tag = f"s{stage}-{step:07d}"
        folder = run / "checkpoints" / tag
        meta = {"id": run.name + "-" + tag, "benchmark": "libero", "stage": stage, "step": step}
        atomic(folder / "meta.json", meta)
        (folder / "policy.pt").touch()
        atomic(
            run / "progress.json",
            {**meta, "epoch_end": True, "validation": {"gate": {"passed": gate_passes}}},
        )

    def run(jid, stop=None):
        job = store.job(jid)
        preset = job["preset"]
        events.append(preset)
        store.claim(jid)
        if len(events) == 2:
            store.finish(jid, "failed", "test interruption")
            return
        score = 0.9 if job["checkpoints"][0].endswith("0000001") else 0.1
        atomic(tmp_path / "evaluations" / jid / "summary.json", {"models": {"A": {"success": score}}})
        store.finish(jid, "completed")

    monkeypatch.setattr(supervisor, "segment", segment)
    monkeypatch.setattr(dispatch, "run", run)
    with pytest.raises(RuntimeError, match="test interruption"):
        supervisor.train(args)
    supervisor.train(args)
    folder = tmp_path / "experiments/libero_10pct-M1-seed42"
    assert events[:5] == ["train-1", "dev", "dev", "train-1", "dev"]
    assert not (tmp_path / "active.json").exists()
    if gate_passes:
        assert events[5:] == ["train-2", "dev", "train-2", "dev", "full"]
        assert read(folder / "selection.json")["id"].endswith("s2-0000001")
        assert read(folder / "status.json")["state"] == "completed"
        supervisor.train(args)
        assert events.count("full") == 1
    else:
        assert read(folder / "status.json")["state"] == "gate_failed"
        assert len(events) == 5
        assert not (folder / "selection.json").exists()
