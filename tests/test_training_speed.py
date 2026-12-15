import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from nomoswam.config import atomic, read
from nomoswam.evaluation.worker import pretrained_init
from nomoswam.orchestration import dispatch, store
from nomoswam.training import supervisor
from nomoswam.training.prefetch import prefetch_resume
from nomoswam.training.worker import save
from nomoswam.training.zero import per_graph_count, zero_backward


def test_fast_eval_does_not_disable_training_initialization(monkeypatch):
    monkeypatch.setenv("NOMOS_FAST_EVAL_LOAD", "1")
    init = torch.nn.init.kaiming_uniform_
    with pytest.raises(ValueError), pretrained_init():
        assert torch.nn.init.kaiming_uniform_ is not init
        raise ValueError("failed load")
    assert torch.nn.init.kaiming_uniform_ is init
    monkeypatch.setenv("NOMOS_FAST_EVAL_LOAD", "0")
    with pretrained_init():
        assert torch.nn.init.kaiming_uniform_ is init


@pytest.mark.parametrize("mode", ["enabled", "disabled", "missing", "multi_node"])
def test_prefetch_cleans_up_and_keeps_original(tmp_path, monkeypatch, mode):
    source = tmp_path / "checkpoint"
    root = tmp_path / "local"
    atomic(source / "part" / "shard", {"step": 42})
    if mode != "missing":
        root.mkdir()
    monkeypatch.setenv("NOMOS_RESUME_CACHE", str(root) if mode != "disabled" else "")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    paths = []

    def load(path):
        paths.append(Path(path))
        assert read(paths[0] / "part" / "shard") == {"step": 42}

    acc = SimpleNamespace(
        num_processes=2 if mode == "multi_node" else 1,
        is_main_process=True,
        wait_for_everyone=lambda: None,
        load_state=load,
    )
    prefetch_resume(acc, source)()
    assert (paths[0] != source) == (mode == "enabled")
    assert not list(root.glob("nomos-resume-*"))
    assert read(source / "part" / "shard") == {"step": 42}


def test_zero_count_is_local_to_one_graph_and_parameter_group():
    calls = []
    params = [torch.nn.Parameter(torch.tensor(x)) for x in (1.0, 2.0, 3.0)]

    def count(xs):
        from torch.autograd.graph import _get_grad_fn_or_grad_acc

        calls.append(torch._C._current_graph_task_id())
        return sum(torch._C._will_engine_execute_node(_get_grad_fn_or_grad_acc(x)) for x in xs)

    cached = per_graph_count(count, torch._C._current_graph_task_id)
    results = []
    subset = params[:1]
    for p in params:
        p.register_post_accumulate_grad_hook(lambda _: results.append((cached(params), cached(subset))))
    for size in (3, 1, 2):
        results.clear()
        for p in params:
            p.grad = None
        checkpoint(
            lambda *xs: torch.stack(xs).square().sum(), *params[:size], use_reentrant=False
        ).backward()
        assert results == [(size, 1)] * size
        assert all(
            torch.equal(p.grad, 2 * p) if i < size else p.grad is None for i, p in enumerate(params)
        )
    assert len(set(calls)) == 3


@pytest.mark.skipif(importlib.util.find_spec("deepspeed") is None, reason="optional ZeRO")
def test_deepspeed_count_and_restoration():
    import deepspeed
    from deepspeed.runtime.zero import stage_1_and_2 as zero

    if deepspeed.__version__ != "0.18.5":
        pytest.skip("scoped workaround only for 0.18.5")
    original = zero.count_used_parameters_in_backward
    params = [torch.nn.Parameter(torch.tensor(x)) for x in (1.0, 2.0, 3.0)]
    results = []

    def hook(_):
        observed = zero.count_used_parameters_in_backward(params)
        assert observed == original(params)
        results.append(observed)

    for p in params:
        p.register_post_accumulate_grad_hook(hook)
    with zero_backward(True):
        for n in (3, 2):
            torch.stack(params[:n]).sin().sum().backward()
    assert results == [3, 3, 3, 2, 2]
    assert zero.count_used_parameters_in_backward is original
    with pytest.raises(ValueError), zero_backward(True):
        raise ValueError("interrupted")
    assert zero.count_used_parameters_in_backward is original


def test_early_diagnostic_leaves_resume_state_untouched(tmp_path):
    acc = SimpleNamespace(is_main_process=True, wait_for_everyone=lambda: None)
    net = SimpleNamespace(export=lambda: {"x": torch.ones(2)})
    old = {"stage": 1, "step": 90, "tag": "old"}
    atomic(tmp_path / "progress.json", old)
    atomic(tmp_path / "resume/old/state.json", old)
    save(
        acc,
        net,
        tmp_path,
        {},
        {"hash": "m", "stats": {}},
        {"stage": 1, "step": 100},
        {},
        policy_only=True,
    )
    assert read(tmp_path / "progress.json") == old
    assert read(tmp_path / "resume/old/state.json") == old
    ckpt = tmp_path / "checkpoints/s1-0000100"
    assert read(ckpt / "meta.json")["policy_only"]
    assert torch.load(ckpt / "policy.pt", weights_only=True)["x"].sum() == 2


def test_pause_has_no_extra_development_point(tmp_path, monkeypatch):
    for mod in (supervisor, store, dispatch):
        monkeypatch.setattr(mod, "RUNS", tmp_path)
    args = SimpleNamespace(
        experiment="robotwin_100pct", variant="M6", seed=42, smoke=False, until_step=100
    )
    cfg = {"stage": 1, "variant": "M6", "schedule": "early", "totals": [800, 200], "smoke": False}
    monkeypatch.setattr(supervisor, "configuration", lambda a: cfg.copy())
    reached = []

    def segment(run, config, limit):
        assert config["totals"] == [800, 200]
        reached.append(limit)
        atomic(
            run / "progress.json",
            {
                "id": "saved",
                "global_step": limit,
                "step": limit,
                "stage": 1,
                "dev_due": False,
                "epoch_end": False,
                "validation": {},
            },
        )

    monkeypatch.setattr(supervisor, "segment", segment)
    supervisor.train(args)
    supervisor.train(args)
    root = tmp_path / "experiments" / "robotwin_100pct-M6-seed42"
    assert read(root / "status.json")["state"] == "paused"
    assert not (root / "dev.json").exists()
    assert read(root / "config.json") == cfg
    args.until_step = 150
    supervisor.train(args)
    assert reached == [100, 150]
    atomic(root / "progress.json", {**read(root / "progress.json"), "dev_due": True})
    for state in ("completed", "gate_failed"):
        atomic(root / "status.json", {"state": state})
        supervisor.train(args)
        assert read(root / "status.json")["state"] == state
        assert not (root / "dev.json").exists()
    args.until_step = 0
    with pytest.raises(ValueError):
        supervisor.train(args)
