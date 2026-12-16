"""Verify matched-episode accounting independently of CUDA and simulator setup."""

import importlib.util
from pathlib import Path

import pytest
import torch

from nomoswam.config import atomic, read


def tool(name):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_matched_cases_contribute_and_seeds_remain_paired(tmp_path):
    screen = tool("screen_effect")
    contrasts = tool("compare_effect")
    tasks = ["libero_goal/3", "libero_goal/5"]
    plan = []
    for arm, weight in [("off", 0), ("on", 0.05)]:
        for seed in (42, 73):
            plan.append(
                {
                    "arm": arm,
                    "semantic": weight,
                    "seed": seed,
                    "endpoint": True,
                    "trials": 1,
                    "tasks": tasks,
                }
            )
            for i, task in enumerate(tasks):
                row = {
                    "identity": {"initial_hash": task, "observation_hash": task},
                    "trial": 0,
                    "task": task,
                    "noise": 42,
                    "flips": 2,
                    "success": arm == "on" and seed == 42 and i == 1,
                }
                atomic(tmp_path / f"{arm}-{seed}" / "rollouts" / f"{i}.json", row)
    atomic(tmp_path / "plan.json", plan)
    screen.aggregate(tmp_path, plan)
    report = contrasts.compare(tmp_path)
    assert report["on"]["n"] == 4
    assert report["on"]["gain_pp"] == 25
    assert report["on"]["wins"] == 1 and report["on"]["losses"] == 0
    file = tmp_path / "off-73" / "rollouts" / "0.json"
    row = read(file)
    row["identity"]["observation_hash"] = "different"
    atomic(file, row)
    with pytest.raises(ValueError, match="Reset mismatch"):
        screen.aggregate(tmp_path, plan)
    with pytest.raises(ValueError, match="Unmatched inputs"):
        contrasts.compare(tmp_path)
    file.unlink()
    with pytest.raises(ValueError, match="Missing or duplicate"):
        screen.aggregate(tmp_path, plan)


def test_branch_accounting_never_awards_a_tie_or_a_double_failure():
    score = tool("score_branches")
    labels = torch.tensor([[True, False], [False, True], [True, True], [False, False], [False, True]])
    scores = torch.tensor([[0.7, 0.1, 0.9, 0.8, 0.1], [0.6, 0.6, 0.5, 0.7, 0.1]])
    stats = score.summary(labels, scores, scores[1] < scores[0] - 0.025)
    assert (stats["n"], stats["single"], stats["correct"], stats["ties"]) == (5, 3, 2, 1)
    assert (stats["rank_a"], stats["rank_b"]) == (1, 1)
    assert (stats["both"], stats["rejects_good"], stats["rejects_bad"]) == (1, 1, 1)


def test_frozen_panel_must_be_complete_and_have_a_single_source(tmp_path):
    from nomoswam.semantic.branches import MODES, TRIALS, directory, inventory

    tasks = ["libero_goal/3"]
    with pytest.raises(ValueError, match="Expected a name"):
        directory("semantic-branches-../../other")
    with pytest.raises(ValueError, match="Incomplete panel"):
        inventory(tmp_path, tasks)
    for i in range(TRIALS):
        file = tmp_path / f"libero_goal-3-{i}.npz"
        file.touch()
        atomic(
            file.with_suffix(".json"),
            {
                "task": tasks[0],
                "trial": i,
                "mode": MODES[i % 3],
                "seed": 3530000000 + i,
                "proposer": "frozen",
            },
        )
    rows, proposer = inventory(tmp_path, tasks)
    assert len(rows) == TRIALS and proposer == "frozen"
    file = tmp_path / "libero_goal-3-1.json"
    row = read(file)
    atomic(file, dict(row, proposer="other"))
    with pytest.raises(ValueError, match="different policies"):
        inventory(tmp_path, tasks, allow_partial=True)
    atomic(file, dict(row, seed=0))
    with pytest.raises(ValueError, match="Unexpected intervention"):
        inventory(tmp_path, tasks)


def test_report_uses_only_selected_run(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    report = tool("report_effect")
    monkeypatch.setattr(report, "RUNS", tmp_path)
    monkeypatch.setattr(report, "config", lambda name: {"name": "current"})
    monkeypatch.setattr(report, "checked_training", lambda cfg: "new")
    monkeypatch.setattr(report, "TASKS", ["suite/task"])
    monkeypatch.setattr(report, "task_labels", lambda bench: {"suite/task": "move"})
    monkeypatch.setattr(report, "verify", lambda jid: {"successes": {"suite": {"A": 49}}})
    monkeypatch.setattr(report, "matched", lambda path: {"all_destinations": 15})
    monkeypatch.setattr(report.store, "job", lambda jid: {"checkpoints": ["selected"]})

    def episodes(jid):
        assert jid == "new"
        return [{"task": "suite/task", "arm": "A", "trial": i, "success": i != 0} for i in range(50)]

    monkeypatch.setattr(report.store, "episodes", episodes)
    report.main()
    folder = tmp_path / "reports/current"
    record = read(folder / "results.json")
    assert (record["successes"], record["trials"], record["checkpoint"]) == (49, 50, "selected")
    assert record["recovery"] is None and record["tasks"] == {"suite/task": 49}
    assert "move,49,50,98.00%" in (folder / "tasks.csv").read_text()


def test_completed_effect_launch_does_not_touch_gpus(tmp_path, monkeypatch, capsys):
    import sys

    from nomoswam.semantic import launch

    monkeypatch.setattr(sys, "argv", ["launch"])
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    monkeypatch.setattr(launch, "load_manifest", lambda *args: {"hash": "split"})
    cfg = launch.config("experiment/effect")
    root = tmp_path / "experiments" / cfg["name"]
    atomic(
        root / "config.json",
        dict(
            cfg,
            benchmark="libero",
            variant="Semantic",
            protocol="libero-effect-v4",
            render_size=launch.EVAL["libero"]["render_size"],
            percent=100,
            manifest="split",
            smoke=False,
        ),
    )
    atomic(root / "status.json", {"state": "completed", "job": "full", "checkpoint": "policy"})
    atomic(root / "selection.json", {"id": "policy"})
    atomic(root / "full.json", {"policy": "full"})
    monkeypatch.setattr(
        launch.store, "job", lambda jid: {"state": "completed", "checkpoints": ["policy"]}
    )
    monkeypatch.setattr(launch.store, "models", lambda: {"policy": object()})
    monkeypatch.setattr(launch.dispatch, "devices", lambda: pytest.fail("unexpected GPU discovery"))
    launch.main()
    assert "Already completed policy / full" in capsys.readouterr().out
    atomic(root / "full.json", {"policy": "another-job"})
    with pytest.raises(RuntimeError, match="Inconsistent completed"):
        launch.main()
