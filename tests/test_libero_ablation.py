"""Paired LIBERO design, including training seed and trial identity checks."""

import copy

import numpy as np
import pytest

from nomoswam.config import config
from nomoswam.semantic.ablation import IDENTITY, contrast, index_episodes, paired_outcomes, recipe


def test_only_the_registered_loss_or_tolerance_changes():
    plan = config("experiment/libero_ablation")
    base = config("experiment/effect")
    assert recipe("full", 42) == base
    names = set()
    for seed in plan["seeds"]:
        for arm, changes in plan["arms"].items():
            cfg = recipe(arm, seed)
            assert cfg.get("eval_seed", cfg["seed"]) == plan["eval_seed"] == 42
            expected = dict(base, seed=seed, **changes)
            assert all(v == cfg[k] for k, v in expected.items() if k != "name")
            names.add(cfg["name"])
    assert len(names) == 9
    with pytest.raises(ValueError):
        recipe("full", 2)
    with pytest.raises(ValueError):
        recipe("best", 42)


def test_starts_cannot_be_excluded_or_relabelled():
    row = {
        **dict.fromkeys(IDENTITY, "fixed"),
        "arm": "A",
        "task": "goal/0",
        "suite": "goal",
        "trial": 0,
        "success": False,
    }
    a = index_episodes([row])
    cases = [["goal", "goal/0"]]
    with pytest.raises(ValueError, match="duplicate"):
        index_episodes([row, row])
    with pytest.raises(ValueError, match="Missing"):
        paired_outcomes(a, {}, cases, 1)
    for field in IDENTITY:
        other = copy.deepcopy(row)
        other[field] = "modified"
        with pytest.raises(ValueError, match="differ"):
            paired_outcomes(a, index_episodes([other]), cases, 1)
    assert paired_outcomes(a, index_episodes([dict(row, success=True)]), cases, 1).tolist() == [[True]]


def test_contrast_preserves_seed_and_task_pairing():
    plan = {"seeds": [42, 73, 137], "resamples": 2000, "bootstrap_seed": 2026}
    suites = ["a", "b"]
    a = np.zeros((3, 2, 4, 4), bool)
    b = a.copy()
    a[..., 0] = True
    a[..., 1] = True
    b[..., 1] = True
    # Identical +25 points in every block. Independent-policy resampling is incorrect.
    positive = contrast(a, b, plan, suites)
    assert positive["n"] == 96
    assert (
        positive["both_succeed"],
        positive["both_fail"],
        positive["full_only"],
        positive["control_only"],
    ) == (24, 48, 24, 0)
    assert positive["gain_pp"] == 25 and positive["task_ci_pp"] == positive["crossed_ci_pp"] == [25, 25]
    # Opposite signs across seeds must not be mistaken for task uncertainty.
    a[1, ..., 0] = False
    b[1, ..., 0] = True
    b[2, ..., 0] = True
    mixed = contrast(a, b, plan, suites)
    assert mixed["task_ci_pp"] == [0, 0]
    assert mixed["crossed_ci_pp"][0] < 0 < mixed["crossed_ci_pp"][1]
    assert mixed["seeds"][73]["gain_pp"] == -25
    assert mixed == contrast(a, b, plan, suites)
    with pytest.raises(ValueError):
        contrast(a, b[:, :1], plan, suites)


def test_no_align_keeps_the_forward_pass_and_removes_only_the_policy_signal(monkeypatch):
    import torch

    from nomoswam.semantic.effect import EffectModel

    torch.manual_seed(421)
    net = EffectModel(recipe("full", 42)).eval()
    # At random initialization all score gaps can be smaller than the margin.
    # Force a violation without changing any candidate score or its derivative.
    score = net.score

    def force_violation(*args):
        values = score(*args)
        return torch.cat([values[:1] + 3, values[1:]])

    monkeypatch.setattr(net, "score", force_violation)
    batch = {
        "rgb": torch.randint(256, (8, 2, 2, 64, 64, 3), dtype=torch.uint8),
        "q": torch.randn(8, 2, 8),
        "task": torch.arange(8),
        "a": torch.randn(8, 10, 7),
        "next_a": torch.randn(8, 10, 7),
        "next_mask": torch.ones(8, 10, dtype=torch.bool),
    }
    table = torch.randn(8, 4096)

    # Isolate the direct parameter gradients before global-norm clipping.
    def run(arm):
        net.cfg = recipe(arm, 42)
        torch.manual_seed(637)
        total, values = net(batch, table)
        grads = torch.autograd.grad(
            total,
            (
                next(net.policy.flow.parameters()),
                next(net.world.parameters()),
                next(net.direction.parameters()),
            ),
        )
        return values, grads

    full, grads = run("full")
    off, other = run("no_align")
    zero, _ = run("zero_margin")
    torch.testing.assert_close(full, off)
    assert zero[4] >= full[4] and zero[3] >= full[3]
    assert full[4] > 0 and not torch.equal(grads[0], other[0])
    torch.testing.assert_close(grads[1:], other[1:])


def test_portable_reader_rejects_missing_and_repeated_failures():
    from scripts.reproduce_tables import outcomes

    rows = [
        {
            "condition": "full",
            "train_seed": "42",
            "suite": "test",
            "task": f"test/{task}",
            "trials": "50",
            "successes": "48",
            "failed_trials_zero_based": "0 49",
        }
        for task in range(10)
    ]

    def unpack(part):
        return outcomes(part, [42], ["test"], ["full"])["full"]

    flags = unpack(rows)
    assert flags.sum() == 480 and not flags[..., [0, 49]].any()
    for invalid in ("-1 49", "0 50", "0 0", "", "1 0"):
        with pytest.raises(ValueError):
            unpack([dict(rows[0], failed_trials_zero_based=invalid), *rows[1:]])
    with pytest.raises(ValueError):
        unpack(rows[1:])
    with pytest.raises(ValueError):
        unpack(rows + rows)


def test_portable_reader_replicates_paired_intervals_independently():
    from scripts.reproduce_tables import differences

    plan = config("experiment/libero_ablation")
    suites = list("abcd")
    rng = np.random.default_rng(10)
    a = rng.random((3, 4, 10, 50)) < 0.959
    b = rng.random(a.shape) < 0.951
    report = contrast(a, b, plan, suites)
    differences(a.reshape(3, 40, 50), b.reshape(3, 40, 50), report, plan)


def test_rank_risk_uses_task_blocks_and_gives_half_credit_for_ties():
    from scripts.diagnose_alignment import risk_auc

    draws = np.array([[1, 1], [2, 0], [0, 2]])
    risk = np.array([0.6, 0.6, 0.1])
    failure = np.array([True, False, False])
    tasks = np.array([0, 0, 1])
    auc, boot = risk_auc(risk, failure, tasks, draws)
    assert auc == 0.75
    np.testing.assert_allclose(boot, [0.75, 0.5, np.nan])
    assert risk_auc(risk, failure & False, tasks, draws) == (None, None)


def test_activated_fraction_is_step_weighted_and_discards_rolled_back_logs(tmp_path):
    import json

    from scripts.report_libero_ablation import training_diagnostics

    cfg = {"log_every": 1000, "semantic": 0, "candidates": 2}
    points = [(1, 1), (1000, 1), (2000, 1), (3000, 1)]
    points += [(step, 0) for step in range(2000, 49001, 1000)] + [(49700, 0)]
    log = tmp_path / "metrics.jsonl"
    log.write_text(
        "".join(
            json.dumps({"step": step, "semantic_active": active, "semantic_weight": 0, "candidates": 2})
            + "\n"
            for step, active in points
        )
    )
    (tmp_path / "compute.tsv").write_text("run 2.75\nretry 1.5\n")
    d = training_diagnostics(tmp_path, cfg)
    assert d["first_1000_steps"] == 1 and d["last_interval"] == 0
    assert d["below_threshold"] == pytest.approx(1000 / 49700)
    assert d["train_gpu_hours"] == 4.25
    log.write_text("\n".join(log.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError):
        training_diagnostics(tmp_path, cfg)


def test_threshold_table_only_counts_successful_anchors_and_accepts_boundary():
    from scripts.diagnose_alignment import threshold_table

    success = np.array([[1, 1], [1, 1], [1, 0], [1, 0], [0, 1]], dtype=bool)
    gap = np.array([0.0, 0.025, 0.01, 0.03, 0.01])
    d = threshold_table(gap, success, 0.025)
    assert d["successful_B"] == {
        "n": 2,
        "accepted_at_zero": 1,
        "accepted_at_margin": 2,
        "newly_accepted": 1,
    }
    assert d["failed_B"] == {
        "n": 2,
        "accepted_at_zero": 0,
        "accepted_at_margin": 1,
        "newly_accepted": 1,
    }
