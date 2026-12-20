"""Verify published tables with the CSVs and NumPy. No GPU, simulator, or project import."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "docs/data"


def read_csv(name):
    with (DATA / name).open(newline="") as f:
        return list(csv.DictReader(f))


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


def interval(values):
    return np.round(np.quantile(values, [0.025, 0.975]), 6)


def benchmarks():
    stats = json.loads((DATA / "benchmarks.json").read_text())
    rows = read_csv("benchmark_tasks.csv")
    if len(rows) != 140:
        raise ValueError("Expected 40 LIBERO and 100 RoboTwin task rows")
    for name, tasks, trials in (("libero", 40, 50), ("robotwin", 50, 100)):
        ref = stats[name]
        groups = defaultdict(dict)
        for r in rows:
            if r["benchmark"] != name:
                continue
            task, suite, count = r["task"], r["suite"], int(r["successes"])
            if suite in groups[task] or not 0 <= count <= trials or int(r["trials"]) != trials:
                raise ValueError(f"Invalid or repeated task {task} / {suite}")
            groups[task][suite] = count
        check(len(groups), tasks)
        for suite, meta in ref["suites"].items():
            counts = [g[suite] for g in groups.values() if suite in g]
            check([len(counts), sum(counts)], [meta["tasks"], meta["successes"]])
        check([len(g) for g in groups.values()], 1 if name == "libero" else 2)
        total = sum(sum(g.values()) for g in groups.values())
        n = sum(len(g) for g in groups.values()) * trials
        check([total, n, total / n], [ref["successes"], ref["episodes"], ref["rate"]])
        rates = [np.mean(list(g.values())) / trials for g in groups.values()]
        draws = np.random.default_rng(2026).choice(rates, size=(5000, tasks))
        check(interval(draws.mean(1)), ref["task_ci"])
        print(f"{name}: {total}/{n} ({total / n:.2%})")
    return stats["libero"]


def outcomes(rows, seeds, suites, arms):
    """Rebuild the full paired panel. Reject incomplete blocks or repeated failure IDs."""
    keys = [(s, f"{s}/{t}") for s in suites for t in range(10)]
    panel = {a: np.ones((len(seeds), len(keys), 50), dtype=bool) for a in arms}
    seen = set()
    for r in rows:
        arm = r["condition"]
        i = seeds.index(int(r["train_seed"]))
        j = keys.index((r["suite"], r["task"]))
        failed = list(map(int, r["failed_trials_zero_based"].split()))
        if (
            arm not in panel
            or (arm, i, j) in seen
            or int(r["trials"]) != 50
            or len(failed) != 50 - int(r["successes"])
            or failed != sorted(set(failed))
            or any(t < 0 or t >= 50 for t in failed)
        ):
            raise ValueError("Invalid task or failed trials")
        panel[arm][i, j, failed] = False
        seen.add((arm, i, j))
    if len(seen) != len(arms) * len(seeds) * len(keys):
        raise ValueError("Missing task")
    return panel


def differences(full, other, ref, plan):
    # Independently count the 2x2 table, including concordant failures and successes.
    cells = np.bincount((2 * full + other).ravel(), minlength=4)
    check(cells, [ref[k] for k in ("both_fail", "control_only", "full_only", "both_succeed")])
    gap = (full.astype(int) - other).mean(-1) * 100
    check(round(gap.mean(), 6), ref["gain_pp"])
    # Task weights are shared between paired arms and across training seeds.
    n = plan["resamples"]
    rng = np.random.default_rng(plan["bootstrap_seed"])
    draws = rng.integers(10, size=(n, 4, 10)) + np.arange(4)[None, :, None] * 10
    weights = np.stack([np.bincount(d.ravel(), minlength=40) for d in draws])
    by_seed = weights @ gap.T / 40
    check(interval(by_seed.mean(1)), ref["task_ci_pp"])
    chosen = rng.integers(len(full), size=(len(full), n))
    check(interval(by_seed[np.arange(n), chosen].mean(0)), ref["crossed_ci_pp"])


def branches():
    rows = read_csv("libero_branches.csv")
    ref = json.loads((DATA / "libero_branches.json").read_text())["threshold_study"]
    if len({(r["task"], r["trial"]) for r in rows}) != 240 or len(rows) != 240:
        raise ValueError("Invalid branch panel")
    matched = [r for r in rows if r["anchor_success"] == "1"]
    good = np.array([int(r["alternative_success"]) for r in matched], dtype=bool)
    check([len(matched), good.sum()], [196, 170])

    def auc(score):
        # Rank a failed substitute above successful ones, with half credit for ties.
        neg = np.sort(score[good])
        return np.mean([np.searchsorted(neg, score[~good], side=s) for s in ("left", "right")]) / len(
            neg
        )

    action = auc(np.array([float(r["action_rmse"]) for r in matched]))
    scores = []
    for seed in ("42", "73", "137"):
        name = "semantic_gap" if seed == "42" else f"semantic_gap_{seed}"
        gap = np.array([float(r[name]) for r in matched])
        meta = ref["seeds"][seed]
        scores.append(auc(gap))
        check([scores[-1], action], [meta["semantic_auc"], meta["action_auc"]])
        for label, values in (("successful_B", gap[good]), ("failed_B", gap[~good])):
            a, b = (values <= 0).sum(), (values <= ref["margin"]).sum()
            keys = ("n", "accepted_at_zero", "accepted_at_margin", "newly_accepted")
            check([len(values), a, b, b - a], [meta[label][k] for k in keys])
    check(np.mean(scores) - action, ref["mean_auc_delta"])
    print(f"Fixed actions: semantic AUROC {np.mean(scores):.3f}, action AUROC {action:.3f}")


def ablation(libero):
    report = json.loads((DATA / "libero_ablation.json").read_text())
    plan = report["plan"]
    if plan["reference"] != libero["job"] or plan["seeds"] != [42, 73, 137]:
        raise ValueError("Unexpected reference or training seeds")
    arms = ["full", "no_align", "zero_margin"]
    panel = outcomes(read_csv("libero_ablation_tasks.csv"), plan["seeds"], list(libero["suites"]), arms)
    check(panel["full"][0].sum(), libero["successes"])
    for arm, values in panel.items():
        ref = report["conditions"][arm]
        rates = values.mean((1, 2))
        check([values.sum(), values.size], [ref["successes"], ref["n"]])
        check([rates.mean(), rates.std(ddof=1)], [ref["mean"], ref["sample_sd"]])
        print(f"{arm}: {rates.mean():.2%} ± {rates.std(ddof=1):.2%}")
        if arm != "full":
            delta = report["full_minus_control"][arm]
            differences(panel["full"], values, delta, plan)
            print(f"  full minus {arm}: {delta['gain_pp']:+.3f} pp, 95% task CI {delta['task_ci_pp']}")


def c2_study():
    path = DATA / "libero_c2_study.json"
    if not path.is_file():
        return
    report = json.loads(path.read_text())
    plan = report["plan"]
    seeds = plan["seeds"]
    trials = plan["trials"]
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    conds = list(report["conditions"])
    keys = [(s, f"{s}/{t}") for s in suites for t in range(10)]
    panel = {c: np.ones((len(seeds), len(keys), trials), dtype=bool) for c in conds}
    seen = set()
    for r in read_csv("libero_c2_tasks.csv"):
        c = r["condition"]
        i = seeds.index(int(r["train_seed"]))
        j = keys.index((r["suite"], r["task"]))
        failed = list(map(int, r["failed_trials_zero_based"].split()))
        if (
            c not in panel
            or (c, i, j) in seen
            or int(r["trials"]) != trials
            or len(failed) != trials - int(r["successes"])
            or failed != sorted(set(failed))
            or any(t < 0 or t >= trials for t in failed)
        ):
            raise ValueError("Invalid C2 task row")
        panel[c][i, j, failed] = False
        seen.add((c, i, j))
    if len(seen) != len(conds) * len(seeds) * len(keys):
        raise ValueError("Missing C2 task row")
    for c, values in panel.items():
        ref = report["conditions"][c]
        rates = values.mean((1, 2))
        check([values.sum(), values.size], [ref["successes"], ref["n"]])
        np.testing.assert_allclose([rates.mean(), rates.std(ddof=1)], [ref["mean"], ref["sample_sd"]], atol=1e-6)
        print(f"c2/{c}: {rates.mean():.2%} ± {rates.std(ddof=1):.2%}")
    pair_map = {
        "clean_c2_minus_bc_10pct": ("clean_c2", "bc_10pct"),
        "clean_c2_minus_clean_gen_idm": ("clean_c2", "clean_gen_idm"),
        "clean_gen_idm_minus_bc_10pct": ("clean_gen_idm", "bc_10pct"),
        "uncur_c2_minus_bc_10pct": ("uncur_c2", "bc_10pct"),
        "uncur_c2_minus_uncur_gen_idm": ("uncur_c2", "uncur_gen_idm"),
        "uncur_c2_minus_uncur_dir_only": ("uncur_c2", "uncur_dir_only"),
        "uncur_dir_only_minus_uncur_gen_idm": ("uncur_dir_only", "uncur_gen_idm"),
        "uncur_gen_idm_minus_bc_10pct": ("uncur_gen_idm", "bc_10pct"),
    }
    for name, (a, b) in pair_map.items():
        differences(panel[a], panel[b], report["contrasts"][name], plan)
        print(f"  {name}: {report['contrasts'][name]['gain_pp']:+.2f} pp, crossed CI {report['contrasts'][name]['crossed_ci_pp']}")


if __name__ == "__main__":
    libero = benchmarks()
    branches()
    ablation(libero)
    c2_study()
