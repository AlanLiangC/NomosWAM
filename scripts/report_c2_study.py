"""Verify all 18 models (6 conditions x 3 seeds x 1,000 official LIBERO trials = 18,000 episodes)
for the NomosWAM-C2 study and publish paired statistics to docs/data/libero_c2_study.json & .csv."""

import csv
import json
from pathlib import Path

import numpy as np

from nomoswam.config import BENCH, ROOT, RUNS, read
from nomoswam.semantic.ablation import contrast
from nomoswam.semantic.data import TASKS

STUDY_DIR = RUNS / "reports" / "libero-c2-study"
SEEDS = [42, 73, 137]
CONDS = ["bc_10pct", "clean_gen_idm", "clean_c2", "uncur_gen_idm", "uncur_dir_only", "uncur_c2"]
SUITES = BENCH["libero"]["suites"]
TRIALS = 25


def load_panel():
    """Load [seed, suite, task, trial] boolean arrays and verify exact initial-state identity across all 18 models."""
    canonical_dir = STUDY_DIR / f"initial_{TRIALS}"
    expected_id = {}
    for tid in range(len(TASKS)):
        for trial in range(TRIALS):
            expected_id[(tid, trial)] = read(canonical_dir / f"{tid:02}-{trial:02}.json")

    panel = {}
    csv_rows = []
    diags = {}

    for cond in CONDS:
        arr = np.zeros((len(SEEDS), len(SUITES), 10, TRIALS), dtype=bool)
        diags[cond] = {}
        for si, seed in enumerate(SEEDS):
            tag = f"{cond}-seed{seed}"
            folder = STUDY_DIR / tag
            tr = read(folder / "train.json")
            last_hist = tr["history"][-1] if tr.get("history") else {}
            diags[cond][str(seed)] = {
                "diag": tr.get("diag", {}),
                "train_sec": tr.get("seconds"),
                "final_wc": last_hist.get("wc", 0.0),
                "final_wf": last_hist.get("wf", 0.0),
                "final_ww": last_hist.get("ww", 0.0),
            }
            for s_idx, suite in enumerate(SUITES):
                for t_local in range(10):
                    task_name = f"{suite}/{t_local}"
                    tid = TASKS.index(task_name)
                    failed = []
                    for trial in range(TRIALS):
                        rec = read(folder / "rollouts" / f"{tid:02}-{trial:02}.json")
                        if rec["identity"] != expected_id[(tid, trial)]:
                            raise ValueError(f"Initial condition mismatch in {tag} at {task_name} trial {trial}")
                        if rec["task"] != task_name or rec["trial"] != trial:
                            raise ValueError(f"Metadata mismatch in {tag} at {task_name} trial {trial}")
                        ok = bool(rec["success"])
                        arr[si, s_idx, t_local, trial] = ok
                        if not ok:
                            failed.append(trial)
                    csv_rows.append(
                        (
                            cond,
                            seed,
                            suite,
                            task_name,
                            TRIALS,
                            TRIALS - len(failed),
                            " ".join(map(str, failed)),
                        )
                    )
        panel[cond] = arr
    return panel, csv_rows, diags


def main():
    panel, csv_rows, diags = load_panel()
    plan = {"seeds": SEEDS, "resamples": 10000, "bootstrap_seed": 2026, "eval_seed": 42, "trials": TRIALS}

    conditions = {}
    for cond, arr in panel.items():
        rates = arr.mean((1, 2, 3))
        conditions[cond] = {
            "successes": int(arr.sum()),
            "n": int(arr.size),
            "mean": round(float(rates.mean()), 6),
            "sample_sd": round(float(rates.std(ddof=1)), 6),
            "per_seed": {
                str(s): {
                    "successes": int(arr[i].sum()),
                    "n": int(arr[i].size),
                    "rate": round(float(rates[i]), 6),
                }
                for i, s in enumerate(SEEDS)
            },
            "suites": {s: round(float(arr[:, i].mean()), 6) for i, s in enumerate(SUITES)},
            "diagnostics": diags[cond],
        }

    pairs = [
        ("clean_c2_minus_bc_10pct", "clean_c2", "bc_10pct"),
        ("clean_c2_minus_clean_gen_idm", "clean_c2", "clean_gen_idm"),
        ("clean_gen_idm_minus_bc_10pct", "clean_gen_idm", "bc_10pct"),
        ("uncur_c2_minus_bc_10pct", "uncur_c2", "bc_10pct"),
        ("uncur_c2_minus_uncur_gen_idm", "uncur_c2", "uncur_gen_idm"),
        ("uncur_c2_minus_uncur_dir_only", "uncur_c2", "uncur_dir_only"),
        ("uncur_dir_only_minus_uncur_gen_idm", "uncur_dir_only", "uncur_gen_idm"),
        ("uncur_gen_idm_minus_bc_10pct", "uncur_gen_idm", "bc_10pct"),
    ]
    contrasts = {name: contrast(panel[a], panel[b], plan, SUITES) for name, a, b in pairs}

    # Also embed verified Screen 1-5 pathology diagnostics (400-episode single-seed exploration)
    screen_summary = {}
    for label, p in (
        ("screen1", RUNS / "reports/icml-explore/screen1-libero10pct/summary.json"),
        ("screen2", RUNS / "reports/icml-explore/screen2-libero10pct/summary.json"),
        ("screen3", RUNS / "reports/icml-explore/screen3-verify/summary.json"),
        ("screen4", RUNS / "reports/icml-explore/screen4-uncurated/summary.json"),
        ("screen5", RUNS / "reports/icml-explore/screen5-c2/summary.json"),
    ):
        if p.is_file():
            screen_summary[label] = read(p)

    report = {
        "plan": plan,
        "conditions": conditions,
        "contrasts": contrasts,
        "exploration_screens": screen_summary,
    }

    out = ROOT / "docs/data"
    out.mkdir(parents=True, exist_ok=True)
    (out / "libero_c2_study.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (out / "libero_c2_tasks.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("condition", "train_seed", "suite", "task", "trials", "successes", "failed_trials_zero_based"))
        w.writerows(csv_rows)

    print("=== NomosWAM-C2 3-Seed Paired Study (18,000 Official LIBERO Episodes) ===")
    for cond, info in conditions.items():
        per_s = ", ".join(f"s{s}={info['per_seed'][str(s)]['rate']*100:.2f}%" for s in SEEDS)
        print(f"{cond:16s} | {info['mean']*100:6.2f}% ± {info['sample_sd']*100:4.2f}% ({info['successes']:4d}/{info['n']}) | {per_s}")
    print("\n=== Paired Contrasts (pp) ===")
    for name, c in contrasts.items():
        print(f"{name:36s} | {c['gain_pp']:+6.2f} pp | task CI {c['task_ci_pp']} | crossed CI {c['crossed_ci_pp']}")


if __name__ == "__main__":
    main()
