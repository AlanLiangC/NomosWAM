"""CLI for high-throughput 8-GPU batched RoboTwin evaluation and parity/speedup benchmarking."""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from nomoswam.config import RUNS, atomic, read
from nomoswam.evaluation.fast_robotwin import OFFICIAL_RT_JOB, evaluate_shard_on_gpu, load_archived_starts
from nomoswam.semantic.rt_wam import REFERENCE, SHA, WEIGHTS


def _worker(args_tuple):
    gpu_id, shard, out_dir, adapter_path, adapter_cfg, lanes, wait_ms, rec_dir, verify_hash, seed_off = args_tuple
    return evaluate_shard_on_gpu(
        gpu_id,
        shard,
        Path(out_dir),
        adapter_path=adapter_path,
        adapter_cfg=adapter_cfg,
        lanes=lanes,
        batch_wait_ms=wait_ms,
        record_rollout_dir=Path(rec_dir) if rec_dir else None,
        verify_initial_hash=verify_hash,
        extra_seed_offset=seed_off,
    )


def run_multi_gpu_eval(
    cases: list,
    out_dir: Path,
    *,
    adapter_path=None,
    adapter_cfg=None,
    gpus: int = 8,
    lanes_per_gpu: int = 6,
    batch_wait_ms: float = 5.0,
    record_rollout_dir: Path = None,
    verify_initial_hash: bool = True,
    extra_seed_offset: int = 0,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Balance by episode limit (heavier/longer episodes evenly spread across GPUs)
    by_task = {}
    for c in cases:
        by_task.setdefault((c["task"], c["suite"]), []).append(c)
    groups = sorted(by_task.values(), key=lambda g: (-len(g) * g[0]["limit"], g[0]["task"], g[0]["suite"]))
    shards = [[] for _ in range(gpus)]
    loads = [0] * gpus
    for g in groups:
        if len(g) > max(4, len(cases) // gpus + 1):
            for item in g:
                idx = int(np.argmin(loads))
                shards[idx].append(item)
                loads[idx] += item["limit"]
        else:
            idx = int(np.argmin(loads))
            shards[idx].extend(g)
            loads[idx] += len(g) * g[0]["limit"]

    t0 = time.monotonic()
    ctx = mp.get_context("spawn")
    procs = []
    for g in range(gpus):
        if not shards[g]:
            continue
        p = ctx.Process(
            target=_worker,
            args=(
                (
                    g,
                    shards[g],
                    str(out_dir),
                    str(adapter_path) if adapter_path else None,
                    adapter_cfg,
                    lanes_per_gpu,
                    batch_wait_ms,
                    str(record_rollout_dir) if record_rollout_dir else None,
                    verify_initial_hash,
                    extra_seed_offset,
                ),
            ),
        )
        p.start()
        procs.append((g, p))
    codes = []
    for g, p in procs:
        p.join()
        codes.append((g, p.exitcode))
    if any(rc != 0 for _, rc in codes):
        raise RuntimeError(f"Fast RoboTwin eval failed: {codes}")

    elapsed = time.monotonic() - t0
    rows = [read(out_dir / f"{c['task']}__{c['suite']}__{c['trial']:03d}.json") for c in cases]
    succ = sum(int(r["success"]) for r in rows)
    suites = sorted({r["suite"] for r in rows})
    suite_stats = {
        s: {
            "success": sum(int(r["success"]) for r in rows if r["suite"] == s),
            "n": sum(1 for r in rows if r["suite"] == s),
            "rate_pct": round(
                100.0 * sum(int(r["success"]) for r in rows if r["suite"] == s)
                / max(sum(1 for r in rows if r["suite"] == s), 1),
                2,
            ),
        }
        for s in suites
    }
    summary = {
        "n": len(rows),
        "success": succ,
        "rate_pct": round(100.0 * succ / max(len(rows), 1), 2),
        "suites": suite_stats,
        "elapsed_s": round(elapsed, 2),
        "eps_per_min": round(len(rows) / max(elapsed / 60.0, 1e-6), 2),
        "mean_batch": round(float(np.mean([r["mean_batch"] for r in rows])), 2),
        "mean_step_ms": round(float(np.mean([r["mean_step_ms"] for r in rows])), 2),
        "gpus": gpus,
        "lanes_per_gpu": lanes_per_gpu,
        "adapter": str(adapter_path) if adapter_path else REFERENCE,
    }
    atomic(out_dir / "summary.json", summary)
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--adapter", default=None, help="Path to LoRA policy.pt (omit for release base)")
    parser.add_argument("--trials", type=int, default=1, help="Number of trials per (task, suite) from 8f97cdb39fe54589")
    parser.add_argument("--trial-start", type=int, default=0)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--lanes", type=int, default=6)
    parser.add_argument("--wait-ms", type=float, default=5.0)
    parser.add_argument("--check-parity", action="store_true", help="Compare outcomes against archived 8f97cdb39fe54589")
    args = parser.parse_args()

    trial_list = list(range(args.trial_start, args.trial_start + args.trials))
    cases = load_archived_starts(OFFICIAL_RT_JOB, tasks=args.tasks, trials=trial_list)
    print(f"Loaded {len(cases)} locked archived RoboTwin starts (gpus={args.gpus}, lanes/gpu={args.lanes})", flush=True)
    summary, rows = run_multi_gpu_eval(
        cases,
        Path(args.out_dir),
        adapter_path=args.adapter,
        gpus=args.gpus,
        lanes_per_gpu=args.lanes,
        batch_wait_ms=args.wait_ms,
    )
    if args.check_parity:
        ref_map = {(c["task"], c["suite"], c["trial"]): c["ref_success"] for c in cases}
        exact = sum(int(bool(r["success"]) == ref_map[(r["task"], r["suite"], r["trial"])]) for r in rows)
        ref_succ = sum(int(c["ref_success"]) for c in cases)
        summary["parity_vs_8f97cdb39fe54589"] = {
            "exact_outcome_matches": exact,
            "n": len(rows),
            "ref_success": ref_succ,
            "fast_success": summary["success"],
        }
        atomic(Path(args.out_dir) / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
